# 导入 Triton，用于编写和启动自定义 GPU 内核。
import triton 
# 导入 Triton 张量语言，并简写为 tl。
import triton.language as tl
# 导入当前推理批次的上下文读取函数。
from myvllm.utils import get_context
# 导入 PyTorch，负责张量与设备操作。
import torch
# 导入神经网络模块基类，并简写为 nn。
import torch.nn as nn

# 使用 Triton JIT 编译分页 KV 缓存写入内核。
@triton.jit
# 定义把当前 token 的 Key 和 Value 写入分页缓存的 GPU 内核。
def store_kvcache_kernel(
    # 接收待写入 Key 张量的设备指针。
    key_ptr, # pointer to what we want to store
    # 接收待写入 Value 张量的设备指针。
    value_ptr,
    # 接收分页 Key 缓存的设备指针。
    k_cache_ptr, # pointer to where we want to store
    # 接收分页 Value 缓存的设备指针。
    v_cache_ptr,
    # 接收 token 到缓存槽位映射表的设备指针。
    slot_mapping_ptr,
    # 声明 KV 头数量为编译期常量。
    num_kv_heads: tl.constexpr,
    # 声明每个注意力头的维度为编译期常量。
    head_dim: tl.constexpr,
    # 声明每个物理缓存块的 token 容量为编译期常量。
    block_size: tl.constexpr
# 结束 KV 缓存写入内核的参数列表。
):
    """
    Store keys and values into paged KV cache.
    Each token is mapped to a slot via slot_mapping.
    Grid layout: (num_tokens, num_kv_heads)
    Cache layout: (num_blocks, block_size, num_kv_heads, head_dim)
    """
    # thread ID, in dimension 0
    # 读取第 0 维程序实例编号，得到当前负责的 token 下标。
    token_idx = tl.program_id(0) # each GPU thread processes one token
    # slot ID, where in cache to store this token
    # 查询当前 token 应写入的全局缓存槽位。
    slot_idx = tl.load(slot_mapping_ptr + token_idx)
    
    # 判断当前 token 是否被标记为无需写入缓存。
    if slot_idx == -1:
        # 槽位为 -1 时提前结束当前程序实例。
        return
    
    # Calculate which block and position within block
    # 用整除计算目标槽位所属的物理缓存块编号。
    block_idx = slot_idx // block_size
    # 用取模计算 token 在物理缓存块内的位置。
    block_offset = slot_idx % block_size
    
    # Process each head
    # program_id(0) = which token
    # program_id(1) = which head
    # 读取第 1 维程序实例编号，得到当前负责的 KV 头下标。
    head_idx = tl.program_id(1)
    
    # it creates a vector [0, 1, ..., head_dim-1]
    # Load key and value for this token and head
    # 生成当前注意力头内从 0 到 head_dim-1 的维度偏移。
    head_offsets = tl.arange(0, head_dim)
    # Input: (num_tokens, num_kv_heads, head_dim)
    # example: input_offset = 5 * (8 * 128) + 3 * 128 + [0, 1, 2, ..., 127]
    #         = 5120 + 384 + [0, 1, 2, ..., 127]
    #         = [5504, 5505, 5506, ..., 5631]
    # 开始计算当前 token、当前 KV 头在连续输入张量中的偏移。
    input_offset = (token_idx * num_kv_heads * head_dim + # skip previous tokens
                    # 跳过当前 token 中位于目标 KV 头之前的数据。
                    head_idx * head_dim + # skip previous heads
                    # 加上当前 KV 头内部各维度的向量偏移。
                    head_offsets)

    # Cache: (num_blocks, block_size, num_kv_heads, head_dim)
    # 开始计算目标数据在分页 KV 缓存中的一维偏移。
    cache_offset = (block_idx * block_size * num_kv_heads * head_dim + # skip previous blocks
                   # 跳过目标物理块内位于目标槽位之前的 token。
                   block_offset * num_kv_heads * head_dim + # skip previous positions in block
                   # 跳过目标槽位中位于当前 KV 头之前的数据。
                   head_idx * head_dim + # skip previous heads
                   # 加上当前 KV 头内部各维度的向量偏移。
                   head_offsets) 
    
    # load key and value value floats from the pointers's memory
    # 从输入张量加载当前 token 当前 KV 头的 Key 向量。
    key = tl.load(key_ptr + input_offset)
    # 从输入张量加载当前 token 当前 KV 头的 Value 向量。
    value = tl.load(value_ptr + input_offset)
    
    # store into cache
    # 把 Key 向量写入计算得到的分页缓存位置。
    tl.store(k_cache_ptr + cache_offset, key)
    # 把 Value 向量写入与 Key 对应的分页缓存位置。
    tl.store(v_cache_ptr + cache_offset, value)


# 定义分页 KV 缓存写入内核的 Python 启动包装函数。
def store_kvcache(
    # 接收形状为 num_tokens×num_kv_heads×head_dim 的 Key。
    key: torch.Tensor, 
    # 接收与 Key 形状相同的 Value。
    value: torch.Tensor, 
    # 接收分页 Key 缓存张量。
    k_cache: torch.Tensor, 
    # 接收分页 Value 缓存张量。
    v_cache: torch.Tensor, 
    # 接收每个 token 对应的全局缓存槽位。
    slot_mapping: torch.Tensor,
    # 接收每个物理缓存块包含的 token 数量。
    block_size: int
# 结束分页 KV 缓存包装函数的参数列表。
):
    """
    Store key-value pairs into paged cache.
    
    Args:
        key: (num_tokens, num_kv_heads, head_dim)
        value: (num_tokens, num_kv_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        slot_mapping: (num_tokens,) - maps each token to a cache slot
        block_size: number of tokens per block
    """
    # 从 Key 的形状解析 token 数、KV 头数与头维度。
    num_tokens, num_kv_heads, head_dim = key.shape
    
    # Make contiguous if needed
    # 检查 Key 的内存布局是否连续。
    if not key.is_contiguous():
        # 必要时复制得到连续布局的 Key 张量。
        key = key.contiguous()
    # 检查 Value 的内存布局是否连续。
    if not value.is_contiguous():
        # 必要时复制得到连续布局的 Value 张量。
        value = value.contiguous()
    
    # 断言 Key 缓存与 Value 缓存具有相同形状。
    assert k_cache.shape == v_cache.shape, "K and V cache shapes must match"
    # 断言每个输入 token 都有一个槽位映射。
    assert slot_mapping.numel() == num_tokens, "Slot mapping size must match number of tokens"
    
    # 构造 token 数×KV 头数的二维 Triton 启动网格。
    grid = (num_tokens, num_kv_heads)
    # launch num_tokens x num_kv_heads threads
    # 按照二维网格启动分页 KV 缓存写入内核。
    store_kvcache_kernel[grid](
        # 传入待缓存的 Key 张量。
        key, # tensors are automatically converted to pointers by triton
        # 传入待缓存的 Value 张量。
        value,
        # 传入分页 Key 缓存。
        k_cache,
        # 传入分页 Value 缓存。
        v_cache,
        # 传入 token 到缓存槽位的映射。
        slot_mapping,
        # 把 KV 头数量作为编译期参数传入。
        num_kv_heads=num_kv_heads,
        # 把头维度作为编译期参数传入。
        head_dim=head_dim,
        # 把缓存块大小作为编译期参数传入。
        block_size=block_size
    # 完成分页 KV 缓存写入内核的启动。
    )


# 使用 Triton JIT 编译变长序列 FlashAttention 内核。
@triton.jit
# 定义用于 prefill 阶段的变长因果 FlashAttention GPU 内核。
def flash_attention_varlen_kernel(
    # 依次接收 Query、Key、Value 和输出张量的设备指针。
    Q, K, V, O,
    # 接收各序列累计长度数组的设备指针。
    cu_seqlens_q_ptr,
    # 接收已经包含标准头维度缩放的注意力系数。
    scale,
    # 声明 Query 头数量为编译期常量。
    num_heads: tl.constexpr,
    # 声明 Key/Value 头数量为编译期常量。
    num_kv_heads: tl.constexpr,
    # 声明每个注意力头的维度为编译期常量。
    head_dim: tl.constexpr,
    # 声明单个程序处理的 Query token 分块大小。
    BLOCK_M: tl.constexpr,
    # 声明每轮扫描的 Key/Value token 分块大小。
    BLOCK_N: tl.constexpr,
# 结束 FlashAttention 内核的参数列表。
):
    """
    Flash Attention kernel for variable-length sequences.
    Each program processes one block of queries for one head in one sequence.
    """
    # Program IDs
    # 读取当前程序负责的 Query 分块编号。
    start_m = tl.program_id(0) # block index
    # 读取当前程序负责的 Query 头编号。
    off_h = tl.program_id(1) # head index
    # 读取当前程序负责的序列编号。
    seq_idx = tl.program_id(2) # sequence index

    # Determine which KV head to use (for GQA)
    # 把 Query 头映射到其共享的 GQA 或 MQA KV 头。
    kv_head_idx = off_h // (num_heads // num_kv_heads)
    
    # Load sequence boundaries
    # 读取当前序列在打包张量中的起始位置。
    seq_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    # 读取当前序列在打包张量中的结束位置。
    seq_end = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    # 用结束位置减起始位置得到当前序列长度。
    seq_len = seq_end - seq_start
    
    # Early exit if this block is beyond sequence length
    # 判断当前 Query 分块是否已经越过真实序列末尾。
    if start_m * BLOCK_M >= seq_len:
        # 没有有效 Query token 时提前退出当前程序实例。
        return
    
    # Offset for this block of queries
    # 生成当前 Query 分块内的序列内 token 下标。
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # 生成当前注意力头内部的维度下标。
    offs_d = tl.arange(0, head_dim)
    
    # Query pointers: Q has shape (total_tokens, num_heads, head_dim)
    # 构造当前 Query 分块对应的二维设备指针矩阵。
    q_ptrs = Q + (seq_start + offs_m[:, None]) * num_heads * head_dim + off_h * head_dim + offs_d[None, :]
    
    # Load Q block - shape (BLOCK_M, head_dim)
    # 标记 Query 分块中未越过真实序列末尾的行。
    mask_m = offs_m < seq_len
    # 加载 Query 分块，并把越界行填充为零。
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    
    # Initialize output accumulators
    # 初始化在线 softmax 每个 Query 行的归一化因子。
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    # 初始化每个 Query 行的运行最大值为近似负无穷。
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1e10
    # 初始化每个 Query 行的加权 Value 累加器。
    acc = tl.zeros([BLOCK_M, head_dim], dtype=tl.float32)
    
    # Number of blocks to process
    # 向上取整得到覆盖当前序列所需的 KV 分块数量。
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    
    # Loop over K, V blocks
    # 逐块扫描当前序列中的全部 Key 和 Value。
    for block_n in range(num_blocks):
        # 计算当前 KV 分块在序列内的起始 token 下标。
        start_n = block_n * BLOCK_N
        # 生成当前 KV 分块内的序列内 token 下标。
        offs_n = start_n + tl.arange(0, BLOCK_N)
        
        # Mask for valid positions
        # 标记当前 KV 分块中位于真实序列范围内的列。
        mask_n = offs_n < seq_len
        
        # K pointers: K has shape (total_tokens, num_kv_heads, head_dim)
        # 构造转置布局的 Key 指针矩阵，以便直接计算 QK 转置乘积。
        k_ptrs = K + (seq_start + offs_n[None, :]) * num_kv_heads * head_dim + kv_head_idx * head_dim + offs_d[:, None]
        
        # Load K block - shape (head_dim, BLOCK_N)
        # 加载 Key 分块，并把越界列填充为零。
        k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
        
        # Compute QK^T - shape (BLOCK_M, BLOCK_N)
        # 计算当前 Query 分块与 Key 分块的点积。
        qk = tl.dot(q, k)
        # 对点积分数应用注意力缩放系数。
        qk = qk * scale
        
        # Apply causal mask: only attend to positions <= current position
        # 构造下三角因果掩码，禁止 Query 看到未来 token。
        mask_causal = (offs_m[:, None] + seq_start) >= (offs_n[None, :] + seq_start)
        # 把未来位置和越界位置的分数替换为近似负无穷。
        qk = tl.where(mask_causal & mask_n[None, :], qk, -1e10)
        
        # Online softmax update
        # 计算当前 KV 分块内每个 Query 行的最大分数。
        m_ij = tl.max(qk, axis=1)
        # 合并历史最大值与当前分块最大值。
        m_i_new = tl.maximum(m_i, m_ij)
        # 计算历史累加结果迁移到新 softmax 基准时的缩放系数。
        alpha = tl.exp(m_i - m_i_new)
        # 计算当前分块相对于新最大值的未归一化 softmax 权重。
        p = tl.exp(qk - m_i_new[:, None])
        
        # Rescale previous accumulator
        # 按新 softmax 基准重新缩放之前累计的加权 Value。
        acc = acc * alpha[:, None]
        
        # Load V block - shape (BLOCK_N, head_dim)
        # 构造当前 Value 分块对应的二维设备指针矩阵。
        v_ptrs = V + (seq_start + offs_n[:, None]) * num_kv_heads * head_dim + kv_head_idx * head_dim + offs_d[None, :]
        # 加载 Value 分块，并把越界行填充为零。
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        
        # Accumulate weighted values
        # 将当前 softmax 权重与 Value 相乘后累加到输出分子。
        acc = acc + tl.dot(p.to(v.dtype), v)
        
        # Update normalizer
        # 更新在线 softmax 的归一化因子。
        l_i = l_i * alpha + tl.sum(p, axis=1)
        # 保存新的运行最大值，供下一 KV 分块继续更新。
        m_i = m_i_new
    
    # Final normalization
    # 用完整归一化因子除累加结果，得到最终注意力输出。
    acc = acc / l_i[:, None]
    
    # Store output: O has shape (total_tokens, num_heads, head_dim)
    # 构造当前 Query 分块在输出张量中的二维设备指针矩阵。
    o_ptrs = O + (seq_start + offs_m[:, None]) * num_heads * head_dim + off_h * head_dim + offs_d[None, :]
    # 转换为输出数据类型，并只写入真实 Query token 对应的行。
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=mask_m[:, None])


# 定义变长 FlashAttention 内核的 Python 启动包装函数。
def flash_attention_prefill(
    # 接收打包后的 Query 张量。
    q: torch.Tensor,
    # 接收打包后的 Key 张量。
    k: torch.Tensor,
    # 接收打包后的 Value 张量。
    v: torch.Tensor,
    # 接收各序列长度的前缀和数组。
    cu_seqlens: torch.Tensor,
    # 接收注意力分数缩放系数。
    scale: float,
    # 接收 Query 注意力头数量。
    num_heads: int,
    # 接收 Key/Value 注意力头数量。
    num_kv_heads: int,
    # 接收每个注意力头的维度。
    head_dim: int,
# 声明函数返回注意力输出张量。
) -> torch.Tensor:
    """
    Optimized Flash Attention for prefill phase with variable-length sequences.
    
    Args:
        q: (total_tokens, num_heads, head_dim)
        k: (total_tokens, num_kv_heads, head_dim)
        v: (total_tokens, num_kv_heads, head_dim)
        cu_seqlens: cumulative sequence lengths
        scale: attention scale factor
    
    Returns:
        output: (total_tokens, num_heads, head_dim)
    """
    # Make tensors contiguous
    # 将 Query 整理为内存连续布局。
    q = q.contiguous()
    # 将 Key 整理为内存连续布局。
    k = k.contiguous()
    # 将 Value 整理为内存连续布局。
    v = v.contiguous()
    
    # Allocate output
    # 预分配与 Query 形状、类型和设备一致的输出张量。
    output = torch.empty_like(q)
    
    # Conservative block sizes to avoid OOM on shared memory
    # Shared memory usage ~ BLOCK_M * BLOCK_N * 4 bytes (for float32 attention scores)
    # + BLOCK_M * head_dim * 4 (for Q)
    # + BLOCK_N * head_dim * 4 (for K, V)
    # Want to keep total < 48KB for most GPUs
    
    # 对较小头维度使用较大的 Query 和 KV 分块。
    if head_dim <= 64:
        # 设置每个程序处理 64 个 Query token。
        BLOCK_M = 64
        # 设置每轮加载 64 个 Key/Value token。
        BLOCK_N = 64
    # 对中等头维度缩小分块以控制资源占用。
    elif head_dim <= 128:
        # 设置每个程序处理 32 个 Query token。
        BLOCK_M = 32
        # 设置每轮加载 32 个 Key/Value token。
        BLOCK_N = 32
    # 对更大的头维度进一步缩小计算分块。
    else:
        # 设置每个程序处理 16 个 Query token。
        BLOCK_M = 16
        # 设置每轮加载 16 个 Key/Value token。
        BLOCK_N = 16
    
    # Number of sequences
    # 累计长度数组比序列数量多一个边界，因此减一得到序列数。
    num_seqs = cu_seqlens.shape[0] - 1
    
    # Find max sequence length to determine grid size
    # 将较小的累计长度数组复制到 CPU，以计算启动网格。
    cu_seqlens_cpu = cu_seqlens.cpu()
    # 计算当前批次中的最大序列长度。
    max_seq_len = (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item()
    
    # Calculate grid dimensions - launch all kernels at once
    # 构造 Query 分块数×Query 头数×序列数的三维启动网格。
    grid = (triton.cdiv(max_seq_len, BLOCK_M), num_heads, num_seqs)
    
    # 使用计算好的网格启动变长 FlashAttention 内核。
    flash_attention_varlen_kernel[grid](
        # 依次传入 Query、Key、Value 与输出张量。
        q, k, v, output,
        # 传入各变长序列的累计边界。
        cu_seqlens,
        # 传入注意力分数缩放系数。
        scale,
        # 把 Query 头数量作为编译期参数传入。
        num_heads=num_heads,
        # 把 KV 头数量作为编译期参数传入。
        num_kv_heads=num_kv_heads,
        # 把头维度作为编译期参数传入。
        head_dim=head_dim,
        # 传入 Query 分块大小。
        BLOCK_M=BLOCK_M,
        # 传入 Key/Value 分块大小。
        BLOCK_N=BLOCK_N,
    # 完成变长 FlashAttention 内核的启动。
    )
    
    # 返回保持三维头布局的注意力输出。
    return output


# 使用 Triton JIT 编译解码阶段的 PagedAttention 内核。
@triton.jit
# 定义从分页 KV 缓存读取历史 token 的解码注意力 GPU 内核。
def paged_attention_decode_kernel(
    # 接收注意力输出张量的设备指针。
    output_ptr,
    # 接收当前解码步 Query 张量的设备指针。
    query_ptr,
    # 接收分页 Key 缓存的设备指针。
    k_cache_ptr,
    # 接收分页 Value 缓存的设备指针。
    v_cache_ptr,
    # 接收逻辑块到物理块映射表的设备指针。
    block_tables_ptr,
    # 接收各序列当前上下文长度数组的设备指针。
    context_lens_ptr,
    # 声明注意力缩放系数为编译期常量。
    scale: tl.constexpr,
    # 声明 Query 头数量为编译期常量。
    num_heads: tl.constexpr,
    # 声明 Key/Value 头数量为编译期常量。
    num_kv_heads: tl.constexpr,
    # 声明每个注意力头的维度为编译期常量。
    head_dim: tl.constexpr,
    # 声明每个物理 KV 缓存块的 token 容量。
    block_size: tl.constexpr,
    # 声明单条序列块表可容纳的最大逻辑块数。
    max_num_blocks: tl.constexpr,
    # 声明每轮处理的历史 KV token 数量。
    BLOCK_N: tl.constexpr,
# 结束 PagedAttention 内核的参数列表。
):
    """
    Optimized paged attention kernel for decode phase.
    Processes KV cache in chunks.

    The block table is gathered per token rather than per chunk, so a chunk may
    straddle any number of blocks and no relation between BLOCK_N and block_size
    is assumed. Each lane resolves its own token independently:

        token t  ->  block_tables[batch, t // block_size], slot t % block_size
    """
    # 读取当前程序负责的批次元素下标。
    batch_idx = tl.program_id(0)
    # 读取当前程序负责的 Query 头下标。
    head_idx = tl.program_id(1)
    
    # Determine which KV head this query head uses (for GQA)
    # 把当前 Query 头映射到其共享的 GQA 或 MQA KV 头。
    kv_head_idx = head_idx // (num_heads // num_kv_heads)
    
    # Load context length
    # 读取当前序列已经缓存的有效上下文 token 数量。
    context_len = tl.load(context_lens_ptr + batch_idx)
    
    # Load query: (batch_size, num_heads, head_dim)
    # 生成当前注意力头内部的维度下标。
    offs_d = tl.arange(0, head_dim)
    # 计算当前批次、当前 Query 头的一维地址偏移。
    q_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    # 加载当前解码 token 对应的完整 Query 头向量。
    q = tl.load(query_ptr + q_offset)
    
    # Initialize accumulators
    # 初始化在线 softmax 的加权 Value 累加器。
    acc = tl.zeros([head_dim], dtype=tl.float32)
    # 初始化在线 softmax 的归一化因子。
    l_i = 0.0
    # 初始化已扫描注意力分数的最大值为近似负无穷。
    m_i = -1e10
    
    # Calculate total number of chunks to process
    # 按块表最大容量计算编译期循环的最大 KV 分块数。
    max_chunks = tl.cdiv(max_num_blocks * block_size, BLOCK_N)
    
    # Process all tokens in chunks
    # 逐分块扫描该序列可能占用的全部历史 KV token。
    for chunk_idx in range(max_chunks):
        # Global token index for this chunk
        # 计算当前 KV 分块在逻辑序列中的起始 token 下标。
        token_start = chunk_idx * BLOCK_N
        
        # Only process if within valid range
        # 只处理起点仍位于真实上下文范围内的 KV 分块。
        if token_start < context_len:
            # Determine which tokens in this chunk are valid
            # 生成当前分块中每个位置的逻辑 token 下标。
            offs_n = token_start + tl.arange(0, BLOCK_N)
            # 计算每个逻辑 token 所属的逻辑缓存块编号。
            logical_block = offs_n // block_size
            # physical_block * block_size already moves the base pointer to the
            # start of the block, so what is added is the offset *within* the
            # block, not the global token index.
            # 计算每个逻辑 token 在物理缓存块内部的槽位。
            offs_in_block = offs_n % block_size

            # 标记同时位于上下文与块表容量范围内的位置。
            in_range = (offs_n < context_len) & (logical_block < max_num_blocks)

            # One block-table entry per token: a chunk is free to span several
            # blocks, and those blocks need not be adjacent in the cache.
            # 开始为当前分块中的每个 token 查询物理缓存块。
            physical_block = tl.load(
                # 定位当前序列块表中的逻辑块条目。
                block_tables_ptr + batch_idx * max_num_blocks + logical_block,
                # 只读取有效条目，并让越界位置返回 -1。
                mask=in_range, other=-1)
            # 只保留上下文内且已经分配物理缓存块的位置。
            valid = in_range & (physical_block != -1)
            # Masked-out lanes still take part in the address arithmetic, so give
            # them block 0 to keep every computed offset inside the cache.
            # 把无效位置映射到安全的 0 号块，防止地址计算越界。
            physical_block = tl.where(valid, physical_block, 0).to(tl.int64)

            # Cache: (num_blocks, block_size, num_kv_heads, head_dim)
            # 开始计算当前 KV 分块的分页缓存地址矩阵。
            kv_offset = (physical_block[None, :] * (block_size * num_kv_heads * head_dim)
                         # 加上每个 token 在物理缓存块内部的槽位偏移。
                         + offs_in_block[None, :] * (num_kv_heads * head_dim)
                         # 加上当前 KV 头的起始偏移。
                         + kv_head_idx * head_dim
                         # 加上头内维度偏移，形成二维地址矩阵。
                         + offs_d[:, None])

            # Compute attention scores for this chunk
            # 从可能不连续的物理块中收集有效 Key。
            k = tl.load(k_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            # 将 Key 转为 float32，提高后续累加的数值稳定性。
            k = tl.cast(k, tl.float32)
            # 计算当前 Query 与每个历史 Key 的缩放点积。
            score = tl.sum(q[:, None] * k, axis=0) * scale
            # 把无效缓存位置的分数替换为近似负无穷。
            qk = tl.where(valid, score, -1e10)

            # Online softmax
            # 计算当前 KV 分块中的最大注意力分数。
            m_ij = tl.max(qk)
            # 合并历史最大值与当前分块最大值。
            m_i_new = tl.maximum(m_i, m_ij)
            # 计算历史累加结果切换到新 softmax 基准时的缩放系数。
            alpha = tl.exp(m_i - m_i_new)
            # 计算当前分块的未归一化 softmax 权重。
            p = tl.exp(qk - m_i_new)

            # Rescale accumulator
            # 按新 softmax 基准重新缩放历史加权 Value 累加器。
            acc = acc * alpha
            # 使用相同系数重新缩放历史归一化因子。
            l_i = l_i * alpha

            # Accumulate weighted values
            # 使用相同分页地址收集有效 Value。
            v = tl.load(v_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            # 将 Value 转为 float32，保证累加精度。
            v = tl.cast(v, tl.float32)
            # 显式把无效位置的 softmax 权重清零。
            weight = tl.where(valid, p, 0.0)
            # 对当前分块的加权 Value 求和并累加到输出分子。
            acc = acc + tl.sum(weight[None, :] * v, axis=1)
            # 把当前分块的有效权重和加入归一化因子。
            l_i = l_i + tl.sum(weight)

            # 保存新的运行最大值，供下一 KV 分块继续更新。
            m_i = m_i_new
    
    # Normalize
    # 用完整 softmax 归一化因子除累加结果。
    output = acc / l_i
    
    # Store output
    # 计算当前批次、当前 Query 头在输出张量中的偏移。
    output_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    # 把当前注意力头的输出向量写回结果张量。
    tl.store(output_ptr + output_offset, output)


# 定义解码阶段 PagedAttention 内核的 Python 启动包装函数。
def paged_attention_decode(
    # 接收当前解码步的 Query 张量。
    query: torch.Tensor,
    # 接收分页 Key 缓存。
    k_cache: torch.Tensor,
    # 接收分页 Value 缓存。
    v_cache: torch.Tensor,
    # 接收各序列的逻辑块到物理块映射。
    block_tables: torch.Tensor,
    # 接收各序列当前有效上下文长度。
    context_lens: torch.Tensor,
    # 接收注意力分数缩放系数。
    scale: float,
    # 接收 Query 注意力头数量。
    num_heads: int,
    # 接收 Key/Value 注意力头数量。
    num_kv_heads: int,
    # 接收每个注意力头的维度。
    head_dim: int,
    # 接收每个物理 KV 缓存块包含的 token 数量。
    block_size: int
# 声明函数返回解码注意力输出张量。
) -> torch.Tensor:
    """
    Compute attention in decode mode using paged KV cache.
    
    Args:
        query: (batch_size, num_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        block_tables: (batch_size, max_num_blocks)
        context_lens: (batch_size,)
        scale: attention scale factor
    
    Returns:
        output: (batch_size, num_heads, head_dim)
    """
    # 从 Query 的第 0 维读取当前解码批大小。
    batch_size = query.shape[0]
    # 从块表宽度读取每条序列可使用的最大逻辑块数。
    max_num_blocks = block_tables.shape[1]
    
    # Make contiguous
    # 保证 Query 内存连续，以匹配内核中的线性地址计算。
    query = query.contiguous()
    
    # 预分配与 Query 形状、类型和设备一致的输出张量。
    output = torch.empty_like(query)
    
    # Chunk size for processing KV tokens
    # 根据头维度选择 KV 分块大小，以平衡并行度和资源占用。
    BLOCK_N = 64 if head_dim <= 128 else 32
    
    # 为每条序列、每个 Query 头各启动一个程序实例。
    grid = (batch_size, num_heads)
    
    # 使用二维网格启动解码阶段 PagedAttention 内核。
    paged_attention_decode_kernel[grid](
        # 传入预分配的输出张量。
        output,
        # 传入当前解码步的 Query。
        query,
        # 传入分页 Key 缓存。
        k_cache,
        # 传入分页 Value 缓存。
        v_cache,
        # 传入逻辑块到物理块映射表。
        block_tables,
        # 传入各序列当前有效上下文长度。
        context_lens,
        # 把注意力缩放系数作为编译期参数传入。
        scale=scale,
        # 把 Query 头数量作为编译期参数传入。
        num_heads=num_heads,
        # 把 KV 头数量作为编译期参数传入。
        num_kv_heads=num_kv_heads,
        # 把头维度作为编译期参数传入。
        head_dim=head_dim,
        # 把物理缓存块大小作为编译期参数传入。
        block_size=block_size,
        # 把单条序列的最大逻辑块数作为编译期参数传入。
        max_num_blocks=max_num_blocks,
        # 传入每轮扫描的 KV token 分块大小。
        BLOCK_N=BLOCK_N,
    # 完成解码阶段 PagedAttention 内核的启动。
    )
    
    # 返回保持三维头布局的解码注意力输出。
    return output


# 导入带缓存前缀的分页 prefill 实现，并使用统一别名。
from myvllm.layers.mixed_attention import mixed_paged_prefill as paged_prefix_prefill

# 定义统一封装缓存写入、FlashAttention 与 PagedAttention 的注意力层。
class Attention(nn.Module):
    # 定义注意力层构造函数。
    def __init__(
        # 接收当前 Attention 模块实例。
        self,
        # 接收 Query 注意力头数量。
        num_heads: int,
        # 接收每个注意力头的维度。
        head_dim: int,
        # 接收额外的注意力缩放系数。
        scale: float = 1.0,
        # 接收 KV 头数量；未指定时与 Query 头数相同。
        num_kv_heads: int = None,
        # 接收分页 KV 缓存的物理块大小。
        block_size: int = 16,
    # 结束注意力层构造函数的参数列表。
    ):
        # 调用 nn.Module 基类构造函数。
        super().__init__()
        # 保存 Query 注意力头数量。
        self.num_heads = num_heads
        # 保存每个注意力头的维度。
        self.head_dim = head_dim
        # 保存用户指定的额外缩放系数。
        self.scale = scale
        # 未指定 KV 头数时退化为普通多头注意力。
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        # 保存分页 KV 缓存的物理块大小。
        self.block_size = block_size
        # 先用空张量占位，实际缓存稍后由模型运行器注入。
        self.k_cache = self.v_cache = torch.tensor([])

    # 定义注意力层前向计算，并按推理阶段选择不同内核。
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # 获取当前推理调用的调度上下文与缓存元数据。
        context = get_context()
        # 读取绑定到当前注意力层的 Key 和 Value 缓存。
        k_cache, v_cache = self.k_cache, self.v_cache

        # Store current k, v into cache if cache is allocated
        # 仅在缓存已分配且存在槽位映射时写入当前 Key 和 Value。
        if k_cache.numel() > 0 and v_cache.numel() > 0 and context.slot_mapping is not None:
            # Ensure k, v are in the right shape: (num_tokens, num_kv_heads, head_dim)
            # 判断 Key 是否同时带有批次维和序列维。
            if k.dim() == 4:
                # Batched: (B, N, num_kv_heads, head_dim) -> reshape to (B*N, num_kv_heads, head_dim)
                # 解析批大小、序列长度、KV 头数与头维度。
                B, N, num_kv_heads, head_dim = k.shape
                # 把 Key 整理为缓存内核要求的三维连续布局。
                k_to_store = k.reshape(B * N, num_kv_heads, head_dim).contiguous()
                # 对 Value 执行相同的展平与连续化处理。
                v_to_store = v.reshape(B * N, num_kv_heads, head_dim).contiguous()
            # 处理输入已经是三维 token 布局的情况。
            else:
                # Already in correct shape (num_tokens, num_kv_heads, head_dim)
                # 仅确保 Key 的内存布局连续。
                k_to_store = k.contiguous()
                # 仅确保 Value 的内存布局连续。
                v_to_store = v.contiguous()
            
            # 把当前输入 token 的 Key 和 Value 写入对应分页缓存槽位。
            store_kvcache(k_to_store, v_to_store, k_cache, v_cache, context.slot_mapping, self.block_size)

        # 合并用户缩放系数与标准的 1/sqrt(head_dim) 缩放。
        scale = self.scale / (self.head_dim ** 0.5)

        # 根据上下文判断当前是否处于提示词 prefill 阶段。
        if context.is_prefill:
            # Prefill: use flash attention
            # Varlen mode: (total_tokens, num_heads, head_dim)
            # 读取打包变长 Query 序列的累计长度数组。
            cu_seqlens = context.cu_seqlens_q
            # 检查变长 prefill 所需的序列边界元数据是否存在。
            if cu_seqlens is None:
                # 缺少累计长度时抛出明确错误。
                raise ValueError("cu_seqlens_q must be provided for varlen attention")
            
            # prefix_attention_dispatch_v1
            # 若存在块表，则需要同时读取已经缓存的前缀 KV。
            if context.block_tables is not None:
                # 调用混合分页 prefill，联合关注缓存前缀和当前 token。
                o = paged_prefix_prefill(
                    # 传入 Query、分页 KV 缓存、上下文与缩放系数。
                    q, k_cache, v_cache, context, scale,
                    # 传入头数量、头维度与缓存块大小。
                    self.num_heads, self.num_kv_heads, self.head_dim, self.block_size,
                # 完成带缓存前缀的 prefill 调用。
                )
            # 不存在历史前缀块表时，处理当前打包序列中的 Query、Key 和 Value。
            else:
                # 调用变长因果 FlashAttention 完成普通 prefill。
                o = flash_attention_prefill(q, k, v, cu_seqlens, scale, 
                                            # 传入头数量、KV 头数量与头维度。
                                            self.num_heads, self.num_kv_heads, self.head_dim)
            # Output: (total_tokens, num_heads, head_dim) -> (total_tokens, num_heads * head_dim)
            # 合并头数与头维度，返回二维 token 表示。
            return o.reshape(o.shape[0], self.num_heads * self.head_dim)
        # 非 prefill 阶段进入逐 token 解码路径。
        else:
            # 从分页 KV 缓存读取完整历史上下文并计算当前步注意力。
            o = paged_attention_decode(
                # 传入当前解码步的 Query。
                q, 
                # 传入已经写入当前 Key 的分页 Key 缓存。
                k_cache, 
                # 传入已经写入当前 Value 的分页 Value 缓存。
                v_cache,
                # 传入各序列的逻辑块到物理块映射表。
                context.block_tables,
                # 传入各序列当前有效上下文长度。
                context.context_lens,
                # 传入最终注意力缩放系数。
                scale,
                # 传入 Query 头数量。
                self.num_heads,
                # 传入 KV 头数量。
                self.num_kv_heads,
                # 传入每个注意力头的维度。
                self.head_dim,
                # 传入分页缓存块大小。
                self.block_size
            # 完成解码阶段 PagedAttention 调用。
            )
            # o: (batch_size, num_heads, head_dim) -> (batch_size, num_heads * head_dim)
            # 合并头数与头维度，返回二维批次表示。
            return o.reshape(o.shape[0], self.num_heads * self.head_dim)


# 仅在直接执行本文件时进入历史性能示例。
if __name__ == "__main__":
    # Example usage
    # 创建一个 8 头、每头 64 维的注意力层并移到 GPU。
    layer = Attention(num_heads=8, head_dim=64).cuda()
    # 设置示例的批大小、序列长度与总隐藏维度。
    B, N, D = 4, 1024, 512
    # 在 GPU 上生成随机 Query 输入。
    q = torch.randn(B, N, D).cuda()
    # 在 GPU 上生成随机 Key 输入。
    k = torch.randn(B, N, D).cuda()
    # 在 GPU 上生成随机 Value 输入。
    v = torch.randn(B, N, D).cuda()
    # 为示例创建并绑定全零 Key 缓存。
    layer.k_cache = torch.zeros(B, N, D).cuda()
    # 为示例创建并绑定全零 Value 缓存。
    layer.v_cache = torch.zeros(B, N, D).cuda()
    # 创建从 token 下标到缓存槽位的顺序映射示例。
    slot_mapping = torch.arange(N).cuda()

    # 先执行 10 次预热，减少首次编译与冷启动对计时的影响。
    for _ in range(10):  # Warm-up iterations
        # 运行一次注意力前向，并丢弃预热输出。
        _ = layer(q, k, v)

    # 导入标准库 time，用于记录前向计算耗时。
    import time
    # 创建列表以保存每次正式测量的耗时。
    times = []
    # 连续执行 100 次前向计算，用于统计平均耗时。
    for _ in range(100):  # Timing iterations
        # 等待此前 CUDA 工作完成，确保起始时间准确。
        torch.cuda.synchronize()
        # 记录本次前向计算开始时刻。
        start_time = time.time()
        # 执行一次待测注意力前向并保留输出引用。
        output_tensor = layer(q, k, v)
        # 等待本次异步 CUDA 计算结束，确保结束时间准确。
        torch.cuda.synchronize()
        # 记录本次前向计算结束时刻。
        end_time = time.time()
        # 把本次完整 GPU 前向耗时加入统计列表。
        times.append(end_time - start_time)
    # 计算全部测量的平均耗时。
    avg_time = sum(times) / len(times)
    # 将平均耗时转换为毫秒并打印。
    print(f"Average inference time over 100 runs: {avg_time * 1000:.4f} ms")
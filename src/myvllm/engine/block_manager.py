"""Paged KV ownership for chunked prefill and decode."""
# 导入 deque 所需接口
from collections import deque
# 导入 blake2b 所需接口
# 导入 struct 所需接口


# 保存单个物理页的身份与引用
class Block:
    # 初始化当前对象的状态
    def __init__(self, block_id):
        # 设置物理页号
        self.block_id = block_id
        # 用 -1 标记尚未建立有效前缀身份
        # 初始没有活跃请求引用此页
        self.ref_count = 0
        # 清除该页原先登记的 Token 内容
        # 完整页 KV 尚未确认写完，不能共享


    # 清除旧身份并建立首次页引用
    def reset(self):
        # 用 -1 标记尚未建立有效前缀身份
        # 新分配的物理页先由当前请求独占
        self.ref_count = 1
        # 清除该页原先登记的 Token 内容
        # 完整页 KV 尚未确认写完，不能共享


# 管理分页分配、前缀共享与空闲页驱逐
class BlockManager:
    # 初始化当前对象的状态
    def __init__(self, num_blocks, block_size):
        # 设置每页 Token 数
        self.block_size = block_size
        # 为每个物理页建立独立的身份记录
        self.blocks = [Block(i) for i in range(num_blocks)]
        # 用前缀身份定位已驻留物理页
        # 所有物理页初始都可分配
        self.free_block_ids = deque(range(num_blocks))
        # 设置活跃引用的物理页集合
        self.used_block_ids = set()
        # 设置前缀缓存开关
        # 设置统计信息




    # 覆盖一个空闲页并淘汰旧缓存
    def _allocate_block(self, block_id):
        # 设置当前物理页记录
        block = self.blocks[block_id]
        # 只有没有活跃引用的页才允许覆盖
        assert block.ref_count == 0
        # 固定此页，使其不再被当作空闲页分配
        self.free_block_ids.remove(block_id)
        # 将此页纳入活跃引用集合
        self.used_block_ids.add(block_id)
        # 重置页身份并建立第一个引用
        block.reset()
        # 更新物理页重分配次数
        # 返回当前物理页记录
        return block

    # 归还零引用页并保留就绪内容
    def _deallocate_block(self, block_id):
        # 设置当前物理页记录
        block = self.blocks[block_id]
        # 确认该页刚失去最后引用，且尚未入空闲队列
        assert block.ref_count == 0 and block_id in self.used_block_ids
        # 从活跃引用的物理页集合移除此项
        self.used_block_ids.remove(block_id)
        # 归还到队尾，之后优先覆盖更早空闲的页
        self.free_block_ids.append(block_id)

    # 先固定命中页再分配缺失页
    def can_allocate(self, seq):
        return seq.num_blocks <= len(self.free_block_ids)

    def allocate(self, seq):
        assert not seq.block_table and seq.num_cached_tokens == 0
        assert self.can_allocate(seq), "Insufficient free KV pages"
        while len(seq.block_table) < seq.num_blocks:
            # 覆盖最早空闲的物理页
            block = self._allocate_block(self.free_block_ids[0])
            # 向逻辑到物理页表追加本次内容
            seq.block_table.append(block.block_id)


    # 归还请求持有的所有页引用
    def deallocate(self, seq):
        # Returning prefix pages last makes them recent in the free-page LRU.
        # 尾页先归还，让前缀页在空闲队列中更靠后
        for block_id in reversed(seq.block_table):
            # 设置当前物理页记录
            block = self.blocks[block_id]
            # 每次归还必须对应一个真实页引用
            assert block.ref_count > 0
            # 只归还当前请求的一份引用
            block.ref_count -= 1
            # 该页已无使用者，需要从空闲状态转回占用状态
            if block.ref_count == 0:
                # 归还零引用页并保留就绪内容
                self._deallocate_block(block_id)
        # 初始化逻辑到物理页表
        seq.block_table = []
        # 请求归还页后清空缓存前缀长度
        seq.num_cached_tokens = 0

    # 检查是否有空间容纳末尾 Token
    def can_append(self, seq):
        # 尾页仍有空间，或还能再分配一个空闲页
        return seq.num_blocks <= len(seq.block_table) or bool(self.free_block_ids)

    # 为增长后的序列补充分页
    def append(self, seq):
        # 为尚未命中的逻辑页逐一补充分配
        while len(seq.block_table) < seq.num_blocks:
            # 覆盖最早空闲的物理页
            block = self._allocate_block(self.free_block_ids[0])
            # 向逻辑到物理页表追加本次内容
            seq.block_table.append(block.block_id)


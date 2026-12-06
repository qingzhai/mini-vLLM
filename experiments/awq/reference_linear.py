"""PyTorch W4A16 inference with the AutoAWQ GEMM checkpoint layout.

Packed weights remain resident. Each forward reconstructs the current FP16
weight matrix before calling PyTorch matmul.
"""
import torch
from torch import nn


# 保存 AutoAWQ 打包权重
class AWQLinear(nn.Module):
    # 初始化当前对象的状态
    def __init__(self, qweight, qzeros, scales, group_size=128):
        # 初始化当前对象的状态
        super().__init__()
        # 设置输入通道数
        self.in_features = qweight.shape[0]
        # 设置输出通道数
        self.out_features = qweight.shape[1] * 8
        # 设置每组量化通道数
        self.group_size = group_size
        # 确认数值类型符合该执行路径
        assert qweight.dtype == qzeros.dtype == torch.int32
        # 确认数值类型符合该执行路径
        assert scales.dtype in (torch.float16, torch.bfloat16)
        # 每个输入通道必须能完整划入量化组
        assert self.in_features % group_size == 0
        # 检查张量形状与本轮数据一致
        assert qzeros.shape == (self.in_features // group_size, self.out_features // 8)
        # 检查张量形状与本轮数据一致
        assert scales.shape == (self.in_features // group_size, self.out_features)
        # 把打包权重登记为随模型移动的非训练张量
        self.register_buffer("qweight", qweight.contiguous())
        # 保存每组打包的 Zero Point
        self.register_buffer("qzeros", qzeros.contiguous())
        # 保存每组缩放系数，保持 Checkpoint 原类型
        self.register_buffer("scales", scales.contiguous())

    def forward(self, x):
        if x.dtype != torch.float16 or x.shape[-1] != self.in_features:
            raise ValueError("AWQLinear expects FP16 activations matching in_features")
        return x @ dequantize_reference(self)


# 按 AutoAWQ 位序解包，并按组反量化权重
def dequantize_reference(layer):
    """Decode packed INT4 weights and zero points into a FP16 matrix."""
    # 设置权重所在设备
    device = layer.qweight.device
    # 设置 AutoAWQ nibble 位移顺序
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=device, dtype=torch.int32)
    # 按 AutoAWQ 位序解出全部权重整数
    q = ((layer.qweight[:, :, None] >> shifts) & 15).reshape(layer.in_features, -1)
    # 按相同位序解出每组 Zero Point
    z = ((layer.qzeros[:, :, None] >> shifts) & 15).reshape(layer.in_features // layer.group_size, -1)
    # 将组级 Zero Point 扩展到各输入通道
    z = z.repeat_interleave(layer.group_size, dim=0)
    # 将组级 Scale 扩展到各输入通道
    scale = layer.scales.float().repeat_interleave(layer.group_size, dim=0)
    # 生成本次矩阵乘需要的 FP16 权重
    return ((q - z).float() * scale).half()

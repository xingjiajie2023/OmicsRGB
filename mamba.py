import torch
import os
from PIL import Image
import numpy as np

from torchnssd import BiMamba2_1D, BiMamba2_2D

Mult_omics_file = 'data/Cell/all2/cell-color3'
# 假设 img_array_stack 是你的图像数组，形状为 (batch_size, height, width, channels)
# img_array_stack = ...
mult_omsic = [os.path.join(Mult_omics_file, f) for f in os.listdir(Mult_omics_file) if f.endswith('.png')]
images = []
for file in mult_omsic:
    try:
        # 使用 PIL 库加载图像
        img = Image.open(file)
        images.append(img)
    except Exception as e:
        print(f"无法读取图像: {file}, 错误信息: {e}")
img_arrays = [np.array(img) for img in images]
if img_arrays:
    img_array_stack = np.stack(img_arrays)  # 将所有图像堆叠为一个数组
    print(f"图像数组形状: {img_array_stack.shape}")

# 转换为 PyTorch 张量
img_tensor = torch.tensor(img_array_stack, dtype=torch.float32).cuda()

# 获取输入特征数
batch_size, height, width, channels = img_tensor.shape

# 创建模型实例，使用 channels 作为输入特征数
net_n = BiMamba2_2D(channels, 128, 32).cuda()  # 假设 128 和 32 是其他超参数

# 设置模型为评估模式
net_n.eval()

# 调整形状为 (batch_size, channels, height, width)
img_tensor = img_tensor.permute(0, 3, 1, 2)  # 维度顺序调整

# 进行前向传播
with torch.no_grad():  # 禁用梯度计算
    output = net_n(img_tensor)
print(img_tensor.shape)
# 打印输出
print(output)

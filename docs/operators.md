# FlagCV 算子与平台支持

C++ 目标由调用方预分配，与源图像同形状、同深度，支持 1–4 个交错通道和独立
字节 pitch；允许精确原地别名及同一显存分配内不相交的 ROI，不允许部分像素重叠。
可选 mask 为同尺寸单通道 8U，零值处保留原目标像素。Python Core 评测使用连续
单通道输入，不代表完整功能矩阵。

| 算子 | C++ 语义范围 | Python Core 评测范围 |
| --- | --- | --- |
| `add` | 8U/16U 饱和，16F/32F；可选 mask | 8U/32F |
| `subtract` | 8U/16U 饱和，16F/32F；可选 mask | 8U/32F |
| `multiply` | 8U/16U 饱和，16F/32F；默认单位缩放，显式有限 `scale` 仅支持 32F | 8U/32F，单位缩放 |
| `bitwise_and` | 全部 `Depth`，含浮点存储位；可选 mask | 8U |
| `bitwise_not` | 全部 `Depth`，含浮点存储位；可选 mask | 8U |
| `flip` | 全部 `Depth`，逐位搬运；正值反转列、零反转行、负值同时反转 | 8U/32F，三种方向 |

16U multiply 的原生性能对照使用乘积落在 int32 范围内的共同输入域。参考例外
和数值规则见[数值验收](numerical-tolerance.md)，接口见 [C++ 指南](cpp-operators.md)。

## 平台支持范围

| 后端 / 设备 | 工具链与状态 |
| --- | --- |
| `amd` / W7900D | ROCm 7.2.4、FlagTree `0.7.0+amd3.6`、`gfx1100` wave32。功能及安装与集成测试已通过，未启用 ATen 原生比较。 |
| `hygon` / BW1000 | DTK 26.04、FlagTree `0.7.0+hcu3.6`、`gfx936` wave64。功能及安装与集成测试已通过，ATen 仅在[限定 Python 域](hip-validation.md#python-原生比较覆盖)可用。 |
| `hygon` / BW1101 | DTK 26.10、FlagTree `0.7.1a1+hcu3.6`、`gfx938` wave64。功能及安装与集成测试已通过，ATen 原生比较待验证、未启用。 |
| `nvidia` / H100 80GB HBM3 | CUDA 12.8.93、FlagTree `0.7.1.dev20261125`、SM90。六算子实卡运行、PTX Scratch ABI、安装与集成、同卡 OpenCV CUDA 对照通过。见 [H100 验证与基线](nvidia-validation.md#h100-80gb-hbm3-支持状态)。 |
| `nvidia` / H20 | CUDA 12.8.93、FlagTree `0.7.1.dev20261125`。六算子实卡运行、安装及同卡对照通过。Optest 原生延迟已补采，NCU 计数器未取得。见 [H20 验证与历史记录](nvidia-validation.md#h20-支持状态)。 |
| `iluvatar` | Preview：提供 CoreX 后端，原生执行待验证。 |
| `mthreads` | Preview：提供 MUSA 后端，原生执行待验证。 |
| `thead` | Preview：提供 PPU 后端，原生执行待验证。 |
| `ascend` | Planned。[C++ 构建拒绝启用](../backends/ascend/CMakeLists.txt)。 |

AMD/Hygon 功能验证覆盖双设备 C++ API（含便利重载）、外部原生 stream、SDK 设备
状态恢复、Python 评测和安装包集成。见[固定版本的 HIP 验证记录](https://github.com/qcxl99/FlagCV/blob/adc01fda1014a530f2a844ad28746829e46a2da0/docs/hip-validation.md#六算子整改验证)。

[AMD/Hygon 指南](hip-validation.md) · [NVIDIA 指南](nvidia-validation.md)。

### Preview 资格

Preview 后端应核对实际编译器、产物参数布局及 scratch 语义，并完成设备上的公开
API 验证；仅能构建插件不是原生执行资格。

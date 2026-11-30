# 正确性验收

OpenCV CPU 决定语义和精度。Python 参考使用 `reference/<op>.py` 中的 `cv2`
实现，C++ 验收调用 `cv::Mat` 版本。OpenCV CUDA 用于同设备性能对照。

| 规则 | 当前用例 |
| --- | --- |
| 整数输出逐位一致 | 8U/16U add、subtract、multiply。新增整数和插值模式也从逐位一致开始。 |
| 存储位模式逐位一致 | bitwise_and、bitwise_not、flip，包含浮点存储的符号位与 NaN 载荷。 |
| 逐元素浮点误差 | 算术 32F 使用 `atol=0, rtol=1e-5`，16F 使用 `atol=0, rtol=1e-4`。要求满足 `abs(actual - expected) ≤ atol + rtol * abs(expected)`。同号无穷和同位置 NaN 单独比较。 |
| 可审查例外 | 只有明确声明算子、参数、输入域及可复现舍入差异时才允许 ±1 LSB。当前未声明 LSB 例外。 |
| 结构化输出 | 由算子定义比较方法。提交输出结构、匹配规则与空输出、并列、顺序等边界用例。 |

Python 与 C++ 浮点阈值来自 [tolerance.json](../helpers/tolerance.json)。掩码外像素、ROI 外字节和
只读输入都执行独立的逐字节比较。

## 16U 乘法

16U 乘法采用饱和语义，最大输出为 65535。单位缩放的 `1×1 U16C1` 逐元素乘法
使用数学参考，将两个操作数转换为无符号 32 位整数后计算 `min(a * b, 65535)`，
要求逐位一致。其余已验证尺寸使用关闭优化的 OpenCV CPU 参考。
复现见 [C++ GPU 功能测试](../tests/cpp/test_gpu.cpp)中的 `multiply_u16_saturation`。

原生性能对照在计时前验证正确性。两个操作数均限定在 `[0, 32767]`，
用 `input_domain=u16_product_in_i32` 标记。

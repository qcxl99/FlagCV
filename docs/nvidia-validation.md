# NVIDIA Backend Guide

## 工具链

[NVIDIA provider](../backends/nvidia/compiler.py)要求
`flagtree-nvidia==0.7.1.dev20261125` 及同一发行包提供的 Triton 3.6.0。
从 [FlagOS 软件索引](https://resource.flagos.net/repository/flagos-pypi-daily/simple/flagtree-nvidia/)
安装到独立目录，并核对编译子进程使用的发行版和模块路径：

```sh
python -m pip install --no-deps --target /opt/flagcv-flagtree \
  --index-url https://resource.flagos.net/repository/flagos-pypi-daily/simple \
  flagtree-nvidia==0.7.1.dev20261125
export PYTHONPATH="/opt/flagcv-flagtree:${PYTHONPATH:-}"
export FLAGCV_PYTHON="$(command -v python)"
"$FLAGCV_PYTHON" -c 'import importlib.metadata as m, triton; print(m.version("flagtree-nvidia"), triton.__version__, triton.__file__)'
```

确认输出版本与上述 pin 一致，且 `triton.__file__` 指向这份 wheel
安装的 `triton/__init__.py`。

## 构建和测试

使用 CUDA Toolkit 和兼容驱动。C++ GPU 功能测试需要 OpenCV 5 `core`；
原生 OpenCV CUDA 对照与 bridge 还需要面向目标 GPU 构建的 `cudaarithm`。
Python 验证需要 CUDA Torch 和可导入的 CPU `cv2`。将 `OpenCV_DIR` 设为
`OpenCVConfig.cmake` 所在目录，并选择一张可用的卡（`GPU_UUID`）。

```sh
cmake -S . -B build-nvidia -DCMAKE_BUILD_TYPE=Release \
  -DFLAGCV_BACKENDS=nvidia -DFLAGCV_BUILD_TESTS=ON -DFLAGCV_TEST_NVIDIA=ON \
  -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-nvidia --parallel
ctest --test-dir build-nvidia -L host --output-on-failure
CUDA_VISIBLE_DEVICES="$GPU_UUID" ctest --test-dir build-nvidia -L nvidia --output-on-failure
CUDA_VISIBLE_DEVICES="$GPU_UUID" GEMS_VENDOR=nvidia \
  python -m pytest -q tests/test_*.py --builtin --device cuda:0
```

以下命令运行构建、[安装与集成测试](testing.md#安装与集成测试)和性能验证，另需 `cudaarithm`。

```sh
CUDA_VISIBLE_DEVICES="$GPU_UUID" python tools/check_merge.py --profile nvidia \
  --opencv-dir "$OpenCV_DIR" --output /tmp/flagcv-nvidia
```

### Scratch ABI

[PTX 产物校验](../compiler/flagcv_codegen/scratch_abi.py)要求两种 scratch
大小显式为零，并核对两个尾部 64 位指针的参数布局。Runtime 在加载前核对尾参数
数量。见[通用 ABI 合同](architecture.md#scratch-abi-qualification)。

## Benchmarking

从 FlagCV 源码根目录运行。选择 `GPU_UUID`，将 `OP` 设为
[算子元数据](../conf/operators.yaml)中的 ID，将 `REFERENCE_CHIP` 设为设备名称
去掉 `NVIDIA ` 前缀后的值。原生对照通过 bridge 写入调用方预分配的输出，
并使用调用方的 stream。

```sh
cmake -S adapters/opencv_cuda -B build-opencv-cuda -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-opencv-cuda --parallel
export FLAGCV_OPENCV_LIBRARY="$PWD/build-opencv-cuda/libflagcv_opencv_cuda.so"
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -m pytest -q benchmark -m "$OP" \
  --builtin --device cuda:0 --baseline auto --record json --output /tmp/flagcv-core.json
```

加入 `--base-data PATH` 可读取[已发布基线](benchmark.md#原生与外部比较)。
重新采集时，使用该基线对应的 Optest checkout 中的通用注册入口。采集需要能
读取硬件计数器的 Nsight Compute (`ncu`)；容器中的 `libcuda.so.1` 和 PTX
JIT 编译库须与宿主驱动匹配。为每次采集指定新的输出和报告目录。

```sh
COLLECT=/path/to/optest/src/nv_baseline/collect_registered.py
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops "$OP" \
  --output /tmp/flagcv-native-baseline.json --report-dir /tmp/flagcv-native-ncu
```

可选 `--plan` 在 Host 上解析注册和命令，或用 `--check` 做环境预检和单用例功能验证。
省略 `--ops` 可采集全部已注册用例。计时、结果字段和换算规则见[性能测试](benchmark.md)。

设备验证范围见[平台支持清单](operators.md#平台支持范围)。

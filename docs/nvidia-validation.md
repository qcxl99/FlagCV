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
安装的 `triton/__init__.py`，而不是另一个 Triton 安装。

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

## 单算子原生基线采集

从 FlagCV 源码根目录执行。Bridge 复用调用方的预分配输出和原生 stream。
使用含 [portable collector 注册](https://github.com/qcxl99/optest/commit/baf494fdc70d9a25506c6717a3cfcc4c0666564d)
的 Optest checkout，同时包含[采集器兼容修复](https://github.com/qcxl99/optest/commit/f8439d47bd10e2afd682566d220625923728ea8d)。
采集器须支持从启动开始按 NVTX 区间匹配，并识别当前 NCU CSV 的时长和字节单位。实际采集还需可读硬件计数器的 `ncu`。先用小
kernel 验证能生成和读回报告。容器中的 `libcuda.so.1` 和 PTX JIT 编译库
须与宿主驱动匹配。

```sh
cmake -S adapters/opencv_cuda -B build-opencv-cuda -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-opencv-cuda --parallel
export FLAGCV_OPENCV_LIBRARY="$PWD/build-opencv-cuda/libflagcv_opencv_cuda.so"
COLLECT=/path/to/optest/src/nv_baseline/collect_registered.py
REFERENCE_CHIP='H100 80GB HBM3'
python "$COLLECT" FlagCV "$PWD" --reference-chip "$REFERENCE_CHIP" --ops add --plan
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops add --check
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops add \
  --output /tmp/flagcv-add-baseline.json --report-dir /tmp/flagcv-add-ncu
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops add,subtract,multiply,bitwise_and,bitwise_not,flip \
  --output /tmp/flagcv-h100-baseline.json --report-dir /tmp/flagcv-h100-ncu
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -m pytest -q benchmark --builtin --device cuda:0 \
  --benchmark-profile default --base-data /tmp/flagcv-h100-baseline.json \
  --record json --output /tmp/flagcv-h100-core.json
```

`--plan` 解析注册和命令，无需 GPU。`--check` 只运行环境预检与单用例功能检查。
显式指定 `--reference-chip`，使采集独立于 Optest checkout 的默认配置。
参考标签须与设备名称去掉 `NVIDIA ` 前缀后的值一致。H20 复现使用
`--reference-chip H20` 并指定单独的输出文件。物理设备由
`CUDA_VISIBLE_DEVICES` 选择，每次采集使用新报告目录。
对照原生延迟与候选耗时使用相同的非 Graph 计时协议。冷缓存 NCU 报告用来
记录资源证据。等效换算需要与实际参考卡匹配的实测系数。缺系数时记录原始
比值和原因，保留可用的同卡 OpenCV CUDA 正式对照。结果字段见[性能测试](benchmark.md)。

## H100 80GB HBM3 支持状态

单卡 SM90，驱动 580.126.20，CUDA 12.8.93、FlagTree `0.7.1.dev20261125`、
Torch `2.13.0+cu130` 和 OpenCV 5.0.0。已验证六算子实卡运行、安装包迁移与集成、
同卡 OpenCV CUDA 对照，以及 92 例 Python Core 与 C++ 的实际分派一致性。

[Optest 的 H100 基线](https://github.com/qcxl99/optest/blob/7ac541791353beafb617b8ab85fe25647e2ca4a5/data/op_flagcv_h100_80gb_hbm3_perf_baseline.json)
包含 92 例原生延迟及单次冷缓存 NCU 报告索引。使用 `--base-data` 读取。
缺少同型号实测系数时保留延迟和可比的原始速度比，等效性能留空。

## H20 支持状态

2026-11-27 在 SM90 上使用驱动 595.58.03、CUDA 12.8.93、FlagTree
`0.7.1.dev20261125`、Torch `2.10.0+cu128` 和 OpenCV 5.0.0 验证六算子、
安装与集成及同卡 OpenCV CUDA 对照。Optest 补采 92 例原生延迟，NCU 计数器不可用。

[2026-11-25 H20 基线归档](https://github.com/qcxl99/FlagCV/blob/9e275e0ccd4abed679d25faf07644e5d91f200e8/docs/baselines/nvidia-h20-2026-11-25/README.md)
记录当时的环境和计时协议，并链接固定版本的双卡原始结果和冻结用例清单。

## Scratch ABI

[产物校验](../compiler/flagcv_codegen/scratch_abi.py)要求 global 和 profile
scratch 大小均显式为零，并比对 PTX 入口的参数布局，包括两个尾部 64 位指针；
Runtime 在加载前核对尾参数数量。见[通用合同](architecture.md#scratch-abi-qualification)。

设备验证与采集状态见[平台支持清单](operators.md#平台支持范围)。

# 添加 Triton 算子及 C++ 调用链

新增算子依次接入 C++ 入口、lowering、kernel registry 和编译计划。
内部 Python 评测复用同一 kernel、registry 和 plan。Runtime 缓存、编译和分派顺序
见[架构](architecture.md#compile-and-launch-path)。

## 1. 声明 C++ 接口

按 OpenCV 模块归属在 `include/flagcv/{core,imgproc}.hpp` 声明接口，在
`src/{core,imgproc}/<family>.cpp` 实现。显式入口以 `Handle&` 开头，以
带默认值的 `Stream` 结尾，调用 lowering 后将 `LoweredOp` 和 stream 交给
runtime。便利重载通过 `detail::currentHandle()` 调用显式入口。参照
[bitwise.cpp](../src/core/bitwise.cpp)和 [C++ 接口](cpp-operators.md#explicit-and-convenience-calls)。

调用方预分配 `dst`，并持有图像设备内存和 native stream，直到异步工作完成。
定义算子的 dtype、通道、饱和或舍入、mask、pitch、ROI 及别名语义。
见[操作数与 stream](cpp-operators.md#operands-and-streams)及[数值规则](numerical-tolerance.md)。

## 2. 构造 LoweredOp

在 `src/lowering/lowering.hpp` 声明 lowering，并在同族实现中用
`to_spec()` 和 `require_same_layout()` 等辅助函数校验尺寸、dtype、通道、
基地址对齐、独立 pitch 及索引范围。检查原地别名和 ROI 重叠，防止读写竞争。
公开 API 的 pitch 以字节计，`ImageSpec::row_stride` 以元素计。可选 mask
是同尺寸单通道 8U，零值处保留已初始化的目标像素。参照
[pointwise.cpp](../src/lowering/pointwise.cpp)和 [flip.cpp](../src/lowering/flip.cpp)。

```cpp
LoweredOp op;
op.kernel = "my_op";
op.add_image(s1);  // to_spec(src1, "src1")
op.add_image(s2);  // to_spec(src2, "src2")
op.add_image(d);   // to_spec(dst, "dst")
op.add_hinted_param("width", s1.width);
op.add_param("height", s1.height);
op.add_hinted_param("src1_row_stride", s1.row_stride);
op.add_hinted_param("src2_row_stride", s2.row_stride);
op.add_hinted_param("dst_row_stride", d.row_stride);
op.add_constexpr("CHANNELS", s1.channels);
```

参数的选择决定编译缓存如何复用：

| 方法 | 传给 kernel 的方式 | 缓存特化规则 |
| --- | --- | --- |
| `add_param` | 运行期 i32/i64 参数 | 按整数类型特化，不按具体数值特化 |
| `add_hinted_param` | 运行期参数，附带整除提示 | 在类型之外，按是否能被 16 整除特化 |
| `add_constexpr` | 编译期常量 | 具体数值进入缓存 key |

模式和通道数这类小集合适合 constexpr。尺寸与 stride 使用运行期参数；影响
向量化的 width、row stride 可加 divisibility hint。图像内容不进入缓存 key。

## 3. 实现 kernel 并登记编译计划

在 `kernels/common/<family>.py` 实现可直接编译的 `@triton.jit` 入口。
参数依次为 `op.images` 对应的 `<ImageSpec.name>_ptr`、与 lowering 同名同序的
`op.params`、编译计划提供的调优 constexpr。

```python
@triton.jit
def my_op_kernel(
    src1_ptr, src2_ptr, dst_ptr,
    width, height,
    src1_row_stride, src2_row_stride, dst_row_stride,
    CHANNELS: tl.constexpr,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    # 实现操作语义；row_stride 以元素计，行偏移使用足够宽的整数。
    ...
```

编译器检查参数名和顺序。用足够宽的整数计算行偏移，处理 tile 边界、独立行距和
交错通道，保护 padding，并将可选 mask 合并到 store 谓词。参照
[pointwise.py](../kernels/common/pointwise.py)。

在 [kernel registry](../kernels/registry.json) 的 `kernels` 数组中加入条目：

```json
{
  "name": "my_op",
  "source": "common/my_op.py",
  "function": "my_op_kernel",
  "plan": "my_op"
}
```

`name` 与 `op.kernel` 一致，`source` 相对 registry 目录，`function` 指向
JIT 入口。将导入的共享源码列入 `dependencies`，纳入编译身份和安装包。
优先复用现有 plan，新 plan 登记到 [providers.py](../compiler/flagcv_codegen/providers.py)。

```python
def plan_my_op(request, facts):
    # block 和 warp 应按 facts 中的平台约束选择，或复用签名相容的已有 plan。
    block_x = _power_of_two_at_most(max(facts["tile"] // 4, 64))
    tuning = {"BLOCK_X": block_x, "BLOCK_Y": 1}
    grid = [
        {"product": ["width", "CHANNELS"], "block": block_x},
        {"product": ["height"], "block": 1},
        1,
    ]
    return tuning, min(4, facts["max_warps"]), grid


PLANS["my_op"] = plan_my_op
```

`tuning` 的键与尾部 constexpr 一致。grid 表达式引用 lowering 参数，由
runtime 代入实际尺寸计算。Provider 根据设备约束和编译期参数选 tile 与 warp。
平台 registry 优先，命中后编译失败直接报告。见
[kernel 解析](architecture.md#kernel-resolution)和 [Scratch ABI](architecture.md#scratch-abi-qualification)。

## 4. 接入构建与验证

新增 C++ 源文件加入 [src/CMakeLists.txt](../src/CMakeLists.txt) 的
`add_library(flagcv ...)`。公开头文件和公共 kernel 由现有安装规则打包。
C++ 用公开 API、Python 用独立参考与 OpenCV CPU 核对。覆盖 dtype、通道、尺寸、
pitch、ROI、mask、原地操作、stream 及输入和 guard 字节。见[测试指南](testing.md)、
[性能测试](benchmark.md)和[贡献指南](../CONTRIBUTING.md)，同步[算子清单](operators.md)。

### Python 评测与候选注入

1. 在 `reference/<op>.py` 实现 OpenCV CPU 参考，在 `tests/test_<op>.py`
   接入正确性测试，在 [candidate adapter](../helpers/kernel_candidate.py)
   接入参数编码和 prepared launch。
2. 在 [Core workload](../workloads/core.py) 登记配置。参考
   [输入构造](../workloads/add.py)和 [benchmark 入口](../benchmark/test_add_benchmark.py)。
   Python benchmark 与采集 recipe 共用输入定义，C++ 用例从同一 Core 定义生成。
3. 有语义等价、同 stream 写入预分配输出的原生比较器时，按
   [recipe 示例](../baseline/add.py)接入，并复用[正确性预检](../baseline/__recipe.py)。
   同步[算子元数据](../conf/operators.yaml)、[pytest marker](../pytest.ini)
   和 recipe 名。采集命令见 [NVIDIA 指南](nvidia-validation.md#benchmarking)。

使用算子的 `@pytest.mark.OP` 选择工作负载和 OpenCV CPU 参考。
`--builtin` 使用生产编译和分派配置。使用 `--override OP:FILE[:FUNCTION]`
注入候选，或使用 `--reference FILE:FUNCTION` 校验独立参考。旧 Case ID
仍可用于选择用例，JSON 同时记录其稳定 ID。

```sh
python -m pytest benchmark -m add --list-cases --output /tmp/add-cases.json
python -m pytest tests/test_add.py --device cpu --ref-as-candidate
python -m pytest tests/test_add.py --override add:/path/to/candidate.py --device cuda:0
python -m pytest benchmark -m add --profile-only --builtin --case-id "$CASE_ID" \
  --profile-warmup 10 --profile-iterations 1
```

`--dummy-candidate add` 核对候选调用覆盖，并将结果写入
`--dummy-report PATH`。Profiling 在预热后进入
`pytest_flaggems_profile_scope(backend, case_id)`，插件可在该作用域采集。

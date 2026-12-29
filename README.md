# coreml-ane-iphone-demo (`iPhoneComputeBench`)

面向 iPhone（含国行机型，100% 本地离线，不依赖 Apple Intelligence）的端侧 **Apple ANE (NPU) / GPU / CPU** 三端推理对比与硬件调度验证 Demo。

内置三大实测模块，覆盖 **Qwen3-0.6B 端侧大语言模型（满血 ANE 适配）**、**Core ML 残差卷积网络** 与 **Metal 底层 GPU 硬件时间戳实锤**。

---

## 核心特性

1. **Tab 1 · 千问 0.6B（`Qwen3-0.6B` 满血 ANE 对话实测）**
   - 原生 Core ML（iOS 18+ `MLState` Stateful KV-Cache），零第三方推理框架，纯 Swift Byte-Level BPE 分词器；
   - 5 项 ANE 专项改造（`1×1 Conv2d` 4D NCHW、`INT8 per-channel`、`STEP=4` 批量步进、16 块切分 `lm_head`、14+14 两段分片 + 残差流缩放防 FP16 `inf` 溢出），全部 **212 个权重层 100% 落入 ANE**；
   - 支持切换 **CPU / GPU / NPU (ANE) / Auto**，实时展示 **`MLComputePlan` 三色硬件比例条 + 算子明细**、分阶段加载/编译进度条、TTFT 首字延迟、Decode `tok/s` 与进程 CPU 占用率。
2. **Tab 2 · Core ML 卷积三端验证（`BenchConvNet`）**
   - 预置 100% ANE 友好的 FP16 残差卷积模型（输入 `[1, 3, 224, 224]`），支持一键 CPU / GPU / NPU 三端测速对比、加速比与输出一致性误差校验。
3. **Tab 3 · Metal GPU 实锤（`MPSMatrixMultiplication` vs `Accelerate`）**
   - 绕过 Core ML 调度黑盒，直接对比 Metal GPU 与 CPU BLAS (`cblas_sgemm`) 的 FP32 矩阵乘法（512–2048 规模），直读 `MTLCommandBuffer.gpuStartTime` / `gpuEndTime` 芯片级真实 GPU 耗时。

---

## 快速上手（iPhone 真机）

> **说明**：因 GitHub 单文件 100 MB 限制，仓库未提交 `Qwen3_Part1.mlpackage` / `Qwen3_Part2.mlpackage`（合计 ~860 MB），运行下方命令即可一键自动下载并导出（国内 ModelScope CDN，约 1–2 分钟）。

### 1. 生成 Qwen3-0.6B 满血 ANE 模型分片
```bash
# 创建 Python 环境并安装依赖
uv venv --python 3.12 .venv-export
uv pip install --python .venv-export/bin/python torch transformers coremltools safetensors

# 从 ModelScope 下载 Qwen/Qwen3-0.6B 原始权重
mkdir -p models/Qwen3-0.6B
BASE="https://modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master"
curl -fL "$BASE/config.json" -o models/Qwen3-0.6B/config.json
curl -fL "$BASE/tokenizer_config.json" -o models/Qwen3-0.6B/tokenizer_config.json
curl -fL "$BASE/tokenizer.json" -o models/Qwen3-0.6B/tokenizer.json
curl -fL "$BASE/model.safetensors" -o models/Qwen3-0.6B/model.safetensors

# 导出 14+14 两段 INT8 Stateful 满血 ANE 模型
.venv-export/bin/python scripts/export_qwen3_stateful.py
```

### 2. 编译并安装到 iPhone
1. 打开 `iPhoneComputeBench.xcodeproj`。
2. 在 Target → **Signing & Capabilities** 中选择你的 Apple ID Team（按需修改 Bundle Identifier）。
3. 连接 iPhone 真机（推荐 iOS 18+），按 `Cmd + R` 运行。
4. （可选）按 `Cmd + I` 打开 **Xcode Instruments → Core ML** 模板，可查看精确到微秒的 `ANE Eval` / `GPU` / `CPU` 硬件时间轴。

---

## 配套文档与材料
* 测试原理与指标解读：[TESTING_GUIDE.md](TESTING_GUIDE.md)
* 端侧 AI（模型入端）系统学习手册：[docs/ON_DEVICE_AI_ROADMAP.md](docs/ON_DEVICE_AI_ROADMAP.md)
* 汇报演示文稿（9 页 16:9 可编辑 PPT）：[docs/CoreML_ANE_调度机制与实测验证.pptx](docs/CoreML_ANE_调度机制与实测验证.pptx)

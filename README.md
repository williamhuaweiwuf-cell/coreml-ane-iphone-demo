# coreml-ane-iphone-demo (`iPhoneComputeBench`)

面向 iPhone（含国行机型，100% 本地离线，不依赖 Apple Intelligence）的端侧 **Apple ANE (NPU) / GPU / CPU** 三端推理对比与硬件调度验证 Demo。

内置三大实测模块，覆盖 **Qwen3-0.6B 端侧大语言模型（满血 ANE 适配）**、**Core ML 残差卷积网络** 与 **Metal 底层 GPU 硬件时间戳实锤**。

---

## 核心特性

1. **Tab 1 · 端侧大模型双模对比（`面壁 MiniCPM4-0.5B` & `千问 Qwen3-0.6B` 满血 ANE）**
   - 内置双模型一键切换：支持 **OpenBMB/MiniCPM4-0.5B**（24 层、7.3 万词表、8:1 轻量 GQA）与 **Qwen/Qwen3-0.6B**（28 层、15 万词表）；
   - 原生 Core ML（iOS 18+ `MLState` Stateful KV-Cache），零第三方推理框架，纯 Swift 双格式 BPE 分词器（兼容 Byte-Level BPE 与 SentencePiece Metaspace BPE），选词采用 `Accelerate.vDSP_maxvi` 向量加速；
   - 5 项 ANE 专项改造（`1×1 Conv2d` 4D NCHW、`INT8 per-channel`、`STEP=4` 批量步进、切块 `lm_head`、两段分片 + 残差流缩放防 FP16 `inf` 溢出），全部权重层 **100% 落入 ANE**；
   - 支持切换 **CPU / GPU / NPU (ANE) / Auto**，秒级自动预览 **`MLComputePlan` 三色硬件比例条 + 算子明细**、分阶段加载/编译进度条、TTFT 首字延迟、Decode `tok/s` 与进程 CPU 占用率。
2. **Tab 2 · Core ML 卷积三端验证（`BenchConvNet`）**
   - 预置 100% ANE 友好的 FP16 残差卷积模型（输入 `[1, 3, 224, 224]`），支持一键 CPU / GPU / NPU 三端测速对比、加速比与输出一致性误差校验。
3. **Tab 3 · Metal GPU 实锤（`MPSMatrixMultiplication` vs `Accelerate`）**
   - 绕过 Core ML 调度黑盒，直接对比 Metal GPU 与 CPU BLAS (`cblas_sgemm`) 的 FP32 矩阵乘法（512–2048 规模），直读 `MTLCommandBuffer.gpuStartTime` / `gpuEndTime` 芯片级真实 GPU 耗时。

---

## 快速上手（iPhone 真机）

> **说明**：因 GitHub 单文件 100 MB 限制，仓库未提交 `Qwen3_Part1.mlpackage` / `Qwen3_Part2.mlpackage`（合计 ~860 MB），运行下方命令即可一键自动下载并导出（国内 ModelScope CDN，约 1–2 分钟）。

### 1. 生成满血 ANE 模型分片（MiniCPM4-0.5B & Qwen3-0.6B）
```bash
# 创建 Python 环境并安装依赖
uv venv --python 3.12 .venv-export
uv pip install --python .venv-export/bin/python torch transformers coremltools safetensors

# (A) 下载并导出面壁 MiniCPM4-0.5B (12+12 两段 INT8 满血 ANE)
mkdir -p models/MiniCPM4-0.5B
BASE="https://modelscope.cn/models/OpenBMB/MiniCPM4-0.5B/resolve/master"
for f in config.json tokenizer_config.json tokenizer.json configuration_minicpm.py modeling_minicpm.py model.safetensors; do
  curl -fL "$BASE/$f" -o "models/MiniCPM4-0.5B/$f"
done
.venv-export/bin/python scripts/export_minicpm4_ane.py

# (B) 下载并导出千问 Qwen3-0.6B (14+14 两段 INT8 满血 ANE)
mkdir -p models/Qwen3-0.6B
BASE="https://modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master"
for f in config.json tokenizer_config.json tokenizer.json model.safetensors; do
  curl -fL "$BASE/$f" -o "models/Qwen3-0.6B/$f"
done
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

# 模型入端（On-Device AI）系统学习手册与知识图谱

> 面向已经动手跑通 Android / iPhone 端侧 Demo、希望把零散经验升级为**系统化端侧 AI 工程知识体系**的完整学习指南。

---

## 全景图：一个模型从云端训练到装进手机，经历哪 5 关？

```text
[1. 模型与算法]  ──▶  [2. 压缩与量化]  ──▶  [3. 图导出与编译]  ──▶  [4. 推理引擎调度]  ──▶  [5. 硬件执行与调优]
PyTorch 权重         FP16/INT8/INT4        torch.export / ONNX     Core ML / QNN / MLX     CPU / GPU / NPU
KV-Cache / RoPE      LUT / W4A16 / W8A8    算子融合 / 内存规划       子图切分 / Fallback      带宽 / 算力 / 功耗
```

下面按 **6 大核心模块** 逐一补齐所有必备基础知识。

---

## 模块一：端侧硬件底座（先搞懂算力长在哪、瓶颈卡在哪）

### 1. 手机 SoC 里的三大计算单元
| 单元 | 擅长什么 | 短板是什么 | 典型代表 |
| :--- | :--- | :--- | :--- |
| **CPU** | 逻辑控制、分支判断、随机查表（Embedding）、小规模计算；现代移动 CPU 带 **NEON SIMD** 和矩阵协处理器（苹果 **AMX** / ARM **SME**） | 并行度低，大矩阵/大卷积功耗高、吞吐低 | Apple A18 Pro CPU、骁龙 Oryon |
| **GPU** | 大规模并行浮点计算、**高显存带宽**、可编程性强（Metal / Vulkan Shader） | 持续满载功耗高、易发热降频 | Apple GPU (Metal)、高通 Adreno |
| **NPU** | 极致能效比（省电、低发热）的规则张量/矩阵计算 | 算子支持有限、形状限制多、部分平台高度封闭 | Apple ANE、高通 Hexagon (HTP)、联发科 APU |

### 2. 端侧的三大物理天花板
1. **统一内存容量（Unified Memory / RAM）**：手机没有独立显存，CPU/GPU/NPU 共用 6–16 GB 内存。iOS 单个 App 通常只能安全用到物理内存的 ~40%–55%（超出触发 **Jetsam OOM 闪退**）。
2. **内存带宽（Memory Bandwidth）**：决定每秒能从内存搬多少 GB 权重进芯片（如 iPhone 16 Pro 约 ~60 GB/s，旗舰安卓 LPDDR5X 约 ~70–85 GB/s）。
3. **功耗与热降频（Thermal Throttling）**：手机无主动风扇，持续功耗超过 4–6W 几分钟就会触发热降频，性能腰斩。

### 3. 最核心的直觉：算力受限 vs 带宽受限（Roofline 模型）
* **算力受限（Compute-Bound）**：一次搬进来的权重被复用很多次（如 **图像卷积 CNN**、**大模型 Prefill 一次性读 64/128 个词**）。此时芯片的 **TOPS / TFLOPS** 决定速度 → **最适合跑 NPU (ANE)**。
* **带宽受限（Memory-Bound）**：搬进来 600 MB 权重只为了算 1 个词（如 **大模型 Decode 逐字生成 `seq=1`**）。此时**内存带宽**决定理论速度上限：
  $$\text{理论最高速度 (tok/s)} \approx \frac{\text{可用内存带宽 (GB/s)}}{\text{模型权重体积 (GB)}}$$
  *举例*：60 GB/s 带宽跑 0.6 GB 的模型，理论极限约 100 tok/s；跑 3 GB 的模型，极限就掉到 20 tok/s。**这就是为什么端侧大模型必须量化压体积！**

---

## 模块二：端侧模型推理原理（搞懂算的到底是什么）

### 1. 张量与内存布局
* **NCHW vs NHWC**：图像/卷积常用的 4D 布局（Batch, Channel, Height, Width）。Apple ANE 底层极度偏爱 **4D NCHW** 且对通道对齐有要求；高通 HTP / TFLite 偏爱 **NHWC**。
* **静态 Shape vs 动态 Shape**：端侧 NPU 编译器需要提前规划片上 SRAM 内存，因此绝大多数 NPU 都要求**固定静态 Shape**（动态长度往往会导致编译失败或回退 CPU）。

### 2. 大语言模型（LLM）推理全链路（必背）
1. **Tokenizer（分词器）**：把文本切为整数 ID（常见 **BPE** 如 Qwen/GPT，**SentencePiece** 如 Llama/Gemma）。永远在 **CPU** 跑。
2. **Embedding（词嵌入）**：用整数 ID 去大表里查出向量（`gather` 随机寻址），几乎都在 **CPU** 跑。
3. **Transformer Block × N 层**：
   * `RMSNorm` / `LayerNorm`（归一化）
   * `Q/K/V 投影` + `RoPE`（旋转位置编码，让模型知道词的先后顺序）
   * **KV-Cache（核心！）**：把历史词算过的 Key 和 Value 存起来，生成下一个词时不用重算历史词，复杂度从 $O(N^2)$ 降到 $O(N)$。
   * **GQA（Grouped-Query Attention）**：多个 Query 头共享 1 组 KV 头（如 Qwen3-0.6B 是 16 Q 头共享 8 KV 头），大幅减少 KV-Cache 内存。
   * `SwiGLU MLP`（`gate_proj`、`up_proj`、`down_proj`，占模型 ~2/3 参数量）。
4. **LM Head + 采样（Sampling）**：把最后向量映射回词表打分（logits），再通过 **Greedy（取最大）** 或 **Temperature / Top-K / Top-P / Repetition Penalty** 选出下一个词。

### 3. 端侧核心性能指标
* **TTFT（Time To First Token）**：首字延迟（ms），由 **Prefill** 阶段决定。
* **TPOT / ITL**：每生成一个字的平均间隔（ms）；倒数即 **Decode 速度（tokens/s）**。
* **冷启动加载耗时**：首次编译芯片缓存时间 vs 二次命中缓存加载时间。

---

## 模块三：模型压缩与量化（能塞进手机的核心技术）

### 1. 常见数值精度与坑
| 精度 | 单参数字节 | 数值范围 | 端侧特点 |
| :--- | :---: | :---: | :--- |
| **FP32** | 4 B | $\pm 3.4\times 10^{38}$ | 精度基准，端侧太大太慢 |
| **FP16** | 2 B | **$\pm 65,504$** | Apple ANE / GPU 原生主力；**注意极易溢出 `inf`**（如 Qwen3 激活值 8000 平方直接爆表！） |
| **BF16** | 2 B | $\pm 3.4\times 10^{38}$ | 不易溢出，但部分老移动 GPU/NPU 支持不如 FP16 |
| **INT8** | 1 B | -128 ~ 127 | 几乎无损，NPU 普遍原生支持 |
| **INT4 / 4-bit LUT** | 0.5 B | 16 档 | 端侧 LLM 体积杀手；**不同芯片认的格式不同**（如 Apple ANE 认 LUT 查表，高通认 W4A16/W4A8） |

### 2. 量化的 3 个核心维度
* **量化对象**：
  * **Weight-Only（仅量化权重，如 W4A16 / W8A16）**：权重存 4/8 bit 省内存带宽，算的时候反量化回 FP16；实现简单、不需要校准集（Core ML / llama.cpp 常用）。
  * **Weight + Activation（权重和激活全量化，如 W8A8 / W4A8）**：连激活值也变整型，彻底发挥高通 HTP 等整型 NPU 算力，但**需要校准数据集（Calibration）**，容易掉点。
* **量化粒度（Granularity）**：
  * `Per-Tensor`（整张表共用 1 个缩放系数，精度最差）
  * `Per-Channel`（每个输出通道 1 个缩放系数，INT8 黄金标准）
  * `Per-Block / Group-wise`（每 32/64/128 个数 1 个缩放系数，INT4 常用）
* **进阶保真算法**：
  * **离群值（Outliers）问题**：大模型个别通道数值比正常值大几百倍，直接量化会压扁其余 99% 权重。
  * 经典解法：**SmoothQuant**（把激活离群值平滑转移到权重）、**AWQ**（保护 1% 关键显著权重通道）、**GPTQ**（基于二阶海森矩阵逐列补偿误差）、**QAT**（量化感知训练，效果最好但需重训）。

---

## 模块四：编译、图优化与推理引擎地图

### 1. 模型转端侧的标准链路
`PyTorch / HuggingFace` → `图追踪/导出 (torch.export / ONNX)` → `图优化 (常量折叠 / 算子融合 / 内存复用)` → `目标格式 (.mlpackage / .gguf / .qnn / .tflite / .mnn)` → `芯片编译 (端侧 JIT 编译 vs 离线预编译)`

### 2. 必须知道的 4 个编译核心概念
* **算子融合（Kernel Fusion）**：把 `Conv + BN + ReLU` 或 `反量化 + MatMul` 合成 1 个算子，减少读写内存次数。
* **图切分与回退（Graph Partitioning & Fallback）**：推理框架会把计算图切成多段子图，NPU 不支持或不划算（Cost Model 判定）的算子会回退到 GPU/CPU。
* **离线预编译 vs 端侧现场编译**：
  * Apple Core ML：打包通用中间码，**首次在手机上现场编译并缓存**（通吃所有机型，首启慢、二次快）。
  * 高通 QNN：通常在电脑上针对具体骁龙芯片**离线编成 Context Binary**（首启快，但不同骁龙代际不通用）。
* **算子开放度**：开放底层 SDK（高通 Hexagon HVX、Metal Shader）允许手写自定义算子跟上新架构；封闭黑盒（Apple ANE）只能用官方预制算子。

### 3. 主流端侧框架选型速查
* **iOS / Apple 生态**：
  * **Core ML**：唯一官方稳定调 ANE，适合视觉/语音/ANE 适配后的大模型。
  * **MLX Swift / Metal**：苹果 GPU 跑端侧 LLM 的王者，开放可编程、Decode 极快（不走 ANE）。
* **Android 生态**：
  * **高通 QNN / Genie**：高通旗舰跑 NPU (HTP) 的天花板。
  * **LiteRT (原 TFLite)**：Google 官方轻量框架，视觉模型最省心。
* **跨平台统一生态**：
  * **llama.cpp (GGUF)**：端侧 LLM 事实标准，CPU + Metal/Vulkan GPU 极成熟（不走 NPU）。
  * **ExecuTorch / ONNX Runtime / MNN / ncnn**：一套代码跨 Android + iOS，底层按需桥接 Core ML / QNN / Metal / Vulkan。

---

## 模块五：真机验证与性能 Profiling（工程闭环）

不要“凭感觉”判断模型跑得对不对、跑在哪个芯片上，建立 **3 步标准验收习惯**：

1. **数值与质量验收（先对再快）**：
   * 在电脑端拿导出后的模型和原版 PyTorch 逐层对比 **Max Abs Diff / 余弦相似度**；
   * LLM 必须做**端到端真话生成验收**（检查有无 FP16 溢出、乱码、复读）。
2. **硬件归属验证（确认没静默回退）**：
   * **iOS**：App 内 `MLComputePlan` 查逐算子归属 + 进程 CPU 占用率 + 连 Mac 用 **Xcode Instruments（Core ML / Metal System Trace）** 看真实硬件时间轴。
   * **Android**：框架分区日志 + **Snapdragon Profiler / Perfetto** 看 HTP / Adreno 负载。
3. **真实场景压测**：
   * 区分 **冷启动（首次编译）** 与 **热启动（二次缓存）**；
   * 连续压测 5–10 分钟观察 **热降频（Thermal State）** 与 **峰值内存（防 Jetsam / LMK 杀后台）**。

---

## 模块六：推荐的 4 周系统学习与实战路线

| 周期 | 学习重点 | 动手目标（做完就彻底吃透） |
| :--- | :--- | :--- |
| **第 1 周** | **硬件底座 + Roofline 瓶颈** | 理解 CPU / GPU / NPU 差异；用你已有的 `ComputeBench` 跑完卷积、GEMM 和千问，亲手算一遍 `带宽 / 模型大小 ≈ 理论 tok/s`。 |
| **第 2 周** | **LLM 推理 + 量化原理** | 精读一份精简版 Transformer 推理代码（就像你项目里的 `export_qwen3_stateful.py`），吃透 RoPE、GQA、KV-Cache；亲手对比 FP16 / INT8 / INT4 / LUT 的体积、速度和精度差异。 |
| **第 3 周** | **双端工具链深潜** | **iOS 侧**：对比同一个 Qwen3-0.6B 在 Core ML (ANE) vs MLX Swift (Metal GPU) 的速度与功耗；<br>**Android 侧**：跑通高通 QNN / Genie 或 llama.cpp (Vulkan/CPU)，对比和 iPhone 的差异。 |
| **第 4 周** | **Profiling 与工程化落地** | 连真机用 **Xcode Instruments**（iOS）和 **Perfetto / Snapdragon Profiler**（Android）抓一次完整 Trace，学会定位“断链算子”、“拷贝热点”和“内存峰值”。 |

### 推荐精读的免费高质量资料（少而精）
1. **Apple 官方**：
   * WWDC 2024《Deploy machine learning and AI models on-device with Core ML》（讲透 `MLState`、量化与 `MLComputePlan`）
   * Apple 开源论文与代码 `ml-ane-transformers`（ANE 4D `1×1 Conv2d` 圣经）
2. **端侧 LLM 开源标杆**：
   * `llama.cpp`（学习 GGUF、CPU SIMD 与 Metal/Vulkan 量化微内核）
   * `mlx-swift-examples`（学习 Apple 统一内存 GPU 极速 LLM 推理）
   * `ANEMLL`（学习开源社区如何把现代 LLM 拆片推上 Apple ANE）
3. **高通 / Android 端侧**：
   * Qualcomm AI Hub 文档与开源模型库（看工业界如何给骁龙 NPU 做 W4A16/W8A8 校准与部署）

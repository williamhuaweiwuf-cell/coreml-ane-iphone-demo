# iPhoneComputeBench 测试原理与使用说明

这份文档说明 **ComputeBench** 在 iPhone 上是如何分别测试 **CPU / GPU / NPU (Apple Neural Engine, ANE)**，以及如何通过多项指标**验证模型/计算确实跑在目标硬件上**。

---

## 一、两套测试方案的定位

App 内包含两个页面，分别对应两套互补的验证思路：

| 页面 | 底层框架 | 覆盖硬件 | 核心作用 |
| :--- | :--- | :--- | :--- |
| **Tab 1：Core ML 三端** | Apple Core ML | CPU / GPU / NPU (ANE) | 同一份神经网络模型切换三端，结合 **`MLComputePlan` + CPU 占用 + 耗时** 验证三端调度 |
| **Tab 2：Metal 实锤** | Metal (MPS) + Accelerate | CPU / GPU | 绕过 Core ML 黑盒调度，直接读 **GPU 芯片硬件时间戳**，100% 实锤跑在 GPU 上 |

---

## 二、Tab 1：Core ML 三端验证是怎么测的？

### 1. 测试用的模型是什么？
* 模型文件：`BenchConvNet.mlpackage`（打包编译为 `BenchConvNet.mlmodelc`）
* 网络结构：类似轻量 ResNet 的 **FP16 残差卷积网络**（Stem 3×3 Conv + 3 个 Stage 共 8 个残差块 + Global AvgPool + 1×1 分类头）
* 输入/输出：固定输入张量 `[1, 3, 224, 224]`（确定性输入数据，保证每次测速和三端结果可比），输出 `[1, 1000]`
* **为什么专门构造这个模型？**
  它全部由 ANE 原生支持的 FP16 标准算子（`conv` / `relu` / `add` / `reduce_mean`）构成，静态 Shape，**不会因为冷门算子悄悄回退到 CPU**，非常适合用来验证三端切换效果。

### 2. 每次测试的执行流程
点击 **「测试当前模式」** 或 **「一键三端对比」** 后，引擎会按以下流程执行：
1. **读取官方调度计划（`MLComputePlan`）**：在加载模型前，使用 iOS 17.4+ 官方 API `MLComputePlan.load` 针对所选 `computeUnits` 查询模型内每个计算算子将被分配到哪个硬件。
2. **加载模型并计时**：使用指定 `MLComputeUnits`（`.cpuOnly` / `.cpuAndGPU` / `.cpuAndNeuralEngine` / `.all`）加载模型，记录「加载耗时」。
3. **预热（Warmup × 3 次）**：先空跑 3 次推理，完成首次硬件编译、权重搬运与缓存预热，避免冷启动干扰测速。
4. **正式压测（N 次）+ 同步采样 CPU**：连续运行 N 次（默认 20 次），记录每一次推理延迟，同时后台每 **15 ms** 通过系统 Mach `thread_info` 采集一次当前 App 进程的 CPU 占用率。
5. **统计与校验**：汇总平均耗时（Avg）、中位数（P50）、95 分位（P95）、吞吐（IPS = 1000 / Avg）、CPU 均/峰占用率，并记录输出 Top-1 索引、Checksum 及输出向量快照。

### 3. 如何看懂界面指标、验证“真的跑在对应硬件上”？

重点看 **3 组交叉证据**：

1. **证据一：`MLComputePlan` 三色算子占比条 + 「算子明细」**
   * 绿色 = **NPU (ANE)**，蓝色 = **GPU**，橙色 = **CPU**。
   * 正常预期：
     * 选 **CPU** 时：橙色 100%（全部算子在 CPU）。
     * 选 **GPU** 时：蓝色占绝大部分（仅首尾类型转换等极少数算子可能在 CPU）。
     * 选 **NPU (ANE)** 时：绿色占绝大部分（核心卷积/残差块全部落在 ANE）。
   * 点开右侧 **「算子明细」**，可以看到每一层算子（如 `conv`、`relu`、`add`）的 `preferredDevice`（实际首选硬件）和 `supportedDevices`（支持硬件列表）。

2. **证据二：推理期间的进程「CPU 占用（均/峰）」**
   * **CPU 模式**：多核 CPU 满载计算，进程 CPU 占用率会显著飙升（多核下可超过 **100% ~ 500%**）。
   * **GPU / NPU 模式**：核心计算已卸载（offload）给 GPU 或 ANE，CPU 仅负责调度与少量数据拷贝，因此进程 CPU 占用率会**明显下降**。

3. **证据三：延迟梯度 + 三端「误差（Max Abs Diff）」**
   * 在 iPhone 16 Pro（A18 Pro）上，同一模型的耗时通常呈现明显梯度：**NPU (ANE) 最快 ≪ GPU ≪ CPU**（具体倍速视热状态略有浮动）。
   * 顶部「三端对比汇总」会计算 GPU / NPU 相对 CPU 的加速比以及输出最大绝对误差 `Max Abs Diff`。由于三端都在 FP16 精度下计算同一输入，误差会非常小（通常在 `0.00x ~ 0.05` 量级，且 `Top-1` 索引一致），证明三端算的是同一个模型。

---

## 三、Tab 2：Metal GPU 实锤是怎么测的？

Core ML 本质上是苹果的调度黑盒，这一页通过**完全手写底层后端**做零回退的硬核对比。

### 1. 测试任务是什么？
* 计算两个 $N \times N$ 单精度浮点（FP32）矩阵的乘法：$C = A \times B$（GEMM）。
* 单次运算量为 $2N^3$ 次浮点运算（例如 `1024 × 1024` 约为 2.15 GFLOPs，`2048 × 2048` 约为 17.18 GFLOPs）。

### 2. 两边分别跑在什么硬件上？
* **CPU 侧**：调用 Apple `Accelerate` 框架的 `cblas_sgemm`（底层利用 CPU 多核与 Apple Silicon 的 AMX 矩阵协处理器），100% 确定跑在 CPU 侧。
* **GPU 侧**：调用 Apple `MetalPerformanceShaders` 的 `MPSMatrixMultiplication`，通过 `MTLCommandBuffer` 直接提交给 Metal GPU 队列，100% 确定跑在 GPU 芯片上，不存在回退。

### 3. 如何看懂界面指标？
* **GPU 硬件耗时 (`gpuEnd - gpuStart`)**：直接从 `MTLCommandBuffer.gpuStartTime` 和 `gpuEndTime` 读取，是 **GPU 芯片内部真正执行这次矩阵乘的时间**（不含 CPU 编码提交与同步等待开销），这是 100% 跑在 GPU 上的硬核证据。
* **端到端 Wall 耗时**：CPU 提交命令到 `waitUntilCompleted()` 返回的总墙钟时间，通常略大于 GPU 硬件耗时。
* **实测算力 (GFLOPS)**：按 $\text{GFLOPS} = \frac{2N^3}{\text{耗时(秒)} \times 10^9}$ 计算，矩阵越大（如 `1536` / `2048`），GPU 并行度越饱满，算力越高。
* **数值最大绝对误差**：随机抽样比对 CPU 与 Metal GPU 算出的结果矩阵元素差值（正常应在 `1e-4` ~ `1e-3` 级别），验证两边计算结果一致。

---

## 四、推荐实测步骤与注意事项

1. **测试前准备**：
   * 关闭手机的「低电量模式」（低电量模式会限制 CPU/GPU/ANE 频率）。
   * 尽量在手机未明显发烫（顶部显示热状态 `正常 (Nominal)`）时测试，避免热降频影响对比。
2. **Core ML 三端测速**：
   * 打开 **Core ML 三端**页，迭代次数保持 `20 次`，直接点 **「一键三端对比」**。
   * 观察顶部汇总加速比、三张卡片的耗时/CPU 占用对比，以及三色 `MLComputePlan` 占比条。
   * 点开 NPU 卡片的 **「算子明细」**，确认所有 `conv`、`relu`、`add` 都标为绿色 `NPU (ANE)`。
3. **Metal GPU 实锤测速**：
   * 切到 **Metal 实锤**页，先用 `1024 × 1024` 跑一次，再切到 `2048 × 2048` 跑一次，观察大矩阵下 GPU 算力和加速比的飙升。

---

## 五、进阶：用 Xcode Instruments 看 100% 硬件级时间轴

如果你需要将硬件运行证据截图/录屏给团队看，可以用 Apple 官方 Instruments 做最终实锤：

1. iPhone 保持连接 Mac，在 Xcode 中打开 `iPhoneComputeBench.xcodeproj`。
2. 顶部菜单点击 **Product → Profile**（快捷键 `Cmd + I`），自动编译并弹出 Instruments 窗口。
3. 选择 **Core ML** 模板（或 **Metal System Trace** 模板），点击左上角红色录制按钮启动 App。
4. 在手机上点一次 **「一键三端对比」**，结束后停止录制。
5. 在 Instruments 时间轴中展开 **Core ML** 轨道，即可清楚看到：
   * 第一段只在 **CPU** 轨道执行；
   * 第二段只在 **GPU** 轨道执行；
   * 第三段在 **ANE (Neural Engine)** 轨道出现密集的 `ANE Eval` 执行块。

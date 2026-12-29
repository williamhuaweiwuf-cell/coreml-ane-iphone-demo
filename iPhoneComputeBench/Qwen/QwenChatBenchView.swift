import SwiftUI

@MainActor
final class QwenChatBenchViewModel: ObservableObject {
    @Published var selectedModel: LocalLLMModel = .minicpm4
    @Published var selectedTarget: CoreMLTarget = .cpuAndNeuralEngine
    @Published var promptText: String = "一句话介绍苹果神经网络引擎。"
    @Published var maxNewTokens: Int = 36
    @Published var isRunning = false
    @Published var statusText = "选择 CPU / GPU / NPU 后点击生成，实时查看推理运行在哪个硬件上"
    @Published var progressValue: Double = 0
    @Published var phaseTitle: String = ""
    @Published var phaseDetail: String = ""
    @Published var isCachedHit: Bool = false
    @Published var elapsedSeconds: Double = 0
    @Published var errorMessage: String?

    @Published var currentStats: QwenGenerationStats?
    @Published var currentPlan: ComputePlanSummary?
    @Published var historyByTarget: [CoreMLTarget: QwenGenerationStats] = [:]

    private let engine = QwenCoreMLEngine()
    private var runningTask: Task<Void, Never>?
    private var timerTask: Task<Void, Never>?

    let presetPrompts = [
        "一句话介绍苹果神经网络引擎。",
        "写一首春天的五言绝句。",
        "1+1为什么等于2？"
    ]

    func refreshComputePlanPreview() {
        let model = selectedModel
        let target = selectedTarget
        Task {
            let plan = await engine.previewComputePlan(model: model, target: target)
            if self.selectedModel == model && self.selectedTarget == target {
                self.currentPlan = plan
            }
        }
    }

    func startGeneration() {
        guard !isRunning else { return }
        let prompt = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }

        let model = selectedModel
        let target = selectedTarget
        let maxTokens = maxNewTokens
        isRunning = true
        errorMessage = nil
        progressValue = 0.05
        phaseTitle = "准备中..."
        phaseDetail = "正在初始化 \(model.shortName) (\(target.rawValue)) 推理环境"
        isCachedHit = false
        elapsedSeconds = 0
        let startTime = CFAbsoluteTimeGetCurrent()
        statusText = "正在加载 \(model.shortName)（\(target.rawValue)）..."

        timerTask?.cancel()
        timerTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 100_000_000)
                self.elapsedSeconds = CFAbsoluteTimeGetCurrent() - startTime
            }
        }

        runningTask = Task {
            do {
                let progressHandler: @Sendable (QwenProgressEvent) -> Void = { [weak self] evt in
                    Task { @MainActor in
                        self?.progressValue = evt.progress
                        self?.phaseTitle = evt.title
                        self?.phaseDetail = evt.detail
                        self?.isCachedHit = evt.isCachedHit
                        self?.statusText = evt.title
                    }
                }

                let (_, plan) = try await engine.prepare(model: model, target: target, onProgress: progressHandler)
                self.currentPlan = plan

                let finalStats = try await engine.generate(
                    model: model,
                    target: target,
                    userPrompt: prompt,
                    maxNewTokens: maxTokens,
                    onProgress: progressHandler
                ) { [weak self] partial in
                    Task { @MainActor in
                        self?.currentStats = partial
                        if let p = partial.planSummary {
                            self?.currentPlan = p
                        }
                        self?.progressValue = 1.0
                        self?.phaseTitle = "正在 \(target.rawValue) 上流式生成（已吐 \(partial.generatedTokens) tokens）"
                        self?.phaseDetail = String(format: "实时速度 %.1f tok/s | TTFT %.0f ms", partial.decodeTokPerSec, partial.ttftMs)
                    }
                }

                self.currentStats = finalStats
                self.historyByTarget[target] = finalStats
                self.progressValue = 1.0
                self.phaseTitle = "生成完成"
                self.phaseDetail = String(format: "%@ · %.1f tok/s · 加载 %.0f ms", target.rawValue, finalStats.decodeTokPerSec, finalStats.loadTimeMs)
                self.statusText = "生成完成（\(target.rawValue)：\(String(format: "%.1f", finalStats.decodeTokPerSec)) tok/s）"
            } catch is CancellationError {
                self.statusText = "已停止生成"
                self.phaseTitle = "已手动停止"
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusText = "运行失败"
                self.phaseTitle = "运行出错"
            }
            self.timerTask?.cancel()
            self.timerTask = nil
            self.isRunning = false
        }
    }

    func stopGeneration() {
        runningTask?.cancel()
        runningTask = nil
        timerTask?.cancel()
        timerTask = nil
    }

    var orderedHistory: [QwenGenerationStats] {
        CoreMLTarget.allCases.compactMap { historyByTarget[$0] }
    }
}

struct QwenChatBenchView: View {
    @StateObject private var vm = QwenChatBenchViewModel()
    @State private var showPlanSheet = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    targetSelectorCard
                    if let plan = vm.currentPlan {
                        if plan.totalOps > 0 {
                            hardwareVerificationCard(plan: plan)
                        } else if !plan.note.isEmpty {
                            Text(plan.note)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(10)
                                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
                        }
                    } else {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            Text("正在解析 \(vm.selectedTarget.rawValue) 的 CPU / GPU / ANE 分配比例...")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                    }
                    promptInputCard

                    if let err = vm.errorMessage {
                        Text(err)
                            .font(.footnote)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(12)
                            .background(Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
                    }

                    if let stats = vm.currentStats {
                        liveMetricsCard(stats)
                        responseCard(stats)
                    }

                    if !vm.orderedHistory.isEmpty {
                        comparisonTableCard
                    }
                }
                .padding()
            }
            .navigationTitle("端侧大模型三端实测")
            .task(id: "\(vm.selectedModel.rawValue)-\(vm.selectedTarget.rawValue)") {
                vm.refreshComputePlanPreview()
            }
            .sheet(isPresented: $showPlanSheet) {
                if let plan = vm.currentPlan {
                    QwenOpScheduleSheet(targetName: "\(vm.selectedModel.shortName) \(vm.selectedTarget.rawValue)", summary: plan)
                }
            }
        }
    }

    private var targetSelectorCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("选择端侧模型")
                    .font(.headline)
                Spacer()
                Text(vm.selectedModel.badgeText)
                    .font(.caption2.bold())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.green.opacity(0.15), in: Capsule())
                    .foregroundStyle(.green)
            }

            Picker("端侧模型", selection: $vm.selectedModel) {
                ForEach(LocalLLMModel.allCases) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .disabled(vm.isRunning)

            Picker("推理硬件", selection: $vm.selectedTarget) {
                ForEach(CoreMLTarget.allCases) { target in
                    Text(target.rawValue).tag(target)
                }
            }
            .pickerStyle(.segmented)
            .disabled(vm.isRunning)

            Text("配置：\(vm.selectedModel.shortName) · \(vm.selectedTarget.subtitle)")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    /// 最直观的“推理到底跑在 ANE / GPU / CPU 哪个上面”卡片
    private func hardwareVerificationCard(plan: ComputePlanSummary) -> some View {
        let dominant = dominantHardware(plan)
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("主力计算硬件：\(dominant.name)", systemImage: dominant.icon)
                    .font(.subheadline.bold())
                    .foregroundStyle(dominant.color)
                Spacer()
                Button("算子明细") {
                    showPlanSheet = true
                }
                .font(.caption)
            }

            Text("MLComputePlan 算子硬件分配（共 \(plan.totalOps) 算子，全部权重层已走 1×1 Conv）")
                .font(.caption)
                .foregroundStyle(.secondary)

            // 按算子占比绘制三色条（避免单个 Embedding gather 的静态权重遮盖 90% 的 ANE 算子）
            GeometryReader { geo in
                HStack(spacing: 1) {
                    if plan.aneOpRatio > 0 {
                        Rectangle().fill(.green)
                            .frame(width: geo.size.width * plan.aneOpRatio)
                    }
                    if plan.gpuOpRatio > 0 {
                        Rectangle().fill(.blue)
                            .frame(width: geo.size.width * plan.gpuOpRatio)
                    }
                    if plan.cpuOpRatio > 0 {
                        Rectangle().fill(.orange)
                            .frame(width: geo.size.width * plan.cpuOpRatio)
                    }
                }
                .clipShape(Capsule())
            }
            .frame(height: 12)

            HStack(spacing: 10) {
                costTag(color: .green, title: "ANE", ratio: plan.aneOpRatio, ops: plan.aneOps)
                costTag(color: .blue, title: "GPU", ratio: plan.gpuOpRatio, ops: plan.gpuOps)
                costTag(color: .orange, title: "CPU", ratio: plan.cpuOpRatio, ops: plan.cpuOps)
            }
            .font(.caption2.monospacedDigit())
        }
        .padding(12)
        .background(dominant.color.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
    }

    private func dominantHardware(_ plan: ComputePlanSummary) -> (name: String, icon: String, color: Color) {
        if plan.aneOpRatio >= plan.gpuOpRatio && plan.aneOpRatio >= plan.cpuOpRatio {
            return ("NPU (ANE) \(Int(round(plan.aneOpRatio * 100)))% 算子", "brain.head.profile", .green)
        } else if plan.gpuOpRatio >= plan.cpuOpRatio {
            return ("GPU (Metal) \(Int(round(plan.gpuOpRatio * 100)))% 算子", "flame.fill", .blue)
        } else {
            return ("CPU \(Int(round(plan.cpuOpRatio * 100)))% 算子", "cpu", .orange)
        }
    }

    private func costTag(color: Color, title: String, ratio: Double, ops: Int) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text("\(title) \(Int(round(ratio * 100)))% (\(ops))")
        }
    }

    private var promptInputCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(vm.presetPrompts, id: \.self) { p in
                        Button(p) {
                            vm.promptText = p
                        }
                        .font(.caption)
                        .buttonStyle(.bordered)
                        .disabled(vm.isRunning)
                    }
                }
            }

            TextField("输入中文提示词...", text: $vm.promptText, axis: .vertical)
                .lineLimit(2...4)
                .textFieldStyle(.roundedBorder)
                .disabled(vm.isRunning)

            HStack {
                Text("最大生成")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("最大生成", selection: $vm.maxNewTokens) {
                    Text("36 tok").tag(36)
                    Text("64 tok").tag(64)
                    Text("96 tok").tag(96)
                }
                .pickerStyle(.segmented)
                .frame(width: 210)
                .disabled(vm.isRunning)

                Spacer()

                if vm.isRunning {
                    Button("停止", role: .destructive) {
                        vm.stopGeneration()
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button("开始生成") {
                        vm.startGeneration()
                    }
                    .buttonStyle(.borderedProminent)
                }
            }

            if vm.isRunning {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(vm.phaseTitle)
                            .font(.caption.bold())
                            .foregroundStyle(vm.isCachedHit ? .green : .primary)
                        Spacer()
                        Text(String(format: "%d%% · %.1fs", Int(round(vm.progressValue * 100)), vm.elapsedSeconds))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }

                    ProgressView(value: vm.progressValue, total: 1.0)
                        .tint(vm.isCachedHit ? .green : .accentColor)

                    if !vm.phaseDetail.isEmpty {
                        Text(vm.phaseDetail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(10)
                .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
            } else {
                Text(vm.statusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private func liveMetricsCard(_ stats: QwenGenerationStats) -> some View {
        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
            statBox(title: "Decode 速度", value: String(format: "%.1f tok/s", stats.decodeTokPerSec), accent: .green)
            statBox(title: "TTFT 首字延迟", value: String(format: "%.0f ms", stats.ttftMs), accent: .blue)
            statBox(title: "CPU 占用 (实时/峰)", value: String(format: "%.0f%% / %.0f%%", stats.currentCPUUsage, stats.peakCPUUsage), accent: .orange)
            statBox(title: "生成 / 提示 Tokens", value: "\(stats.generatedTokens) / \(stats.promptTokens)", accent: .primary)
        }
    }

    private func statBox(title: String, value: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.bold().monospacedDigit())
                .foregroundStyle(accent)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
    }

    private func responseCard(_ stats: QwenGenerationStats) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("\(stats.model.shortName) 回复（\(stats.target.rawValue)）")
                    .font(.subheadline.bold())
                Spacer()
                Text("加载 \(String(format: "%.0f", stats.loadTimeMs)) ms")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            Text(stats.responseText.isEmpty ? "思考生成中..." : stats.responseText)
                .font(.body)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private var comparisonTableCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("三端实测对比记录（切换硬件各跑一次即可横向对比）")
                .font(.subheadline.bold())

            ForEach(vm.orderedHistory) { item in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(item.model.shortName) · \(item.target.rawValue)")
                            .font(.caption.bold())
                        if let p = item.planSummary, p.totalOps > 0 {
                            Text("ANE \(Int(round(p.aneOpRatio * 100)))% · GPU \(Int(round(p.gpuOpRatio * 100)))% · CPU \(Int(round(p.cpuOpRatio * 100)))%")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    VStack(alignment: .trailing, spacing: 2) {
                        Text(String(format: "%.1f tok/s", item.decodeTokPerSec))
                            .font(.caption.bold().monospacedDigit())
                            .foregroundStyle(.green)
                        Text(String(format: "TTFT %.0fms | CPU峰 %.0f%%", item.ttftMs, item.peakCPUUsage))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
                Divider()
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }
}

private struct QwenOpScheduleSheet: View {
    let targetName: String
    let summary: ComputePlanSummary
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(summary.details) { item in
                HStack {
                    Text("#\(item.index)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 36, alignment: .leading)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.opName)
                            .font(.subheadline.monospaced())
                        Text(String(format: "开销权重: %.4f | 支持: %@", item.costWeight, item.supportedDevices.joined(separator: ", ")))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text(item.preferredDevice)
                        .font(.caption.bold())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(badgeColor(item.preferredDevice).opacity(0.16), in: Capsule())
                        .foregroundStyle(badgeColor(item.preferredDevice))
                }
            }
            .navigationTitle("Qwen3 \(targetName) 算子明细")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("关闭") { dismiss() }
                }
            }
        }
    }

    private func badgeColor(_ device: String) -> Color {
        if device.contains("NPU") { return .green }
        if device.contains("GPU") { return .blue }
        return .orange
    }
}

import SwiftUI

@MainActor
final class CoreMLBenchViewModel: ObservableObject {
    @Published var selectedTarget: CoreMLTarget = .cpuAndNeuralEngine
    @Published var iterations: Int = 20
    @Published var isRunning = false
    @Published var statusText = "就绪（模型: BenchConvNet.mlpackage, FP16）"
    @Published var errorMessage: String?
    @Published var results: [CoreMLTarget: CoreMLBenchmarkResult] = [:]

    private let engine = CoreMLBenchmarkEngine()

    func runSingle() {
        guard !isRunning else { return }
        isRunning = true
        errorMessage = nil
        let target = selectedTarget
        let iters = iterations
        statusText = "正在测试 \(target.rawValue)..."

        Task {
            do {
                let res = try await engine.runBenchmark(target: target, warmupIterations: 3, iterations: iters)
                self.results[target] = res
                self.statusText = "完成 \(target.rawValue) 测试（平均 \(String(format: "%.2f", res.avgMs)) ms）"
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusText = "测试失败"
            }
            self.isRunning = false
        }
    }

    func runAllThree() {
        guard !isRunning else { return }
        isRunning = true
        errorMessage = nil
        let iters = iterations
        let order: [CoreMLTarget] = [.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine]

        Task {
            do {
                for target in order {
                    self.statusText = "三端对比中：正在测试 \(target.rawValue)..."
                    let res = try await engine.runBenchmark(target: target, warmupIterations: 3, iterations: iters)
                    self.results[target] = res
                }
                self.statusText = "三端对比完成（CPU / GPU / NPU）"
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusText = "对比中断"
            }
            self.isRunning = false
        }
    }

    var orderedResults: [CoreMLBenchmarkResult] {
        CoreMLTarget.allCases.compactMap { results[$0] }
    }
}

struct CoreMLBenchView: View {
    @StateObject private var vm = CoreMLBenchViewModel()
    @State private var inspectedResult: CoreMLBenchmarkResult?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    deviceInfoCard
                    controlCard

                    if let err = vm.errorMessage {
                        Text(err)
                            .font(.footnote)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(12)
                            .background(Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
                    }

                    if let cpuRes = vm.results[.cpuOnly],
                       vm.results[.cpuAndGPU] != nil || vm.results[.cpuAndNeuralEngine] != nil {
                        comparisonSummaryCard(cpuRes: cpuRes)
                    }

                    ForEach(vm.orderedResults) { res in
                        resultCard(res)
                    }
                }
                .padding()
            }
            .navigationTitle("Core ML 三端验证")
            .sheet(item: $inspectedResult) { res in
                if let plan = res.planSummary {
                    OpScheduleSheet(targetName: res.target.rawValue, summary: plan)
                }
            }
        }
    }

    private var deviceInfoCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("当前设备信息")
                .font(.headline)
            HStack {
                Label(SystemMetrics.deviceIdentifier, systemImage: "iphone")
                Spacer()
                Text("\(SystemMetrics.cpuCoreCount) 核 / \(String(format: "%.1f", SystemMetrics.physicalMemoryGB)) GB")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            HStack {
                Label(SystemMetrics.gpuName, systemImage: "cube")
                Spacer()
                Text("热状态: \(SystemMetrics.thermalStateDescription)")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private var controlCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Picker("计算单元", selection: $vm.selectedTarget) {
                ForEach(CoreMLTarget.allCases) { target in
                    Text(target.rawValue).tag(target)
                }
            }
            .pickerStyle(.segmented)

            Text("配置：\(vm.selectedTarget.subtitle)")
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack {
                Text("迭代次数")
                    .font(.subheadline)
                Spacer()
                Picker("迭代次数", selection: $vm.iterations) {
                    Text("10 次").tag(10)
                    Text("20 次").tag(20)
                    Text("50 次").tag(50)
                }
                .pickerStyle(.segmented)
                .frame(width: 200)
            }

            HStack(spacing: 10) {
                Button {
                    vm.runSingle()
                } label: {
                    Text("测试当前模式")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(vm.isRunning)

                Button {
                    vm.runAllThree()
                } label: {
                    Text("一键三端对比")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(vm.isRunning)
            }

            HStack(spacing: 8) {
                if vm.isRunning {
                    ProgressView()
                        .controlSize(.small)
                }
                Text(vm.statusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private func comparisonSummaryCard(cpuRes: CoreMLBenchmarkResult) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("三端对比汇总（以 CPU 为基准）")
                .font(.headline)

            if let gpuRes = vm.results[.cpuAndGPU] {
                let speedup = cpuRes.avgMs / max(gpuRes.avgMs, 1e-6)
                let diff = CoreMLBenchmarkEngine.maxAbsDiff(cpuRes.outputSnapshot, gpuRes.outputSnapshot)
                HStack {
                    Text("GPU vs CPU")
                        .font(.subheadline.bold())
                    Spacer()
                    Text(String(format: "%.2fx 加速 | 误差 %.4f", speedup, diff))
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(.blue)
                }
            }

            if let aneRes = vm.results[.cpuAndNeuralEngine] {
                let speedup = cpuRes.avgMs / max(aneRes.avgMs, 1e-6)
                let diff = CoreMLBenchmarkEngine.maxAbsDiff(cpuRes.outputSnapshot, aneRes.outputSnapshot)
                HStack {
                    Text("NPU (ANE) vs CPU")
                        .font(.subheadline.bold())
                    Spacer()
                    Text(String(format: "%.2fx 加速 | 误差 %.4f", speedup, diff))
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(.green)
                }
            }
        }
        .padding(12)
        .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
    }

    private func resultCard(_ res: CoreMLBenchmarkResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(res.target.rawValue)
                    .font(.headline)
                Spacer()
                Text(String(format: "%.2f ms  (%.1f IPS)", res.avgMs, res.ips))
                    .font(.headline.monospacedDigit())
                    .foregroundStyle(.primary)
            }

            // 耗时与进程 CPU 占用（交叉验证是否真正卸载到 GPU/NPU）
            HStack {
                metricPill(title: "P50", value: String(format: "%.2f ms", res.p50Ms))
                metricPill(title: "P95", value: String(format: "%.2f ms", res.p95Ms))
                metricPill(title: "CPU占用(均/峰)", value: String(format: "%.0f%% / %.0f%%", res.avgCPUUsage, res.peakCPUUsage))
            }

            // 官方 MLComputePlan 硬件验证条
            if let plan = res.planSummary, plan.totalOps > 0 {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("MLComputePlan 算子硬件分配（共 \(plan.totalOps) 算子）")
                            .font(.caption.bold())
                        Spacer()
                        Button("算子明细") {
                            inspectedResult = res
                        }
                        .font(.caption)
                    }

                    // 三色占比条：绿=NPU, 蓝=GPU, 橙=CPU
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
                    .frame(height: 10)

                    HStack(spacing: 12) {
                        legendItem(color: .green, text: "NPU \(plan.aneOps) (\(Int(round(plan.aneOpRatio * 100)))%)")
                        legendItem(color: .blue, text: "GPU \(plan.gpuOps) (\(Int(round(plan.gpuOpRatio * 100)))%)")
                        legendItem(color: .orange, text: "CPU \(plan.cpuOps) (\(Int(round(plan.cpuOpRatio * 100)))%)")
                    }
                    .font(.caption2.monospacedDigit())
                }
            } else if let note = res.planSummary?.note {
                Text(note)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            HStack {
                Text("加载: \(String(format: "%.1f", res.loadTimeMs)) ms")
                Spacer()
                Text("Top-1: #\(res.topIndex) | Sum: \(String(format: "%.2f", res.outputChecksum))")
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private func metricPill(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.bold().monospacedDigit())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
    }

    private func legendItem(color: Color, text: String) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text)
        }
    }
}

/// 逐算子硬件调度明细弹窗
private struct OpScheduleSheet: View {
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
                        .frame(width: 34, alignment: .leading)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.opName)
                            .font(.subheadline.monospaced())
                        Text("支持: \(item.supportedDevices.joined(separator: ", "))")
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
            .navigationTitle("\(targetName) 算子明细")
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

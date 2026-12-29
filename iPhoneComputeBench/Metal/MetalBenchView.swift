import SwiftUI

@MainActor
final class MetalBenchViewModel: ObservableObject {
    @Published var matrixSize: MatrixSizeOption = .medium
    @Published var iterations: Int = 10
    @Published var isRunning = false
    @Published var statusText = "就绪（FP32 矩阵乘 GEMM：Metal MPS vs Accelerate CPU）"
    @Published var errorMessage: String?
    @Published var result: MetalVsCPUResult?

    private let engine = MetalCPUBenchmarkEngine()

    func runComparison() {
        guard !isRunning else { return }
        isRunning = true
        errorMessage = nil
        let size = matrixSize
        let iters = iterations
        statusText = "正在运行 \(size.label) GEMM 对比..."

        Task.detached(priority: .userInitiated) { [engine] in
            do {
                let res = try await engine.runComparison(sizeOption: size, iterations: iters)
                await MainActor.run {
                    self.result = res
                    self.statusText = "对比完成（GPU 硬件耗时 \(String(format: "%.2f", res.gpuHardwareAvgMs)) ms）"
                    self.isRunning = false
                }
            } catch {
                await MainActor.run {
                    self.errorMessage = error.localizedDescription
                    self.statusText = "运行失败"
                    self.isRunning = false
                }
            }
        }
    }
}

struct MetalBenchView: View {
    @StateObject private var vm = MetalBenchViewModel()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    introCard
                    controlCard

                    if let err = vm.errorMessage {
                        Text(err)
                            .font(.footnote)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(12)
                            .background(Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
                    }

                    if let res = vm.result {
                        resultSection(res)
                    }
                }
                .padding()
            }
            .navigationTitle("Metal GPU 实锤")
        }
    }

    private var introCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("为什么需要这一页？")
                .font(.headline)
            Text("绕过 Core ML 黑盒调度，直接用 Metal (MPSMatrixMultiplication) 与 CPU (Accelerate BLAS) 计算同一个 FP32 矩阵乘法，并读取 MTLCommandBuffer.gpuStartTime / gpuEndTime 硬件时间戳，100% 实锤跑在 GPU 上。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private var controlCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("矩阵尺寸 (N × N)")
                .font(.subheadline.bold())

            Picker("矩阵尺寸", selection: $vm.matrixSize) {
                ForEach(MatrixSizeOption.allCases) { opt in
                    Text(opt.label).tag(opt)
                }
            }
            .pickerStyle(.segmented)

            HStack {
                Text("迭代次数")
                    .font(.subheadline)
                Spacer()
                Picker("迭代次数", selection: $vm.iterations) {
                    Text("5 次").tag(5)
                    Text("10 次").tag(10)
                    Text("20 次").tag(20)
                }
                .pickerStyle(.segmented)
                .frame(width: 200)
            }

            Button {
                vm.runComparison()
            } label: {
                Text("开始 Metal GPU vs CPU 对比")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(vm.isRunning)

            HStack(spacing: 8) {
                if vm.isRunning {
                    ProgressView().controlSize(.small)
                }
                Text(vm.statusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private func resultSection(_ res: MetalVsCPUResult) -> some View {
        VStack(spacing: 12) {
            // GPU 卡片
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("Metal GPU (MPS)", systemImage: "flame.fill")
                        .font(.headline)
                        .foregroundStyle(.blue)
                    Spacer()
                    Text(res.gpuDeviceName)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                row("GPU 硬件耗时 (gpuEnd - gpuStart)", String(format: "%.3f ms", res.gpuHardwareAvgMs), highlight: .blue)
                row("端到端 Wall 耗时", String(format: "%.3f ms", res.gpuWallAvgMs))
                row("GPU 实测算力", String(format: "%.1f GFLOPS", res.gpuHardwareGflops))
                row("推理期间 CPU 占用 (均/峰)", String(format: "%.0f%% / %.0f%%", res.gpuRunCPUAvgUsage, res.gpuRunCPUPeakUsage))
            }
            .padding(12)
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))

            // CPU 卡片
            VStack(alignment: .leading, spacing: 8) {
                Label("CPU (Accelerate cblas_sgemm)", systemImage: "cpu")
                    .font(.headline)
                    .foregroundStyle(.orange)

                row("CPU 平均耗时", String(format: "%.3f ms", res.cpuAvgMs), highlight: .orange)
                row("CPU 实测算力", String(format: "%.1f GFLOPS", res.cpuGflops))
                row("推理期间 CPU 占用 (均/峰)", String(format: "%.0f%% / %.0f%%", res.cpuAvgUsage, res.cpuPeakUsage))
            }
            .padding(12)
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))

            // 校验汇总卡片
            VStack(alignment: .leading, spacing: 8) {
                Text("硬件实锤与一致性校验")
                    .font(.headline)
                row("GPU 硬件相对 CPU 加速比", String(format: "%.2fx", res.speedupHardware), highlight: .green)
                row("端到端相对 CPU 加速比", String(format: "%.2fx", res.speedupWall))
                row("数值最大绝对误差 (抽样 \(res.sampleCheckedCount) 点)", String(format: "%.6f", res.maxAbsDiff))
                row("当前设备热状态", res.thermalState)
            }
            .padding(12)
            .background(Color.green.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
        }
    }

    private func row(_ title: String, _ value: String, highlight: Color? = nil) -> some View {
        HStack {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.subheadline.bold().monospacedDigit())
                .foregroundStyle(highlight ?? .primary)
        }
    }
}

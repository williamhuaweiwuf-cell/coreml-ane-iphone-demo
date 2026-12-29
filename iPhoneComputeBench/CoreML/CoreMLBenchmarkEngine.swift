import CoreML
import Foundation

/// Core ML 支持的计算单元模式
enum CoreMLTarget: String, CaseIterable, Identifiable, Sendable {
    case cpuOnly = "CPU"
    case cpuAndGPU = "GPU"
    case cpuAndNeuralEngine = "NPU (ANE)"
    case all = "Auto (All)"

    var id: String { rawValue }

    var computeUnits: MLComputeUnits {
        switch self {
        case .cpuOnly: return .cpuOnly
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .all: return .all
        }
    }

    var subtitle: String {
        switch self {
        case .cpuOnly: return ".cpuOnly（纯 CPU）"
        case .cpuAndGPU: return ".cpuAndGPU（禁用 ANE）"
        case .cpuAndNeuralEngine: return ".cpuAndNeuralEngine（禁用 GPU）"
        case .all: return ".all（系统自动调度）"
        }
    }
}

/// 单个算子的调度计划详情（来自 MLComputePlan）
struct OpScheduleDetail: Identifiable, Sendable {
    let id = UUID()
    let index: Int
    let opName: String
    let preferredDevice: String
    let supportedDevices: [String]
    let costWeight: Double
}

/// MLComputePlan 汇总结果（iOS 17.4+ 官方算子级硬件验证）
struct ComputePlanSummary: Sendable {
    let totalOps: Int
    let cpuOps: Int
    let gpuOps: Int
    let aneOps: Int
    let cpuCostRatio: Double
    let gpuCostRatio: Double
    let aneCostRatio: Double
    let details: [OpScheduleDetail]
    let note: String

    var cpuOpRatio: Double { totalOps > 0 ? Double(cpuOps) / Double(totalOps) : 0 }
    var gpuOpRatio: Double { totalOps > 0 ? Double(gpuOps) / Double(totalOps) : 0 }
    var aneOpRatio: Double { totalOps > 0 ? Double(aneOps) / Double(totalOps) : 0 }
}

/// 单次 Core ML 基准测试结果
struct CoreMLBenchmarkResult: Identifiable, Sendable {
    let id = UUID()
    let target: CoreMLTarget
    let loadTimeMs: Double
    let avgMs: Double
    let minMs: Double
    let p50Ms: Double
    let p95Ms: Double
    let ips: Double
    let avgCPUUsage: Double
    let peakCPUUsage: Double
    let thermalState: String
    let topIndex: Int
    let outputChecksum: Float
    let outputSnapshot: [Float]
    let planSummary: ComputePlanSummary?
}

/// Core ML 三端推理与硬件调度验证引擎
final class CoreMLBenchmarkEngine: @unchecked Sendable {
    enum EngineError: LocalizedError {
        case modelNotFound
        case invalidOutput

        var errorDescription: String? {
            switch self {
            case .modelNotFound:
                return "未在 App Bundle 中找到 BenchConvNet.mlmodelc，请确认模型已加入 Target Resources。"
            case .invalidOutput:
                return "模型输出格式异常。"
            }
        }
    }

    private let modelName = "BenchConvNet"

    /// 定位 Bundle 中已由 Xcode 编译好的 .mlmodelc 目录
    private func locateCompiledModelURL() throws -> URL {
        if let compiled = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") {
            return compiled
        }
        if let pkg = Bundle.main.url(forResource: modelName, withExtension: "mlpackage") {
            return try MLModel.compileModel(at: pkg)
        }
        throw EngineError.modelNotFound
    }

    /// 生成固定种子的确定性输入张量 [1, 3, 224, 224]
    private func makeDeterministicInput() throws -> MLDictionaryFeatureProvider {
        let shape: [NSNumber] = [1, 3, 224, 224]
        let array = try MLMultiArray(shape: shape, dataType: .float32)
        let count = array.count
        let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            // 确定性周期分布 [-1, 1]
            ptr[i] = Float((i % 251) - 125) / 125.0
        }
        return try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: array)])
    }

    /// 使用 iOS 17.4+ MLComputePlan 提取算子级硬件分配计划
    private func inspectComputePlan(
        compiledURL: URL,
        configuration: MLModelConfiguration
    ) async -> ComputePlanSummary? {
        guard #available(iOS 17.4, *) else {
            return ComputePlanSummary(
                totalOps: 0, cpuOps: 0, gpuOps: 0, aneOps: 0,
                cpuCostRatio: 0, gpuCostRatio: 0, aneCostRatio: 0,
                details: [],
                note: "需要 iOS 17.4+ 才能读取 MLComputePlan 算子级调度计划"
            )
        }

        do {
            let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: configuration)
            guard case let .program(program) = plan.modelStructure else {
                return ComputePlanSummary(
                    totalOps: 0, cpuOps: 0, gpuOps: 0, aneOps: 0,
                    cpuCostRatio: 0, gpuCostRatio: 0, aneCostRatio: 0,
                    details: [],
                    note: "当前模型非 MLProgram 结构，无法解析逐算子计划"
                )
            }

            guard let mainFunc = program.functions["main"] else { return nil }

            var cpuOps = 0
            var gpuOps = 0
            var aneOps = 0
            var cpuCost = 0.0
            var gpuCost = 0.0
            var aneCost = 0.0
            var details: [OpScheduleDetail] = []
            var opIndex = 0

            for op in mainFunc.block.operations {
                // 跳过纯常量定义节点，只统计实际计算算子
                if op.operatorName == "const" { continue }
                opIndex += 1

                let usage = plan.deviceUsage(for: op)
                let cost = plan.estimatedCost(of: op)?.weight ?? 0.0
                let preferredLabel = Self.deviceLabel(usage?.preferred)
                let supportedLabels = (usage?.supported ?? []).map { Self.deviceLabel($0) }

                if let preferred = usage?.preferred {
                    switch preferred {
                    case .cpu:
                        cpuOps += 1
                        cpuCost += cost
                    case .gpu:
                        gpuOps += 1
                        gpuCost += cost
                    case .neuralEngine:
                        aneOps += 1
                        aneCost += cost
                    @unknown default:
                        cpuOps += 1
                        cpuCost += cost
                    }
                } else {
                    cpuOps += 1
                    cpuCost += cost
                }

                details.append(OpScheduleDetail(
                    index: opIndex,
                    opName: op.operatorName,
                    preferredDevice: preferredLabel,
                    supportedDevices: supportedLabels,
                    costWeight: cost
                ))
            }

            let totalOps = cpuOps + gpuOps + aneOps
            let totalCost = max(cpuCost + gpuCost + aneCost, 1e-9)

            return ComputePlanSummary(
                totalOps: totalOps,
                cpuOps: cpuOps,
                gpuOps: gpuOps,
                aneOps: aneOps,
                cpuCostRatio: cpuCost / totalCost,
                gpuCostRatio: gpuCost / totalCost,
                aneCostRatio: aneCost / totalCost,
                details: details,
                note: "已通过 iOS MLComputePlan 解析 \(totalOps) 个计算算子"
            )
        } catch {
            return ComputePlanSummary(
                totalOps: 0, cpuOps: 0, gpuOps: 0, aneOps: 0,
                cpuCostRatio: 0, gpuCostRatio: 0, aneCostRatio: 0,
                details: [],
                note: "MLComputePlan 读取失败: \(error.localizedDescription)"
            )
        }
    }

    @available(iOS 17.4, *)
    private static func deviceLabel(_ device: MLComputeDevice?) -> String {
        guard let device else { return "Unknown" }
        switch device {
        case .cpu: return "CPU"
        case .gpu: return "GPU"
        case .neuralEngine: return "NPU (ANE)"
        @unknown default: return "Other"
        }
    }

    /// 执行指定计算单元的基准测试
    func runBenchmark(
        target: CoreMLTarget,
        warmupIterations: Int = 3,
        iterations: Int = 20
    ) async throws -> CoreMLBenchmarkResult {
        let compiledURL = try locateCompiledModelURL()
        let config = MLModelConfiguration()
        config.computeUnits = target.computeUnits

        // 1. 获取官方 MLComputePlan 调度验证
        let planSummary = await inspectComputePlan(compiledURL: compiledURL, configuration: config)

        // 2. 加载模型并计时
        let loadStart = CFAbsoluteTimeGetCurrent()
        let model = try await MLModel.load(contentsOf: compiledURL, configuration: config)
        let loadTimeMs = (CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0

        // 3. 准备固定输入
        let input = try makeDeterministicInput()

        // 4. Warmup（触发首次硬件编译与内存预热）
        for _ in 0..<max(warmupIterations, 1) {
            _ = try await model.prediction(from: input)
        }

        // 5. 正式压测 + 同步采集进程 CPU 占用
        let sampler = CPUSampler()
        sampler.start(intervalMs: 15)

        var latenciesMs: [Double] = []
        latenciesMs.reserveCapacity(iterations)
        var lastOutput: MLFeatureProvider?

        for _ in 0..<max(iterations, 1) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try await model.prediction(from: input)
            let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            latenciesMs.append(dt)
            lastOutput = out
        }

        let cpuStats = sampler.stop()

        // 6. 解析输出校验信息
        guard let outArray = lastOutput?.featureValue(for: "logits")?.multiArrayValue else {
            throw EngineError.invalidOutput
        }

        let count = outArray.count
        var snapshot: [Float] = []
        snapshot.reserveCapacity(min(count, 64))
        var maxVal: Float = -.greatestFiniteMagnitude
        var maxIdx = 0
        var checksum: Float = 0

        if outArray.dataType == .float32 {
            let ptr = outArray.dataPointer.bindMemory(to: Float.self, capacity: count)
            for i in 0..<count {
                let v = ptr[i]
                if v > maxVal {
                    maxVal = v
                    maxIdx = i
                }
                if i < 64 {
                    snapshot.append(v)
                    checksum += v
                }
            }
        } else {
            for i in 0..<count {
                let v = outArray[i].floatValue
                if v > maxVal {
                    maxVal = v
                    maxIdx = i
                }
                if i < 64 {
                    snapshot.append(v)
                    checksum += v
                }
            }
        }

        let sorted = latenciesMs.sorted()
        let avgMs = latenciesMs.reduce(0, +) / Double(latenciesMs.count)
        let minMs = sorted.first ?? 0
        let p50Ms = sorted[sorted.count / 2]
        let p95Idx = min(Int(Double(sorted.count) * 0.95), sorted.count - 1)
        let p95Ms = sorted[p95Idx]

        return CoreMLBenchmarkResult(
            target: target,
            loadTimeMs: loadTimeMs,
            avgMs: avgMs,
            minMs: minMs,
            p50Ms: p50Ms,
            p95Ms: p95Ms,
            ips: avgMs > 0 ? 1000.0 / avgMs : 0,
            avgCPUUsage: cpuStats.avg,
            peakCPUUsage: cpuStats.peak,
            thermalState: SystemMetrics.thermalStateDescription,
            topIndex: maxIdx,
            outputChecksum: checksum,
            outputSnapshot: snapshot,
            planSummary: planSummary
        )
    }

    /// 计算两个输出快照之间的最大绝对误差（验证三端数值一致性）
    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        let n = min(lhs.count, rhs.count)
        guard n > 0 else { return 0 }
        var diff: Float = 0
        for i in 0..<n {
            diff = max(diff, abs(lhs[i] - rhs[i]))
        }
        return diff
    }
}

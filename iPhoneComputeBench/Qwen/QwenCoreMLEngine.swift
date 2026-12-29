import Accelerate
import CoreML
import Foundation

/// 端侧大模型单次生成的实时进度与最终汇总
struct QwenGenerationStats: Identifiable, Sendable {
    let id = UUID()
    let model: LocalLLMModel
    let target: CoreMLTarget
    let prompt: String
    let responseText: String
    let promptTokens: Int
    let generatedTokens: Int
    let loadTimeMs: Double
    let ttftMs: Double
    let decodeTokPerSec: Double
    let avgStepMs: Double
    let currentCPUUsage: Double
    let avgCPUUsage: Double
    let peakCPUUsage: Double
    let thermalState: String
    let planSummary: ComputePlanSummary?
}

/// 预加载/推理阶段进度回调
struct QwenProgressEvent: Sendable {
    let progress: Double       // 0.0 ... 1.0
    let title: String          // 当前阶段短标题
    let detail: String         // 详细提示（如首次编译缓存说明）
    let isCachedHit: Bool      // 是否命中内存常驻缓存
}

/// Qwen3-0.6B INT8 满血 ANE Stateful 推理引擎 (1x1 Conv2d + STEP=4 + MAX_SEQ=128)
final class QwenCoreMLEngine: @unchecked Sendable {
    enum QwenError: LocalizedError {
        case ios18Required
        case modelNotFound(String)
        case invalidOutput
        case promptTooLong(Int, Int)

        var errorDescription: String? {
            switch self {
            case .ios18Required:
                return "Stateful KV-Cache (MLState) 需要 iOS 18.0 或更高版本。"
            case .modelNotFound(let name):
                return "未在 App Bundle 中找到 \(name).mlmodelc。"
            case .invalidOutput:
                return "模型未返回有效的输出张量。"
            case .promptTooLong(let got, let maxLen):
                return "输入 Prompt 过长（\(got) tokens），当前上下文上限为 \(maxLen) tokens。"
            }
        }
    }

    static let stepLen = 4
    static let maxSeqLen = 128

    private var cachedModelSpec: LocalLLMModel?
    private var cachedTarget: CoreMLTarget?
    private var cachedPart1: MLModel?
    private var cachedPart2: MLModel?
    private var cachedPlan: ComputePlanSummary?
    private var cachedLoadMs: Double = 0
    private var tokenizers: [LocalLLMModel: QwenTokenizer] = [:]

    private func locateCompiledModelURL(name: String) throws -> URL {
        if let compiled = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
            return compiled
        }
        if let pkg = Bundle.main.url(forResource: name, withExtension: "mlpackage") {
            return try MLModel.compileModel(at: pkg)
        }
        throw QwenError.modelNotFound(name)
    }

    private func getTokenizer(for spec: LocalLLMModel) throws -> QwenTokenizer {
        if let tok = tokenizers[spec] { return tok }
        let tok = try QwenTokenizer(resourceName: spec.tokenizerResource, isMetaspace: spec.isMetaspaceBPE)
        tokenizers[spec] = tok
        return tok
    }

    /// 仅快速读取 MLComputePlan（不加载权重，切换模型或硬件时 ~0.3s 即可刷新 CPU/GPU/ANE 比例）
    func previewComputePlan(model: LocalLLMModel, target: CoreMLTarget) async -> ComputePlanSummary? {
        guard let url1 = try? locateCompiledModelURL(name: model.part1Name),
              let url2 = try? locateCompiledModelURL(name: model.part2Name) else {
            return nil
        }
        let config = MLModelConfiguration()
        config.computeUnits = target.computeUnits
        return await inspectCombinedComputePlan(urls: [url1, url2], configuration: config, modelName: model.shortName)
    }

    /// 预加载 Part1 + Part2 并合并两段分片的 MLComputePlan，支持分阶段进度回调
    func prepare(
        model spec: LocalLLMModel,
        target: CoreMLTarget,
        onProgress: (@Sendable (QwenProgressEvent) -> Void)? = nil
    ) async throws -> (loadTimeMs: Double, plan: ComputePlanSummary?) {
        guard #available(iOS 18.0, *) else {
            throw QwenError.ios18Required
        }

        if cachedModelSpec == spec, cachedTarget == target, cachedPart1 != nil, cachedPart2 != nil {
            onProgress?(QwenProgressEvent(
                progress: 0.90,
                title: "⚡ 命中内存缓存（加载 0 ms）",
                detail: "\(spec.shortName) 已常驻内存，直接开始推理...",
                isCachedHit: true
            ))
            return (0, cachedPlan)
        }

        onProgress?(QwenProgressEvent(
            progress: 0.10,
            title: "1/4 初始化分词器与模型路径",
            detail: "正在加载 \(spec.shortName) BPE 分词词表...",
            isCachedHit: false
        ))
        _ = try getTokenizer(for: spec)

        cachedPart1 = nil
        cachedPart2 = nil
        cachedModelSpec = nil
        cachedTarget = nil
        cachedPlan = nil

        let url1 = try locateCompiledModelURL(name: spec.part1Name)
        let url2 = try locateCompiledModelURL(name: spec.part2Name)
        let config = MLModelConfiguration()
        config.computeUnits = target.computeUnits

        onProgress?(QwenProgressEvent(
            progress: 0.25,
            title: "2/4 解析 MLComputePlan 硬件调度",
            detail: "正在检查 \(spec.shortName) 算子在 \(target.rawValue) 上的分配比例...",
            isCachedHit: false
        ))
        let plan = await inspectCombinedComputePlan(urls: [url1, url2], configuration: config, modelName: spec.shortName)

        let compileHint = (target == .cpuOnly)
            ? "正在将权重载入内存..."
            : "首次切到 \(target.rawValue) 会现场编译芯片专属缓存（约 5–15 秒），之后再测将秒开"

        let t0 = CFAbsoluteTimeGetCurrent()
        onProgress?(QwenProgressEvent(
            progress: 0.45,
            title: "3/4 加载并编译 \(spec.part1Name)",
            detail: compileHint,
            isCachedHit: false
        ))
        let m1 = try await MLModel.load(contentsOf: url1, configuration: config)

        onProgress?(QwenProgressEvent(
            progress: 0.75,
            title: "4/4 加载并编译 \(spec.part2Name)",
            detail: compileHint,
            isCachedHit: false
        ))
        let m2 = try await MLModel.load(contentsOf: url2, configuration: config)
        let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        onProgress?(QwenProgressEvent(
            progress: 0.92,
            title: "模型就绪（耗时 \(String(format: "%.1f", loadMs / 1000.0)) s）",
            detail: "正在进入 Prefill 阶段理解你的提示词...",
            isCachedHit: false
        ))

        cachedModelSpec = spec
        cachedTarget = target
        cachedPart1 = m1
        cachedPart2 = m2
        cachedPlan = plan
        cachedLoadMs = loadMs
        return (loadMs, plan)
    }

    /// 流式生成文本（STEP=4 批量 Prefill + Stateful KV-Cache 高速 Decode，全权重层 100% ANE）
    func generate(
        model spec: LocalLLMModel,
        target: CoreMLTarget,
        userPrompt: String,
        maxNewTokens: Int = 64,
        onProgress: (@Sendable (QwenProgressEvent) -> Void)? = nil,
        onUpdate: @escaping @Sendable (QwenGenerationStats) -> Void
    ) async throws -> QwenGenerationStats {
        guard #available(iOS 18.0, *) else {
            throw QwenError.ios18Required
        }

        let (loadMs, plan) = try await prepare(model: spec, target: target, onProgress: onProgress)
        guard let part1 = cachedPart1, let part2 = cachedPart2 else {
            throw QwenError.modelNotFound(spec.part1Name)
        }
        let tok = try getTokenizer(for: spec)

        let formattedPrompt = spec.formatPrompt(userPrompt)
        let promptIds = tok.encode(formattedPrompt)
        guard promptIds.count < Self.maxSeqLen - 4 else {
            throw QwenError.promptTooLong(promptIds.count, Self.maxSeqLen)
        }

        let state1 = part1.makeState()
        let state2 = part2.makeState()

        // 预分配复用输入张量
        let S = Self.stepLen
        let M = Self.maxSeqLen
        let inputIdsArr = try MLMultiArray(shape: [1, NSNumber(value: S)], dataType: .int32)
        let posIdsArr = try MLMultiArray(shape: [NSNumber(value: S)], dataType: .int32)
        let writeMaskArr = try MLMultiArray(shape: [1, 1, NSNumber(value: M), NSNumber(value: S)], dataType: .float16)
        let keepMaskArr = try MLMultiArray(shape: [1, 1, NSNumber(value: M), 1], dataType: .float16)
        let causalMaskArr = try MLMultiArray(shape: [1, 1, NSNumber(value: S), NSNumber(value: M)], dataType: .float16)
        let outSlotArr = try MLMultiArray(shape: [1], dataType: .int32)

        let inputPtr = inputIdsArr.dataPointer.bindMemory(to: Int32.self, capacity: S)
        let posPtr = posIdsArr.dataPointer.bindMemory(to: Int32.self, capacity: S)
        let writePtr = writeMaskArr.dataPointer.bindMemory(to: Float16.self, capacity: M * S)
        let keepPtr = keepMaskArr.dataPointer.bindMemory(to: Float16.self, capacity: M)
        let causalPtr = causalMaskArr.dataPointer.bindMemory(to: Float16.self, capacity: S * M)
        let outSlotPtr = outSlotArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)

        let posFeature = MLFeatureValue(multiArray: posIdsArr)
        let writeFeature = MLFeatureValue(multiArray: writeMaskArr)
        let keepFeature = MLFeatureValue(multiArray: keepMaskArr)
        let causalFeature = MLFeatureValue(multiArray: causalMaskArr)
        let outSlotFeature = MLFeatureValue(multiArray: outSlotArr)

        let provider1 = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIdsArr),
            "position_ids": posFeature,
            "write_mask": writeFeature,
            "keep_mask": keepFeature,
            "causal_mask": causalFeature,
        ])

        let zeroF16 = Float16(0.0)
        let oneF16 = Float16(1.0)
        let negMaskF16 = Float16(-10000.0)

        func runStep(tokens: [Int32], startPos: Int) async throws -> MLMultiArray {
            let valid = tokens.count
            for i in 0..<S {
                inputPtr[i] = i < valid ? tokens[i] : 0
                posPtr[i] = Int32(min(startPos + i, M - 1))
            }
            // 清零 write_mask & 重置 keep_mask=1 & causal_mask=-1e4
            for i in 0..<(M * S) { writePtr[i] = zeroF16 }
            for i in 0..<M { keepPtr[i] = oneF16 }
            for i in 0..<(S * M) { causalPtr[i] = negMaskF16 }

            for i in 0..<valid {
                let p = startPos + i
                writePtr[p * S + i] = oneF16
                keepPtr[p] = zeroF16
                let rowBase = i * M
                for j in 0...p {
                    causalPtr[rowBase + j] = zeroF16
                }
            }
            for i in valid..<S {
                causalPtr[i * M] = zeroF16
            }
            outSlotPtr[0] = Int32(valid - 1)

            let out1 = try await part1.prediction(from: provider1, using: state1)
            guard let hiddenVal = out1.featureValue(for: "hidden_states") else {
                throw QwenError.invalidOutput
            }
            let provider2 = try MLDictionaryFeatureProvider(dictionary: [
                "hidden_states": hiddenVal,
                "position_ids": posFeature,
                "write_mask": writeFeature,
                "keep_mask": keepFeature,
                "causal_mask": causalFeature,
                "out_slot": outSlotFeature,
            ])
            let out2 = try await part2.prediction(from: provider2, using: state2)
            guard let logits = out2.featureValue(for: "logits")?.multiArrayValue else {
                throw QwenError.invalidOutput
            }
            return logits
        }

        let sampler = CPUSampler()
        sampler.start(intervalMs: 15)

        // 1. Prefill 阶段（每 STEP=4 个 token 为一块，速度快 4 倍）
        onProgress?(QwenProgressEvent(
            progress: 0.95,
            title: "Prefill 理解提示词（\(promptIds.count) tokens）",
            detail: "正在 \(target.rawValue) 上批量处理提示词...",
            isCachedHit: loadMs == 0
        ))
        let prefillStart = CFAbsoluteTimeGetCurrent()
        var pos = 0
        var lastLogits: MLMultiArray?
        while pos < promptIds.count {
            try Task.checkCancellation()
            let end = min(pos + S, promptIds.count)
            let chunk = Array(promptIds[pos..<end])
            lastLogits = try await runStep(tokens: chunk, startPos: pos)
            pos += chunk.count
        }
        let ttftMs = (CFAbsoluteTimeGetCurrent() - prefillStart) * 1000.0

        // 2. Decode 阶段（Stateful KV-Cache 逐字高速生成）
        var generatedIds: [Int32] = []
        var nextToken = argmaxWithRepetitionPenalty(logits: lastLogits!, recentIds: generatedIds)
        let allowedNew = min(maxNewTokens, M - pos - 1)

        let decodeStart = CFAbsoluteTimeGetCurrent()
        var peakCPU = SystemMetrics.currentProcessCPUUsage()

        for _ in 0..<max(allowedNew, 0) {
            try Task.checkCancellation()
            if tok.eosTokenIds.contains(nextToken) {
                break
            }

            generatedIds.append(nextToken)
            let nowCPU = SystemMetrics.currentProcessCPUUsage()
            if nowCPU > peakCPU { peakCPU = nowCPU }

            let decodeElapsedSec = max(CFAbsoluteTimeGetCurrent() - decodeStart, 1e-4)
            let tokPerSec = Double(generatedIds.count) / decodeElapsedSec
            let avgStepMs = (decodeElapsedSec * 1000.0) / Double(generatedIds.count)
            let textSoFar = tok.decode(generatedIds, skipSpecialTokens: true)

            onUpdate(QwenGenerationStats(
                model: spec,
                target: target,
                prompt: userPrompt,
                responseText: textSoFar,
                promptTokens: promptIds.count,
                generatedTokens: generatedIds.count,
                loadTimeMs: loadMs,
                ttftMs: ttftMs,
                decodeTokPerSec: tokPerSec,
                avgStepMs: avgStepMs,
                currentCPUUsage: nowCPU,
                avgCPUUsage: nowCPU,
                peakCPUUsage: peakCPU,
                thermalState: SystemMetrics.thermalStateDescription,
                planSummary: plan
            ))

            if pos >= M - 1 {
                break
            }

            let stepLogits = try await runStep(tokens: [nextToken], startPos: pos)
            pos += 1
            nextToken = argmaxWithRepetitionPenalty(logits: stepLogits, recentIds: generatedIds)
        }

        let cpuStats = sampler.stop()
        let finalDecodeSec = max(CFAbsoluteTimeGetCurrent() - decodeStart, 1e-4)
        let finalCount = max(generatedIds.count, 1)

        let finalStats = QwenGenerationStats(
            model: spec,
            target: target,
            prompt: userPrompt,
            responseText: tok.decode(generatedIds, skipSpecialTokens: true),
            promptTokens: promptIds.count,
            generatedTokens: generatedIds.count,
            loadTimeMs: loadMs,
            ttftMs: ttftMs,
            decodeTokPerSec: Double(generatedIds.count) / finalDecodeSec,
            avgStepMs: (finalDecodeSec * 1000.0) / Double(finalCount),
            currentCPUUsage: cpuStats.avg,
            avgCPUUsage: cpuStats.avg,
            peakCPUUsage: max(cpuStats.peak, peakCPU),
            thermalState: SystemMetrics.thermalStateDescription,
            planSummary: plan
        )
        onUpdate(finalStats)
        return finalStats
    }

    /// 使用 Accelerate vDSP_maxvi 硬件向量化找最大值（先仅对最近 32 词做重复惩罚，消除 CPU 热点）
    private func argmaxWithRepetitionPenalty(logits: MLMultiArray, recentIds: [Int32]) -> Int32 {
        let count = logits.count
        let penalty: Float = 1.15

        if logits.dataType == .float32 {
            let ptr = logits.dataPointer.bindMemory(to: Float.self, capacity: count)
            for rid in Set(recentIds.suffix(32)) {
                let idx = Int(rid)
                if idx >= 0, idx < count {
                    let v = ptr[idx]
                    ptr[idx] = v > 0 ? (v / penalty) : (v * penalty)
                }
            }
            var maxVal: Float = -.greatestFiniteMagnitude
            var maxIdx: vDSP_Length = 0
            vDSP_maxvi(ptr, 1, &maxVal, &maxIdx, vDSP_Length(count))
            return Int32(maxIdx)
        } else {
            let ptr = logits.dataPointer.bindMemory(to: Float16.self, capacity: count)
            let recentSet = Set(recentIds.suffix(32))
            var bestIdx = 0
            var bestVal: Float = -.greatestFiniteMagnitude
            for i in 0..<count {
                var v = Float(ptr[i])
                if recentSet.contains(Int32(i)) {
                    v = v > 0 ? (v / penalty) : (v * penalty)
                }
                if v > bestVal {
                    bestVal = v
                    bestIdx = i
                }
            }
            return Int32(bestIdx)
        }
    }

    private func inspectCombinedComputePlan(
        urls: [URL],
        configuration: MLModelConfiguration,
        modelName: String
    ) async -> ComputePlanSummary? {
        guard #available(iOS 17.4, *) else { return nil }
        var cpuOps = 0, gpuOps = 0, aneOps = 0
        var cpuCost = 0.0, gpuCost = 0.0, aneCost = 0.0
        var details: [OpScheduleDetail] = []
        var opIndex = 0

        for (partIdx, url) in urls.enumerated() {
            do {
                let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
                guard case let .program(program) = plan.modelStructure,
                      let mainFunc = program.functions["main"] else {
                    continue
                }
                for op in mainFunc.block.operations {
                    if op.operatorName == "const" { continue }
                    opIndex += 1
                    let usage = plan.deviceUsage(for: op)
                    let cost = plan.estimatedCost(of: op)?.weight ?? 0.0
                    let preferredLabel = Self.deviceLabel(usage?.preferred)
                    let supportedLabels = (usage?.supported ?? []).map { Self.deviceLabel($0) }

                    if let preferred = usage?.preferred {
                        switch preferred {
                        case .cpu: cpuOps += 1; cpuCost += cost
                        case .gpu: gpuOps += 1; gpuCost += cost
                        case .neuralEngine: aneOps += 1; aneCost += cost
                        @unknown default: cpuOps += 1; cpuCost += cost
                        }
                    } else {
                        cpuOps += 1; cpuCost += cost
                    }

                    if details.count < 160 {
                        details.append(OpScheduleDetail(
                            index: opIndex,
                            opName: "P\(partIdx + 1).\(op.operatorName)",
                            preferredDevice: preferredLabel,
                            supportedDevices: supportedLabels,
                            costWeight: cost
                        ))
                    }
                }
            } catch {
                return ComputePlanSummary(
                    totalOps: 0, cpuOps: 0, gpuOps: 0, aneOps: 0,
                    cpuCostRatio: 0, gpuCostRatio: 0, aneCostRatio: 0,
                    details: [],
                    note: "MLComputePlan 读取失败: \(error.localizedDescription)"
                )
            }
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
            note: "已合并分析 \(modelName)（Part1 + Part2）共 \(totalOps) 个计算算子"
        )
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
}

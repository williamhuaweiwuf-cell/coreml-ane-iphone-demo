import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders

/// 矩阵乘法规模选项（N × N × N 的 FP32 GEMM）
enum MatrixSizeOption: Int, CaseIterable, Identifiable, Sendable {
    case small = 512
    case medium = 1024
    case large = 1536
    case xlarge = 2048

    var id: Int { rawValue }
    var label: String { "\(rawValue) × \(rawValue)" }

    /// 单次 GEMM 的浮点运算量 (2 * N^3)
    var flops: Double {
        let n = Double(rawValue)
        return 2.0 * n * n * n
    }
}

/// Metal GPU vs Accelerate CPU 对比结果
struct MetalVsCPUResult: Sendable {
    let matrixSize: Int
    let iterations: Int
    let gpuDeviceName: String

    // CPU (Accelerate / BLAS) 指标
    let cpuAvgMs: Double
    let cpuGflops: Double
    let cpuAvgUsage: Double
    let cpuPeakUsage: Double

    // GPU (Metal / MPSMatrixMultiplication) 指标
    let gpuWallAvgMs: Double
    let gpuHardwareAvgMs: Double  // 来自 MTLCommandBuffer.gpuStartTime / gpuEndTime
    let gpuHardwareGflops: Double
    let gpuRunCPUAvgUsage: Double
    let gpuRunCPUPeakUsage: Double

    // 数值一致性校验（证明 CPU 和 GPU 算的是同一份矩阵乘）
    let maxAbsDiff: Float
    let sampleCheckedCount: Int
    let thermalState: String

    var speedupWall: Double {
        gpuWallAvgMs > 0 ? cpuAvgMs / gpuWallAvgMs : 0
    }

    var speedupHardware: Double {
        gpuHardwareAvgMs > 0 ? cpuAvgMs / gpuHardwareAvgMs : 0
    }
}

/// 方案二：Metal (MPS) vs CPU (Accelerate BLAS) 底层无黑盒基准与硬件实锤引擎
final class MetalCPUBenchmarkEngine: @unchecked Sendable {
    enum BenchError: LocalizedError {
        case metalUnavailable
        case commandQueueFailed
        case bufferAllocationFailed

        var errorDescription: String? {
            switch self {
            case .metalUnavailable: return "当前设备不支持 Metal GPU（模拟器部分环境可能受限，请用真机）。"
            case .commandQueueFailed: return "创建 MTLCommandQueue 失败。"
            case .bufferAllocationFailed: return "分配 Metal Buffer 失败。"
            }
        }
    }

    func runComparison(
        sizeOption: MatrixSizeOption,
        iterations: Int = 10
    ) async throws -> MetalVsCPUResult {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw BenchError.metalUnavailable
        }
        guard let commandQueue = device.makeCommandQueue() else {
            throw BenchError.commandQueueFailed
        }

        let n = sizeOption.rawValue
        let elementCount = n * n
        let byteLength = elementCount * MemoryLayout<Float>.stride

        // 生成确定性输入矩阵 A、B
        var matA = [Float](repeating: 0, count: elementCount)
        var matB = [Float](repeating: 0, count: elementCount)
        for i in 0..<elementCount {
            matA[i] = Float((i % 97) - 48) * 0.01
            matB[i] = Float(((i * 7) % 89) - 44) * 0.01
        }
        var matCCPU = [Float](repeating: 0, count: elementCount)

        // ============================================================
        // 1. CPU (Accelerate cblas_sgemm) 基准测试 — 100% 跑在 CPU/AMX
        // ============================================================
        // Warmup 1 次
        runCPUGemm(a: matA, b: matB, c: &matCCPU, n: n)

        let cpuSampler = CPUSampler()
        cpuSampler.start(intervalMs: 15)
        var cpuTimesMs: [Double] = []
        cpuTimesMs.reserveCapacity(iterations)

        for _ in 0..<iterations {
            let t0 = CFAbsoluteTimeGetCurrent()
            runCPUGemm(a: matA, b: matB, c: &matCCPU, n: n)
            cpuTimesMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }
        let cpuUsageStats = cpuSampler.stop()
        let cpuAvgMs = cpuTimesMs.reduce(0, +) / Double(cpuTimesMs.count)
        let cpuGflops = (sizeOption.flops / (cpuAvgMs / 1000.0)) / 1e9

        // ============================================================
        // 2. GPU (Metal MPSMatrixMultiplication) 基准测试 — 100% 跑在 GPU
        //    读取 MTLCommandBuffer.gpuStartTime / gpuEndTime 获取硬件耗时
        // ============================================================
        guard
            let bufA = device.makeBuffer(bytes: matA, length: byteLength, options: .storageModeShared),
            let bufB = device.makeBuffer(bytes: matB, length: byteLength, options: .storageModeShared),
            let bufC = device.makeBuffer(length: byteLength, options: .storageModeShared)
        else {
            throw BenchError.bufferAllocationFailed
        }

        let rowBytes = n * MemoryLayout<Float>.stride
        let desc = MPSMatrixDescriptor(
            rows: n,
            columns: n,
            rowBytes: rowBytes,
            dataType: .float32
        )
        let mpsA = MPSMatrix(buffer: bufA, descriptor: desc)
        let mpsB = MPSMatrix(buffer: bufB, descriptor: desc)
        let mpsC = MPSMatrix(buffer: bufC, descriptor: desc)

        let matMul = MPSMatrixMultiplication(
            device: device,
            transposeLeft: false,
            transposeRight: false,
            resultRows: n,
            resultColumns: n,
            interiorColumns: n,
            alpha: 1.0,
            beta: 0.0
        )

        // Warmup 2 次（触发 Metal Shader 编译）
        for _ in 0..<2 {
            guard let cmd = commandQueue.makeCommandBuffer() else { continue }
            matMul.encode(commandBuffer: cmd, leftMatrix: mpsA, rightMatrix: mpsB, resultMatrix: mpsC)
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        let gpuCpuSampler = CPUSampler()
        gpuCpuSampler.start(intervalMs: 15)
        var wallTimesMs: [Double] = []
        var gpuHwTimesMs: [Double] = []
        wallTimesMs.reserveCapacity(iterations)
        gpuHwTimesMs.reserveCapacity(iterations)

        for _ in 0..<iterations {
            guard let cmd = commandQueue.makeCommandBuffer() else { continue }
            let t0 = CFAbsoluteTimeGetCurrent()
            matMul.encode(commandBuffer: cmd, leftMatrix: mpsA, rightMatrix: mpsB, resultMatrix: mpsC)
            cmd.commit()
            cmd.waitUntilCompleted()
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            wallTimesMs.append(wallMs)

            // Metal 硬件级时间戳（秒 -> 毫秒）
            let hwSec = cmd.gpuEndTime - cmd.gpuStartTime
            if hwSec > 0 {
                gpuHwTimesMs.append(hwSec * 1000.0)
            } else {
                gpuHwTimesMs.append(wallMs)
            }
        }
        let gpuRunCPUStats = gpuCpuSampler.stop()

        let gpuWallAvgMs = wallTimesMs.reduce(0, +) / Double(max(wallTimesMs.count, 1))
        let gpuHwAvgMs = gpuHwTimesMs.reduce(0, +) / Double(max(gpuHwTimesMs.count, 1))
        let gpuHwGflops = (sizeOption.flops / (gpuHwAvgMs / 1000.0)) / 1e9

        // ============================================================
        // 3. 抽样校验 CPU 与 Metal GPU 结果的数值一致性
        // ============================================================
        let gpuPtr = bufC.contents().bindMemory(to: Float.self, capacity: elementCount)
        let checkCount = min(elementCount, 4096)
        let stride = max(elementCount / checkCount, 1)
        var maxDiff: Float = 0
        var checked = 0
        var idx = 0
        while idx < elementCount {
            let d = abs(matCCPU[idx] - gpuPtr[idx])
            if d > maxDiff { maxDiff = d }
            checked += 1
            idx += stride
        }

        return MetalVsCPUResult(
            matrixSize: n,
            iterations: iterations,
            gpuDeviceName: device.name,
            cpuAvgMs: cpuAvgMs,
            cpuGflops: cpuGflops,
            cpuAvgUsage: cpuUsageStats.avg,
            cpuPeakUsage: cpuUsageStats.peak,
            gpuWallAvgMs: gpuWallAvgMs,
            gpuHardwareAvgMs: gpuHwAvgMs,
            gpuHardwareGflops: gpuHwGflops,
            gpuRunCPUAvgUsage: gpuRunCPUStats.avg,
            gpuRunCPUPeakUsage: gpuRunCPUStats.peak,
            maxAbsDiff: maxDiff,
            sampleCheckedCount: checked,
            thermalState: SystemMetrics.thermalStateDescription
        )
    }

    private func runCPUGemm(a: [Float], b: [Float], c: inout [Float], n: Int) {
        let dim = Int32(n)
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            dim, dim, dim,
            1.0,
            a, dim,
            b, dim,
            0.0,
            &c, dim
        )
    }
}

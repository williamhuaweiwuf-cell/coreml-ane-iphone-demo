import Darwin
import Foundation
import Metal
import UIKit

/// 设备与系统运行状态采集工具
enum SystemMetrics {
    /// 获取当前 App 进程瞬时 CPU 占用率（百分比，多核可超过 100%）
    static func currentProcessCPUUsage() -> Double {
        var threadList: thread_act_array_t?
        var threadCount: mach_msg_type_number_t = 0
        let kret = task_threads(mach_task_self_, &threadList, &threadCount)
        guard kret == KERN_SUCCESS, let threads = threadList else {
            return 0
        }
        defer {
            let size = vm_size_t(threadCount) * vm_size_t(MemoryLayout<thread_t>.stride)
            vm_deallocate(mach_task_self_, vm_address_t(bitPattern: threads), size)
        }

        var totalUsage: Double = 0
        for i in 0..<Int(threadCount) {
            var info = thread_basic_info()
            var infoCount = mach_msg_type_number_t(THREAD_INFO_MAX)
            let kr = withUnsafeMutablePointer(to: &info) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(infoCount)) { intPtr in
                    thread_info(threads[i], thread_flavor_t(THREAD_BASIC_INFO), intPtr, &infoCount)
                }
            }
            if kr == KERN_SUCCESS, (info.flags & TH_FLAGS_IDLE) == 0 {
                totalUsage += Double(info.cpu_usage) / Double(TH_USAGE_SCALE) * 100.0
            }
        }
        return totalUsage
    }

    /// 设备硬件标识符，例如 "iPhone16,1"
    static var deviceIdentifier: String {
        var sysinfo = utsname()
        uname(&sysinfo)
        let mirror = Mirror(reflecting: sysinfo.machine)
        return mirror.children.reduce(into: "") { acc, elem in
            guard let value = elem.value as? Int8, value != 0 else { return }
            acc.append(Character(UnicodeScalar(UInt8(value))))
        }
    }

    /// 默认 Metal GPU 设备名称
    static var gpuName: String {
        MTLCreateSystemDefaultDevice()?.name ?? "Unavailable"
    }

    /// CPU 逻辑核心数
    static var cpuCoreCount: Int {
        ProcessInfo.processInfo.processorCount
    }

    /// 物理内存 (GB)
    static var physicalMemoryGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }

    /// 当前热状态中文描述
    static var thermalStateDescription: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "正常 (Nominal)"
        case .fair: return "轻度发热 (Fair)"
        case .serious: return "较热 (Serious)"
        case .critical: return "过热降频 (Critical)"
        @unknown default: return "未知"
        }
    }
}

/// 推理期间的高频 CPU 占用采样器
final class CPUSampler: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.computeBench.cpuSampler")
    private var timer: DispatchSourceTimer?
    private var samples: [Double] = []

    func start(intervalMs: Int = 15) {
        queue.sync {
            samples.removeAll()
            let t = DispatchSource.makeTimerSource(queue: queue)
            t.schedule(deadline: .now(), repeating: .milliseconds(intervalMs))
            t.setEventHandler { [weak self] in
                self?.samples.append(SystemMetrics.currentProcessCPUUsage())
            }
            self.timer = t
            t.resume()
        }
    }

    func stop() -> (avg: Double, peak: Double) {
        queue.sync {
            timer?.cancel()
            timer = nil
            // 至少采一次防止极短推理样本为空
            if samples.isEmpty {
                samples.append(SystemMetrics.currentProcessCPUUsage())
            }
            let avg = samples.reduce(0, +) / Double(samples.count)
            let peak = samples.max() ?? 0
            return (avg, peak)
        }
    }
}

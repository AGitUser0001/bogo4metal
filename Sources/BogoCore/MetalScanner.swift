import Foundation
import Metal

public struct ScannerError: Error, CustomStringConvertible {
    public let description: String
    init(_ description: String) { self.description = description }
}

public struct KernelTuning: Sendable {
    /// Last position drawn before the bound check. By default it follows the
    /// floor: a higher floor rejects more, so fewer draws are enough.
    public var screenLast: Int?
    /// Consecutive indices per GPU thread. Must be even.
    public var run: Int
    /// Threads per threadgroup, in SIMD groups of 32. Measured on an M3 Pro:
    /// small groups are about 5% faster than the largest allowed size.
    public var simdGroups: Int
    public init(screenLast: Int? = nil, run: Int = 256, simdGroups: Int = 2) {
        precondition(run > 0 && run % 2 == 0 && simdGroups > 0)
        self.screenLast = screenLast
        self.run = run
        self.simdGroups = simdGroups
    }
}

/// Runs the scan kernel through the Metal 4 command model. Up to `slots` scans
/// can be in flight. Use from one thread, and wait for scans in submission order.
public final class MetalScanner {
    /// The result word packs the offset within a scan into 27 bits.
    public static let maxCount: UInt64 = 1 << 27
    /// About 4 ms of work on an M3 Pro. Longer scans are no faster and make
    /// other apps wait longer for the GPU.
    public static let defaultCount: UInt64 = 1 << 25

    public final class Ticket {
        fileprivate let slot: Slot
        fileprivate let base: UInt64
        fileprivate init(slot: Slot, base: UInt64) {
            self.slot = slot
            self.base = base
        }
    }

    fileprivate final class Slot {
        let allocator: MTL4CommandAllocator
        let commands: MTL4CommandBuffer
        let table: MTL4ArgumentTable
        let params: MTLBuffer
        let out: MTLBuffer
        let done = DispatchSemaphore(value: 0)
        var busy = false
        // Written by the feedback handler before `done` is signalled.
        var error: Error?
        var gpuStart = 0.0
        var gpuEnd = 0.0

        init(_ device: MTLDevice) throws {
            let tableDescriptor = MTL4ArgumentTableDescriptor()
            tableDescriptor.maxBufferBindCount = 2
            guard let allocator = device.makeCommandAllocator(),
                  let commands = device.makeCommandBuffer(),
                  let params = device.makeBuffer(length: MemoryLayout<Params>.stride, options: .storageModeShared),
                  let out = device.makeBuffer(length: 4, options: .storageModeShared)
            else { throw ScannerError("could not allocate Metal resources") }
            self.allocator = allocator
            self.commands = commands
            self.params = params
            self.out = out
            table = try device.makeArgumentTable(descriptor: tableDescriptor)
            table.setAddress(params.gpuAddress, index: 0)
            table.setAddress(out.gpuAddress, index: 1)
        }
    }

    private struct Params {
        var seed: UInt64
        var base: UInt64
        var count: UInt32
        var floor: UInt32
    }

    public let deviceName: String
    /// Time the GPU spent on scans, counting overlapping scans once.
    public private(set) var gpuSeconds = 0.0
    private var lastGPUEnd = 0.0
    private let queue: MTL4CommandQueue
    private let pipelines: [Int: MTLComputePipelineState]
    private let residency: MTLResidencySet
    private let slots: [Slot]
    private let tuning: KernelTuning

    public init(slots slotCount: Int = 2, tuning: KernelTuning = KernelTuning()) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.metal4),
              let queue = device.makeMTL4CommandQueue()
        else { throw ScannerError("this Mac does not support Metal 4") }
        deviceName = device.name
        self.queue = queue
        self.tuning = tuning

        let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        var pipelines: [Int: MTLComputePipelineState] = [:]
        for depth in Set((0...24).map { Self.screenLast(floor: $0, tuning) }) {
            let options = MTLCompileOptions()
            options.preprocessorMacros = [
                "SCREEN_LAST": NSNumber(value: depth),
                "RUN": NSNumber(value: tuning.run),
                "POOL": NSNumber(value: Kernel.poolSize),
            ]
            let library = MTL4LibraryDescriptor()
            library.source = Kernel.source
            library.options = options
            let function = MTL4LibraryFunctionDescriptor()
            function.library = try compiler.makeLibrary(descriptor: library)
            function.name = "scan"
            let descriptor = MTL4ComputePipelineDescriptor()
            descriptor.computeFunctionDescriptor = function
            let pipeline = try compiler.makeComputePipelineState(descriptor: descriptor)
            guard pipeline.threadExecutionWidth == 32, tuning.simdGroups * 32 <= pipeline.maxTotalThreadsPerThreadgroup
            else { throw ScannerError("the kernel needs SIMD groups of 32 and at most \(pipeline.maxTotalThreadsPerThreadgroup) threads per group") }
            pipelines[depth] = pipeline
        }
        self.pipelines = pipelines

        slots = try (0..<slotCount).map { _ in try Slot(device) }
        residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        for slot in slots {
            residency.addAllocation(slot.params)
            residency.addAllocation(slot.out)
        }
        residency.commit()
        queue.addResidencySet(residency)
    }

    /// Measured on an M3 Pro: the fastest depth is about three above the floor.
    private static func screenLast(floor: Int, _ tuning: KernelTuning) -> Int {
        tuning.screenLast ?? min(max(floor + 3, 8), 17)
    }

    /// Starts scanning `count` indices from `base`, looking for scores above `floor`.
    public func submit(seed: UInt64, base: UInt64, count: UInt64, floor: Int) -> Ticket {
        precondition(count > 0 && count <= Self.maxCount)
        guard let slot = slots.first(where: { !$0.busy }) else { preconditionFailure("no free scan slot") }
        let pipeline = pipelines[Self.screenLast(floor: floor, tuning)]!
        slot.busy = true
        slot.params.contents().storeBytes(
            of: Params(seed: seed, base: base, count: UInt32(count), floor: UInt32(floor)), as: Params.self)
        slot.out.contents().storeBytes(of: 0, as: UInt32.self)

        slot.allocator.reset()
        slot.commands.beginCommandBuffer(allocator: slot.allocator)
        let encoder = slot.commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(slot.table)
        encoder.setThreadgroupMemoryLength(tuning.simdGroups * Kernel.poolSize * 4, index: 0)
        // Whole groups only: a partly filled SIMD group would strand survivors.
        let width = tuning.simdGroups * 32
        let perGroup = UInt64(width * tuning.run)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: Int((count + perGroup - 1) / perGroup), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
        slot.commands.endCommandBuffer()

        let options = MTL4CommitOptions()
        options.addFeedbackHandler { feedback in
            slot.error = feedback.error
            slot.gpuStart = feedback.gpuStartTime
            slot.gpuEnd = feedback.gpuEndTime
            slot.done.signal()
        }
        queue.commit([slot.commands], options: options)
        return Ticket(slot: slot, base: base)
    }

    /// The best candidate above the floor (lowest index on ties), or nil if there was none.
    public func wait(_ ticket: Ticket) throws -> Candidate? {
        let slot = ticket.slot
        slot.done.wait()
        slot.busy = false
        if let error = slot.error { throw error }
        gpuSeconds += max(0, slot.gpuEnd - max(slot.gpuStart, lastGPUEnd))
        lastGPUEnd = max(lastGPUEnd, slot.gpuEnd)
        let word = slot.out.contents().load(as: UInt32.self)
        guard word != 0 else { return nil }
        return Candidate(score: Int(word >> 27), index: ticket.base + UInt64(0x7ff_ffff - (word & 0x7ff_ffff)))
    }
}

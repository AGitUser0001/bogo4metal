import Foundation

public func monotonicSeconds() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1e9
}

/// Drives one lease on the GPU, keeping two scans queued so it never idles.
/// `duty` below 1 leaves that share of the time free for other GPU work.
public func runLease(
    _ scanner: MetalScanner, _ lease: LeaseTracker, duty: Double = 1,
    shouldContinue: () -> Bool,
    onChunk: (Chunk) -> Void = { _ in },
    onReport: (Report) throws -> Void
) throws {
    var tracker = lease
    var inFlight: [(chunk: Chunk, ticket: MetalScanner.Ticket)] = []
    let depth = duty < 1 ? 1 : 2
    // Scans still running when this returns early must finish before their slots are reused.
    defer { for item in inFlight { _ = try? scanner.wait(item.ticket) } }

    while shouldContinue() {
        while inFlight.count < depth, let chunk = tracker.plan(now: monotonicSeconds()) {
            let ticket = scanner.submit(seed: tracker.seed, base: chunk.base, count: chunk.count, floor: chunk.floor)
            inFlight.append((chunk, ticket))
        }
        guard !inFlight.isEmpty else { return }
        let (chunk, ticket) = inFlight.removeFirst()
        let gpuBefore = scanner.gpuSeconds
        let found = try scanner.wait(ticket)
        onChunk(chunk)
        if let report = tracker.complete(chunk, found: found) { try onReport(report) }
        if duty < 1 { Thread.sleep(forTimeInterval: (scanner.gpuSeconds - gpuBefore) * (1 - duty) / duty) }
    }
}

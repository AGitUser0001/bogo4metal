/// One GPU scan. Its floor and report window are fixed when it is planned.
public struct Chunk: Equatable, Sendable {
    public let base: UInt64
    public let count: UInt64
    public let floor: Int
    let window: Int
    let closesWindow: Bool
}

public struct Report: Equatable, Sendable {
    /// Total at the previous report, which is where this window starts.
    public let previousDone: UInt64
    public let totalDone: UInt64
    public let best: Candidate

    /// Recomputes the reported shuffle on the CPU and returns its permutation.
    /// Also checks that the best lies inside this window: the server may accept
    /// a best repeated from an earlier report, so it cannot be relied on to
    /// catch that mistake.
    public func verifiedPermutation(seed: UInt64) throws -> [UInt8] {
        guard best.index >= previousDone, best.index < totalDone else {
            throw ScannerError("best index \(best.index) is outside its window \(previousDone)..<\(totalDone)")
        }
        let deck = Reference.permutation(seed: seed, index: best.index)
        guard Reference.score(deck) == best.score else {
            throw ScannerError("GPU and CPU disagree at seed \(seed) index \(best.index)")
        }
        return deck
    }
}

/// Splits a lease into chunks and turns their results into reports.
///
/// The server expects `best_correct` to be the best since the previous report,
/// not the best of the lease. Scans overlap, so every chunk belongs to one
/// report window from the moment it is planned: its floor comes from that
/// window only, and a report covers exactly the chunks of its window. A floor
/// leaking into the next window would hide that window's real best.
public struct LeaseTracker {
    static let firstChunk: UInt64 = 1 << 22

    public let seed: UInt64
    public let count: UInt64
    private let chunkSize: UInt64
    private let interval: Double
    private var next: UInt64 = 0
    private var done: UInt64 = 0
    private var reported: UInt64 = 0
    private var planning = 0
    private var plannedInWindow = 0
    private var windowCount: UInt64 = 0
    private var windowStart: Double
    private var completing = 0
    private var best: Candidate?

    public init(seed: UInt64, count: UInt64, chunkSize: UInt64, interval: Double, now: Double) {
        self.seed = seed
        self.count = count
        self.chunkSize = chunkSize
        self.interval = interval
        windowStart = now
    }

    /// Plans the next chunk, or returns nil when the lease is fully planned.
    public mutating func plan(now: Double) -> Chunk? {
        guard next < count else { return nil }
        // A window opens without a floor, which makes scanning several times
        // slower, so it starts with small chunks. Sizes grow every second chunk
        // because two scans are in flight and the floor lags by that much.
        let ramp = Self.firstChunk << UInt64(2 * min(plannedInWindow / 2, 8))
        let size = min(chunkSize, ramp, count - next)
        next += size
        windowCount += size
        // The server rejects a report sent within 5 ms of the previous one, and
        // never replaces a lease whose last report was rejected. So when less
        // work is left than this window already holds, the window takes it all.
        let left = count - next
        let closes = left == 0 || (now - windowStart >= interval && left >= windowCount)
        let floor = planning == completing ? best?.score ?? 0 : 0
        let chunk = Chunk(base: next - size, count: size, floor: floor, window: planning, closesWindow: closes)
        plannedInWindow += 1
        if closes {
            planning += 1
            plannedInWindow = 0
            windowCount = 0
            windowStart = now
        }
        return chunk
    }

    /// Records a finished chunk. Chunks must complete in the order they were planned.
    public mutating func complete(_ chunk: Chunk, found: Candidate?) -> Report? {
        precondition(chunk.base == done && chunk.window == completing, "chunks completed out of order")
        done += chunk.count
        if let found {
            if found.score > best?.score ?? -1 { best = found }
        } else if best == nil {
            // Nothing above floor 0: every shuffle in the chunk scored 0.
            best = Candidate(score: 0, index: chunk.base)
        }
        guard chunk.closesWindow, let best else { return nil }
        completing += 1
        self.best = nil
        defer { reported = done }
        return Report(previousDone: reported, totalDone: done, best: best)
    }
}

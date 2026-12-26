import Testing
@testable import BogoCore

private func hunt(_ scanner: MetalScanner, seed: UInt64, count: UInt64, chunk: UInt64 = 1 << 27) throws -> Candidate? {
    var best: Candidate?
    var base: UInt64 = 0
    while base < count {
        let size = min(chunk, count - base)
        let found = try scanner.wait(scanner.submit(seed: seed, base: base, count: size, floor: best?.score ?? 0))
        if let found { best = found }
        base += size
    }
    return best
}

@Suite(.serialized) struct KernelTests {
    /// Known results from fastbogo over 2^30 shuffles.
    @Test(arguments: [(1, 12, 467_775_046), (2, 11, 45_049_385), (3, 12, 134_886_134)] as [(UInt64, Int, UInt64)])
    func matchesFastbogo(seed: UInt64, score: Int, index: UInt64) throws {
        #expect(try hunt(MetalScanner(), seed: seed, count: 1 << 30) == Candidate(score: score, index: index))
        #expect(Reference.score(Reference.permutation(seed: seed, index: index)) == score)
    }

    @Test func matchesReferenceOnManySmallRanges() throws {
        let scanner = try MetalScanner()
        var random = SystemRandomNumberGenerator()
        for _ in 0..<60 {
            let seed = random.next()
            let base = random.next() >> 16
            let count = UInt64.random(in: 1...6000)
            let expected = Reference.scan(seed: seed, range: base..<(base + count))
            let found = try scanner.wait(scanner.submit(seed: seed, base: base, count: count, floor: 0))
            #expect(found ?? Candidate(score: 0, index: base) == expected, "seed \(seed) base \(base) count \(count)")
            if expected.score > 0 {
                let above = try scanner.wait(scanner.submit(seed: seed, base: base, count: count, floor: expected.score))
                #expect(above == nil)
            }
        }
    }

    /// Large enough for several threadgroups and full survivor batches, with
    /// sizes that leave the last group partly outside the range.
    @Test func matchesReferenceAcrossThreadgroups() throws {
        let scanner = try MetalScanner()
        var random = SystemRandomNumberGenerator()
        for _ in 0..<4 {
            let seed = random.next()
            let base = random.next() >> 16
            let count = UInt64.random(in: 20_000...150_000)
            let expected = Reference.scan(seed: seed, range: base..<(base + count))
            for floor in 0...expected.score {
                let found = try scanner.wait(scanner.submit(seed: seed, base: base, count: count, floor: floor))
                #expect(found == (floor < expected.score ? expected : nil), "seed \(seed) base \(base) count \(count) floor \(floor)")
            }
        }
    }

    /// The screen depth depends on the floor, so this covers every pipeline.
    @Test func everyFloorFindsTheSameWinner() throws {
        let scanner = try MetalScanner()
        for floor in 0..<14 {
            let found = try scanner.wait(scanner.submit(seed: 1, base: 467_000_000, count: 1 << 20, floor: floor))
            #expect(found == (floor < 12 ? Candidate(score: 12, index: 467_775_046) : nil), "floor \(floor)")
        }
        // Seed 3 has nothing above 12 in this range.
        for floor in 12..<16 {
            var best: Candidate?
            for base in stride(from: UInt64(0), to: 1 << 30, by: 1 << 27) {
                if let found = try scanner.wait(scanner.submit(seed: 3, base: base, count: 1 << 27, floor: floor)) { best = found }
            }
            #expect(best == nil, "floor \(floor)")
        }
    }

    @Test func overlappingScansStayIndependent() throws {
        let scanner = try MetalScanner()
        let first = scanner.submit(seed: 1, base: 0, count: 5000, floor: 0)
        let second = scanner.submit(seed: 2, base: 7, count: 5000, floor: 0)
        #expect(try scanner.wait(first) == Reference.scan(seed: 1, range: 0..<5000))
        #expect(try scanner.wait(second) == Reference.scan(seed: 2, range: 7..<5007))
    }
}

@Suite struct LeaseTrackerTests {
    @Test func bestResetsAfterEveryReport() {
        var tracker = LeaseTracker(seed: 1, count: 1000, chunkSize: 100, interval: 1, now: 0)
        let a = tracker.plan(now: 0)!, b = tracker.plan(now: 1)!
        #expect(tracker.complete(a, found: Candidate(score: 12, index: 5)) == nil)
        #expect(tracker.complete(b, found: nil) == Report(previousDone: 0, totalDone: 200, best: Candidate(score: 12, index: 5)))
        let c = tracker.plan(now: 2)!
        #expect(c.floor == 0)
        #expect(tracker.complete(c, found: Candidate(score: 8, index: 250))
            == Report(previousDone: 200, totalDone: 300, best: Candidate(score: 8, index: 250)))
    }

    @Test func floorNeverLeaksIntoTheNextWindow() {
        var tracker = LeaseTracker(seed: 1, count: 1000, chunkSize: 100, interval: 1, now: 0)
        let a = tracker.plan(now: 0)!, b = tracker.plan(now: 1)!
        _ = tracker.complete(a, found: Candidate(score: 12, index: 5))
        // Planned while b, the end of the previous window, is still running.
        let c = tracker.plan(now: 1.1)!
        #expect(c.floor == 0)
        _ = tracker.complete(b, found: nil)
        _ = tracker.complete(c, found: Candidate(score: 9, index: 201))
        #expect(tracker.plan(now: 1.2)!.floor == 9)
    }

    @Test func coversTheWholeLeaseAndClosesTheTail() {
        var tracker = LeaseTracker(seed: 1, count: 250, chunkSize: 100, interval: 99, now: 0)
        var chunks: [Chunk] = []
        while let chunk = tracker.plan(now: 0) { chunks.append(chunk) }
        #expect(chunks.map(\.count) == [100, 100, 50])
        let reports = chunks.compactMap { tracker.complete($0, found: nil) }
        #expect(reports == [Report(previousDone: 0, totalDone: 250, best: Candidate(score: 0, index: 0))])
    }

    @Test(arguments: [200, 201, 299, 300, 350, 399, 400, 401, 550] as [UInt64])
    func aLeaseNeverEndsOnATinyReport(count: UInt64) {
        var tracker = LeaseTracker(seed: 1, count: count, chunkSize: 100, interval: 1, now: 0)
        var time = 0.0
        var reports: [Report] = []
        // From the second chunk on, every chunk is due for a report.
        while let chunk = tracker.plan(now: time) {
            time += 1
            if let report = tracker.complete(chunk, found: nil) { reports.append(report) }
        }
        #expect(reports.last?.totalDone == count)
        #expect(reports.allSatisfy { $0.totalDone - $0.previousDone >= 100 })
        for (earlier, later) in zip(reports, reports.dropFirst()) {
            #expect(later.previousDone == earlier.totalDone)
        }
    }

    @Test func refusesABestFromAnEarlierWindow() throws {
        let best = Reference.scan(seed: 7, range: 0..<1000)
        let good = Report(previousDone: 0, totalDone: 1000, best: best)
        #expect(try Reference.score(good.verifiedPermutation(seed: 7)) == best.score)
        let stale = Report(previousDone: 1000, totalDone: 2000, best: best)
        #expect(throws: ScannerError.self) { try stale.verifiedPermutation(seed: 7) }
        #expect(throws: ScannerError.self) { try good.verifiedPermutation(seed: 8) }
    }
}

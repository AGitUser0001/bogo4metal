/// A scored shuffle: the triple the server verifies.
public struct Candidate: Equatable, Sendable {
    public let score: Int
    public let index: UInt64
    public init(score: Int, index: UInt64) {
        self.score = score
        self.index = index
    }
}

/// Plain CPU implementation of the shuffle. It is the source of truth: every
/// GPU result is recomputed here before it is reported.
public enum Reference {
    public static let cards = 25
    static let stride: UInt64 = 0x9e37_79b9_7f4a_7c15

    static func mix(_ input: UInt64) -> UInt64 {
        var v = input
        v = (v ^ (v >> 30)) &* 0xbf58_476d_1ce4_e5b9
        v = (v ^ (v >> 27)) &* 0x94d0_49bb_1331_11eb
        return v ^ (v >> 31)
    }

    /// The permutation (values 1...25) that `seed` produces at `index`.
    public static func permutation(seed: UInt64, index: UInt64) -> [UInt8] {
        let z = seed &+ index &* stride
        let a = mix(z &+ stride), b = mix(z &+ stride &+ stride)
        var s = [UInt32(truncatingIfNeeded: a), UInt32(truncatingIfNeeded: a >> 32),
                 UInt32(truncatingIfNeeded: b), UInt32(truncatingIfNeeded: b >> 32)]
        if s.allSatisfy({ $0 == 0 }) { s[0] = 1 }

        func rotl(_ x: UInt32, _ k: UInt32) -> UInt32 { (x << k) | (x >> (32 - k)) }
        func next() -> UInt32 {
            let result = rotl(s[0] &+ s[3], 7) &+ s[0]
            let t = s[1] << 9
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]
            s[2] ^= t
            s[3] = rotl(s[3], 11)
            return result
        }

        var deck = (1...UInt8(cards)).map { $0 }
        for i in Swift.stride(from: cards - 1, to: 0, by: -1) {
            let bound = UInt32(i + 1)
            let threshold = (0 &- bound) % bound
            var v = next()
            while v < threshold { v = next() }
            deck.swapAt(i, Int(v % bound))
        }
        return deck
    }

    public static func score(_ deck: [UInt8]) -> Int {
        deck.enumerated().reduce(0) { $0 + (Int($1.element) == $1.offset + 1 ? 1 : 0) }
    }

    /// Best score in a range; the lowest index wins ties.
    public static func scan(seed: UInt64, range: Range<UInt64>) -> Candidate {
        var best = Candidate(score: -1, index: range.lowerBound)
        for index in range {
            let score = score(permutation(seed: seed, index: index))
            if score > best.score { best = Candidate(score: score, index: index) }
        }
        return best
    }
}

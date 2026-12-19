import Foundation

/// The Qwen4 n-gram PLE hash (docs/QWEN4_PORT.md, "n-gram PLE"), on the CPU.
///
/// Mirrors `Qwen4MoeTextNGramEmbedding` in the reference: `_splitmix64`,
/// `_build_layer_multipliers`, `_find_nth_prime_after` and the
/// `_shift_right_ignore_eos` history rule. For each token it gives 16 row ids,
/// one per n-gram head, **local to that head's table** (the reference's
/// single-table `head_offsets` are not added; the runtime addresses each
/// head's table on its own).
///
/// - Heads 0–7 (bigram): `((t0 * m0) ^ (t1 * m1)) % size_h`.
/// - Heads 8–15 (trigram): `((t0 * m0) ^ (t1 * m1) ^ (t2 * m2)) % size_h`.
///
/// `t1` is the previous token and `t2` the one before it; a position before the
/// sequence start reads as EOS, and so does `t2` when `t1` is EOS (an EOS
/// starts a new segment). Every product is below 2^63 because
/// `m < 2^63 / vocab`, so `UInt64` wrapping arithmetic equals torch's int64.
///
/// The hasher carries the last two token ids across calls, so a prompt hashed
/// in one call and then decoded one token at a time gives the same ids as one
/// call over the whole sequence. `reset()` starts a new sequence.
public struct Qwen4NGramHasher: Sendable, Equatable {
    public static let defaultVocabSize: UInt64 = 248_320
    public static let defaultEOS: UInt64 = 248_044
    public static let defaultSeed: UInt64 = 1234
    public static let defaultVocabSizeBase: UInt64 = 10_000_000

    static let splitmixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let primeLayerStride: UInt64 = 10_007

    public let ngramSize: Int
    public let headsPerNgram: Int
    public let eos: UInt64
    /// `m_0 ... m_{ngramSize-1}`, all odd.
    public let multipliers: [UInt64]
    /// Rows per head table: the `(h + 1)`-th prime after `vocabSizeBase - 1`
    /// (counting from this PLE layer's first head).
    public let headSizes: [UInt64]

    /// The token before the last (`tok[t-2]` for the next token); EOS at start.
    public private(set) var previous2: UInt64
    /// The last token (`tok[t-1]` for the next token); EOS at start.
    public private(set) var previous1: UInt64

    public var headCount: Int { (ngramSize - 1) * headsPerNgram }

    public init(vocabSize: UInt64 = defaultVocabSize,
                eos: UInt64 = defaultEOS,
                seed: UInt64 = defaultSeed,
                pleLayerIndex: Int = 0,
                vocabSizeBase: UInt64 = defaultVocabSizeBase,
                ngramSize: Int = 3,
                headsPerNgram: Int = 8) {
        precondition(ngramSize == 3, "the history state carries two tokens")
        self.ngramSize = ngramSize
        self.headsPerNgram = headsPerNgram
        self.eos = eos
        self.multipliers = Self.layerMultipliers(vocabSize: vocabSize, ngramSize: ngramSize,
                                                 pleLayerIndex: pleLayerIndex, seed: seed)
        let heads = (ngramSize - 1) * headsPerNgram
        var sizes: [UInt64] = []
        var prime = vocabSizeBase - 1
        // Head h of layer index L is the (L * heads + h + 1)-th prime after the base.
        for _ in 0..<(pleLayerIndex * heads) { prime = Self.nextPrime(after: prime) }
        for _ in 0..<heads {
            prime = Self.nextPrime(after: prime)
            sizes.append(prime)
        }
        self.headSizes = sizes
        self.previous2 = eos
        self.previous1 = eos
    }

    /// Forget the history: the next token starts a sequence.
    public mutating func reset() {
        previous2 = eos
        previous1 = eos
    }

    /// Row ids for `tokens`, token-major: `ids[t * 16 + h]`. Advances the history.
    public mutating func hash(tokens: [Int32]) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: tokens.count * headCount)
        out.withUnsafeMutableBufferPointer { buffer in
            for (t, token) in tokens.enumerated() {
                hashNext(token: token,
                         into: UnsafeMutableBufferPointer(rebasing: buffer[(t * headCount)...]))
            }
        }
        return out
    }

    /// Writes the `headCount` ids of one token into `ids` and advances the history.
    public mutating func hashNext(token: Int32, into ids: UnsafeMutableBufferPointer<UInt32>) {
        precondition(token >= 0, "token ids are non-negative")
        precondition(ids.count >= headCount, "ids needs \(headCount) slots")
        let t0 = UInt64(token)
        let t1 = previous1
        let t2 = t1 == eos ? eos : previous2
        let bigram = (t0 &* multipliers[0]) ^ (t1 &* multipliers[1])
        let trigram = bigram ^ (t2 &* multipliers[2])
        for h in 0..<headsPerNgram {
            ids[h] = UInt32(bigram % headSizes[h])
        }
        for h in headsPerNgram..<headCount {
            ids[h] = UInt32(trigram % headSizes[h])
        }
        previous2 = previous1
        previous1 = t0
    }

    // MARK: - Reference constants

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var z = value &+ splitmixGamma
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    static func layerMultipliers(vocabSize: UInt64, ngramSize: Int,
                                 pleLayerIndex: Int, seed: UInt64) -> [UInt64] {
        let maxLong = UInt64(Int64.max)
        let multiplierMax = maxLong / max(vocabSize, 1)
        let halfBound = max(1, multiplierMax / 2)
        let baseSeed = seed &+ primeLayerStride &* UInt64(pleLayerIndex)
        return (0..<ngramSize).map { index in
            let value = baseSeed &+ splitmixGamma &* UInt64(index + 1)
            return 2 * (splitmix64(value) % halfBound) + 1
        }
    }

    static func isPrime(_ value: UInt64) -> Bool {
        if value < 2 { return false }
        if value % 2 == 0 { return value == 2 }
        var divisor: UInt64 = 3
        while divisor * divisor <= value {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    static func nextPrime(after value: UInt64) -> UInt64 {
        var p = value + 1
        while !isPrime(p) { p += 1 }
        return p
    }
}

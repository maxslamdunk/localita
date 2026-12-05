import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Golden values come from a pure-Python transcription of the reference
/// (`_splitmix64`, `_build_layer_multipliers`, `_find_nth_prime_after`,
/// `_shift_right_ignore_eos` and `Qwen4MoeTextNGramEmbedding.forward`, without
/// head offsets), run with vocab 248,320, seed 1234, base 10,000,000, EOS
/// 248,044. The script applies HF's cummax segment rule over the whole history;
/// the Swift hasher uses mlx-lm's equivalent two-token rule, so agreement also
/// checks that the two rules match.
@Suite struct Qwen4NGramHasherTests {
    static let eos: Int32 = 248_044

    static let goldenMultipliers: [UInt64] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    static let goldenSizes: [UInt64] = [
        10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
        10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
    ]

    static let plain: [Int32] = [9707, 11, 1879, 374, 264, 1273]
    static let plainIDs: [[UInt32]] = [
        [3759915, 772435, 1318557, 4880714, 1144751, 2748304, 7588892, 2350152, 7530101, 7760161, 7614208, 7286816, 7744610, 5468291, 6915160, 51095],
        [320016, 9666563, 5340727, 3572188, 3068653, 9757552, 5040548, 4973915, 5777244, 2763872, 1522508, 3708304, 5311177, 8064173, 9135485, 4531536],
        [1493539, 3961315, 9850425, 9605444, 9650371, 1895371, 3702710, 6851762, 9714031, 8275954, 4442323, 3324646, 1959010, 452215, 7125974, 6107048],
        [9499141, 9472297, 4331200, 3301527, 2551394, 4707555, 5255762, 7490074, 3966460, 2914337, 9944335, 9016298, 1160328, 6418307, 5822424, 2456634],
        [5980988, 2543875, 9240109, 9288873, 9360461, 4925317, 2863715, 8567940, 9536816, 9620413, 9940828, 70588, 6928822, 530233, 8272115, 9876065],
        [6172400, 4147867, 2029958, 3201022, 4594494, 318546, 744408, 8521073, 9265742, 7164088, 999382, 8991485, 3016902, 3107309, 9833190, 9444421],
    ]

    static let eosInside: [Int32] = [100, 200, eos, 300, 400, eos, eos, 500]
    static let eosInsideIDs: [[UInt32]] = [
        [5545709, 6755440, 1749583, 8186277, 6929247, 8783817, 6625654, 2944684, 4193103, 469835, 8725752, 4619284, 106070, 1725162, 4450237, 8005601],
        [9161226, 874902, 1696292, 7363362, 3073997, 4822350, 9355654, 6944066, 6707226, 4897514, 8086202, 2021453, 6169614, 2445229, 7337678, 2923543],
        [4505496, 3717318, 9918106, 9011694, 6199062, 1571280, 6163750, 1592745, 127215, 9599468, 3409073, 9810336, 8261929, 4406954, 1072593, 9966012],
        [5482973, 6544261, 9394538, 6691462, 6267585, 7101923, 625401, 6676989, 5434976, 6916855, 807992, 1920333, 4370851, 4702887, 5373149, 482687],
        [1573542, 2684352, 3428052, 4098093, 4864362, 4955443, 6355317, 7497787, 8368980, 4018796, 9543979, 910540, 1622805, 3586181, 4547221, 4220720],
        [9789930, 206369, 791644, 8137240, 3545229, 4273441, 3808155, 2721105, 4547620, 9450190, 9540800, 1365179, 7045564, 2221988, 7756077, 9067004],
        [1179884, 8354413, 7190740, 55241, 2551794, 7868267, 4783548, 1135206, 7338318, 4071581, 8970553, 8836446, 6542459, 3132790, 4840611, 9638230],
        [1342151, 2153180, 8816673, 8941001, 1316525, 2460201, 278291, 9356179, 8791845, 1533346, 9225361, 1611364, 9099317, 8236741, 9149953, 2152218],
    ]

    static let leadingEOS: [Int32] = [eos, 42, 7]
    static let leadingEOSIDs: [[UInt32]] = [
        [1179884, 8354413, 7190740, 55241, 2551794, 7868267, 4783548, 1135206, 7338318, 4071581, 8970553, 8836446, 6542459, 3132790, 4840611, 9638230],
        [5998820, 4601780, 4612110, 7332935, 2378936, 490518, 5955897, 4891163, 9618182, 2045813, 8748122, 788191, 4469009, 6327670, 1798829, 2156681],
        [7503332, 6190706, 1685976, 3315112, 4950800, 2910694, 4358117, 3973095, 5649499, 6954304, 9501344, 6561138, 8212417, 6373320, 1344977, 5855697],
    ]

    @Test func multipliersAndHeadSizesMatchReference() {
        let hasher = Qwen4NGramHasher()
        #expect(hasher.multipliers == Self.goldenMultipliers)
        #expect(hasher.headSizes == Self.goldenSizes)
        #expect(hasher.headCount == 16)
        #expect(Self.goldenMultipliers.allSatisfy { $0 % 2 == 1 && $0 < UInt64(Int64.max) / 248_320 })
    }

    @Test(arguments: [0, 1, 2])
    func idsMatchReference(caseIndex: Int) {
        let (tokens, golden) = [(Self.plain, Self.plainIDs),
                                (Self.eosInside, Self.eosInsideIDs),
                                (Self.leadingEOS, Self.leadingEOSIDs)][caseIndex]
        var hasher = Qwen4NGramHasher()
        let ids = hasher.hash(tokens: tokens)
        #expect(ids == golden.flatMap { $0 })
        // The history now holds the last two tokens.
        #expect(hasher.previous1 == UInt64(tokens[tokens.count - 1]))
        #expect(hasher.previous2 == UInt64(tokens[tokens.count - 2]))
    }

    /// A 3-token prefill then one decode step at a time gives the same ids
    /// as one call; `reset` starts over.
    @Test func historyCarriesAcrossDecodeSteps() {
        var hasher = Qwen4NGramHasher()
        var ids = hasher.hash(tokens: Array(Self.eosInside[0..<3]))
        for token in Self.eosInside[3...] {
            ids += hasher.hash(tokens: [token])
        }
        #expect(ids == Self.eosInsideIDs.flatMap { $0 })

        hasher.reset()
        #expect(hasher.hash(tokens: Self.leadingEOS) == Self.leadingEOSIDs.flatMap { $0 })
    }

    /// The reference's two single-token calls (cache padded with EOS).
    @Test func singleTokenCallsMatchReference() {
        var hasher = Qwen4NGramHasher()
        let first = hasher.hash(tokens: [5])
        let second = hasher.hash(tokens: [6])
        #expect(first == [4616835, 5333875, 6176397, 9516326, 5177111, 6690116, 9769112, 2707612,
                          6540723, 3858794, 5228761, 2157146, 9021477, 2357863, 548571, 197658])
        #expect(second == [5777664, 6508740, 805947, 9030799, 7257096, 9282367, 7637754, 7893926,
                           38843, 2842238, 9881160, 8436952, 2081626, 2732969, 5661938, 9102263])
    }

    /// Gathers 72 B records from a small table file, packed and with padded
    /// head offsets.
    @Test(arguments: [false, true])
    func tableGatherCopiesRecords(padded: Bool) throws {
        let sizes: [UInt64] = [5, 7, 3]
        let record = Qwen4NGramTable.recordBytes
        let offsets: [Int] = padded
            ? [16, 16 + 5 * record + 40, 16 + 12 * record + 80]
            : Qwen4NGramTable.packedOffsets(headSizes: sizes)
        let total = offsets[2] + 3 * record + (padded ? 8 : 0)
        var rng = SeedTree(0x9E1).key("ngram-table-\(padded)")
        let bytes = (0..<total).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ngram-\(UUID().uuidString).bin")
        try Data(bytes).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }

        let table = try Qwen4NGramTable(url: url, headSizes: sizes,
                                        headByteOffsets: padded ? offsets : nil)
        let ids: [UInt32] = [4, 0, 2, 1, 6, 0, 0, 3, 1]   // three tokens × three heads
        var out = [UInt8](repeating: 0, count: ids.count * record)
        try out.withUnsafeMutableBytes { try table.gather(ids: ids, into: $0.baseAddress!) }
        for (index, id) in ids.enumerated() {
            let start = offsets[index % 3] + Int(id) * record
            #expect(Array(out[(index * record)..<((index + 1) * record)])
                    == Array(bytes[start..<(start + record)]))
        }
    }

    @Test func tableRejectsShortFile() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ngram-short-\(UUID().uuidString).bin")
        try Data(count: 100).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: Qwen4NGramTable.TableError.tooSmall(expected: 144, actual: 100)) {
            _ = try Qwen4NGramTable(url: url, headSizes: [2])
        }
    }
}

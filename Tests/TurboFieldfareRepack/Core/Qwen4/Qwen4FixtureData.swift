import Foundation

/// Bytes the Qwen4 install fixtures share: the small tokenizer files, and
/// pseudo-random data from a seed. (Until 2026-12-19 this was a tiny unsloth
/// MLX checkpoint, for the 1.x repacker.)
enum Qwen4FixtureData {
    static let tokenizerJSON = Data(#"{"model":{"type":"BPE"},"qwen4":true}"#.utf8)
    static let tokenizerConfigJSON = Data(#"{"tokenizer_class":"Qwen2Tokenizer"}"#.utf8)
    static let chatTemplate = Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8)

    static func bytes(seed: String, count: Int) -> Data {
        var state = seed.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 }
        var bytes = [UInt8](repeating: 0, count: count)
        for index in 0..<count {
            if index % 8 == 0 {
                state &+= 0x9E37_79B9_7F4A_7C15
            }
            var z = state &+ UInt64(index / 8)
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            bytes[index] = UInt8(truncatingIfNeeded: z >> UInt64((index % 8) * 8))
        }
        let data = Data(bytes)
        return data
    }
}

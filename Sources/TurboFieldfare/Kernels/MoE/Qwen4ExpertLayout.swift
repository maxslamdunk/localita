import Foundation

/// Qwen4-35B-A3B's routed-expert shape: hidden size and expert intermediate
/// size. The experts themselves are GGUF i-quants (`Qwen4IQExpertBlob`).
public enum Qwen4ExpertLayout {
    public static let hidden = 2048
    public static let intermediate = 512
}

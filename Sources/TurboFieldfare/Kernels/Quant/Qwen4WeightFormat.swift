import Foundation

/// Which Qwen4 `.gturbo` format a kernel wrapper reads weights from.
///
/// - `mlx`: format 1.x, the unsloth MLX build. Small per-channel vectors
///   (norm weights, `A_log`, `dt_bias`) are BF16, DeltaNet value heads are
///   grouped (v head j reads key head j / 2).
/// - `gguf`: format 2.0, ISTA's GGUF (docs/QWEN4_ISTA_MIGRATION.md). Those
///   vectors are F32, `ssm_a` replaces `A_log` (already `-exp(A_log)`), and
///   DeltaNet value heads are in llama.cpp's tiled order (key head j % 16).
///
/// Each wrapper picks its pipelines once, at init; `mlx` keeps the 1.x
/// kernel names and arithmetic, so a 1.x model runs the same code as before.
enum Qwen4WeightFormat: Sendable, Equatable {
    case mlx
    case gguf

    /// `base` for 1.x, `base + suffix` for 2.0.
    func kernel(_ base: String, suffix: String = "_f32") -> String {
        self == .mlx ? base : base + suffix
    }
}

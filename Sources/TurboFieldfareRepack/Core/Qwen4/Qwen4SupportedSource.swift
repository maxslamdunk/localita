import Foundation

/// unsloth's MLX build of Qwen4, pinned. Format 1.x was repacked from it,
/// until 2026-12-19; format 2.0 still takes its small files (tokenizer,
/// chat template, configs) from it (`Qwen4ISTASource.smallFileRepoID`), and
/// conversations saved under 1.x name it as their model.
public enum Qwen4SupportedSource {
    public static let unslothRepoID = "unsloth/Qwen4-35B-A3B-MLX-4bit"
    /// The commit `main` resolved to on 2026-12-05, which every 1.x
    /// install was repacked from.
    public static let unslothRevision = "f8a506500fc92edbc677b9155bf561745b85d942"
}

import Foundation
import TurboFieldfareRepackCore

/// Installs Qwen4-35B-A3B on this device: streams `unsloth/Qwen4-35B-A3B-MLX-4bit`
/// from Hugging Face and repacks it into a Qwen4 `.gturbo` folder, one window
/// of source bytes at a time (the checkpoint is never on disk whole).
public enum Qwen4DeviceInstall {
    public static let folderName = "qwen4.gturbo"

    /// Installs into `outputDirectory`. `resume` continues a partial install
    /// left by an interrupted run.
    public static func install(outputDirectory: URL, resume: Bool,
                               progress: @escaping @Sendable (String) -> Void) async throws {
        let options = Qwen4RepackOptions(outputDir: outputDirectory.path,
                                         modelID: Qwen4SupportedSource.unslothRepoID,
                                         resume: resume)
        _ = try await Qwen4Repack.runRemote(options: options) { event in
            progress(String(describing: event))
        }
    }
}

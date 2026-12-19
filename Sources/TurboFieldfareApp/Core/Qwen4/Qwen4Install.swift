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

    /// Installs ISTA's i-quant experts into `modelDirectory`
    /// (`Qwen4IQExpertInstall`); `layers` writes only those, into the
    /// partial folder, as a check against the real source.
    public static func installIQExperts(modelDirectory: URL, layers: [Int]?,
                                        progress: @escaping @Sendable (String) -> Void) async throws
        -> (written: Int, kept: Int, bytes: UInt64, finished: Bool) {
        let result = try await Qwen4IQExpertInstall.run(modelDirectory: modelDirectory.path, layers: layers) {
            progress(String(describing: $0))
        }
        return (result.layersWritten, result.layersReused, result.bytesDownloaded, result.directory != nil)
    }

    /// Installs or upgrades `modelDirectory` to format 2.0 from ISTA's GGUF
    /// (`Qwen4ISTAInstall`), whatever `AppModelInstallDescriptor.qwen4InstallsFormatV2`
    /// says: the harness's side install for the migration's Phases 5 and 7.
    public static func installFormatV2(modelDirectory: URL,
                                       progress: @escaping @Sendable (String) -> Void) async throws
        -> (finished: Bool, upgraded: Bool, written: [String], bytes: UInt64) {
        let result = try await Qwen4ISTAInstall.run(modelDirectory: modelDirectory.path) {
            progress(String(describing: $0))
        }
        return (result.directory != nil, result.upgraded, result.outputsWritten, result.bytesDownloaded)
    }
}

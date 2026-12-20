import Foundation
import TurboFieldfareRepackCore

/// Qwen4's folder and the harness's direct call into its installer. The
/// app installs and updates through `RepackModelInstallerClient.qwen4`,
/// which runs the same 2.0 installer (`Qwen4ISTAInstall`).
public enum Qwen4DeviceInstall {
    public static let folderName = "qwen4.gturbo"

    /// Installs or upgrades `modelDirectory` to format 2.0 from ISTA's GGUF
    /// (`Qwen4ISTAInstall`): the harness's side install.
    public static func installFormatV2(modelDirectory: URL,
                                       progress: @escaping @Sendable (String) -> Void) async throws
        -> (finished: Bool, upgraded: Bool, written: [String], bytes: UInt64) {
        let result = try await Qwen4ISTAInstall.run(modelDirectory: modelDirectory.path) {
            progress(String(describing: $0))
        }
        return (result.directory != nil, result.upgraded, result.outputsWritten, result.bytesDownloaded)
    }
}

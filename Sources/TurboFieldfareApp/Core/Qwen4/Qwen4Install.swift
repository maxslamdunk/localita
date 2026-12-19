import Foundation
import TurboFieldfareRepackCore

/// Qwen4's folder and the harness's direct calls into its installers. The
/// app installs and updates through `RepackModelInstallerClient.qwen4`,
/// which runs the same 2.0 installer (`Qwen4ISTAInstall`).
public enum Qwen4DeviceInstall {
    public static let folderName = "qwen4.gturbo"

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

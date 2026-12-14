import Foundation
import Metal
import Testing
@testable import TurboFieldfare

extension Qwen4NextLayerGuessTests {
    /// The manifest `sourceSnapshotHash` of the pinned unsloth source.
    private static let qwen4Snapshot =
        "sha256:2658f58b233ca512783b07a54e22af12074ddd416cf1630949bfca20b8686d05"
    private static let qwen4GuessSHA256 =
        "86b5de62daa6d21e9d6617c6100607c30fce0ab710c90cd3065db55ab0d4cd41"

    /// The runtime ships the fitted guess for the pinned Qwen4 source, intact.
    /// Any other model, Gemma's included, falls back to the router.
    @Test func shipsFittedGuessForQwen4() throws {
        let device = try MetalContext().device
        func lookup(_ hash: String?) throws -> Qwen4NextLayerGuess? {
            try Qwen4NextLayerGuess.bundled(sourceSnapshotHash: hash, numLayers: 40,
                                            numExperts: 256, hidden: 2048, device: device)
        }
        let qwen4 = try #require(try lookup(Self.qwen4Snapshot))
        #expect(qwen4.sha256 == Self.qwen4GuessSHA256)
        #expect(try lookup("sha256:bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13") == nil)
        #expect(try lookup("sha256:" + String(repeating: "0", count: 64)) == nil)
        #expect(try lookup(nil) == nil)
    }
}

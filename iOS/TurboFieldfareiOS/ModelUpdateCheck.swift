import Foundation
import TurboFieldfareAppCore

/// `--model-update-check`: runs Qwen4's in-app update (format 1.x to 2.0,
/// docs/QWEN4_ISTA_MIGRATION.md Phase 6) through the chat's own `AppModel`,
/// and writes what happened to `Documents/model-update-<stamp>.log`.
///
/// Test-only, like `--model-switch-check`. It takes the path Settings takes:
/// select Qwen4, unload, `installModel()`. So the phone exercises the real
/// update over the real 1.x install, which the Mac tests can only exercise
/// on synthetic folders. A stopped run resumes from the installer's own
/// checkpoint on the next launch with the same argument.
///
/// After the update it loads the model once, to show that 2.0 loads, and
/// leaves the phone on the model it started on.
@MainActor
enum ModelUpdateCheck {
    static let isRequested = LaunchArguments.all.contains("--model-update-check")

    static func run(_ model: AppModel) async {
        let log = RunLog(label: "model-update")
        func emit(_ event: String, _ detail: String = "") { log.write(event, detail) }
        func state(_ tag: String) {
            emit(tag, "model=\(model.installDescriptor.key) "
                + "status=\(model.installationStatus) "
                + "upgrade=\(model.modelUpgradeReason ?? "none") "
                + "readiness=\(model.installReadiness) "
                + "load=\(model.loadState) "
                + "free=\(DeviceState.freeSpaceBytes())")
        }

        let start = model.installDescriptor
        state("launch")
        if model.installDescriptor != .qwen4 {
            ChatSession.selectModel(.qwen4, in: model)
        }
        if model.loadState.isReady || model.loadState.isLoading {
            model.unloadModel()
        }
        do {
            try await waitUntil(seconds: 120) {
                model.loadState == .notLoaded || model.loadState.isFailed
            }
            guard model.needsModelDownload else {
                state("ready")
                emit("nothing-to-do", "no install or update is owed")
                return finish(model, restoring: start, emit: emit)
            }
            model.refreshInstallReadiness()
            try await waitUntil(seconds: 60) {
                if case .checking = model.installReadiness { return false }
                return true
            }
            state("ready")
            guard model.canInstallModel else {
                emit("fail", "cannot install: readiness=\(model.installReadiness)")
                return finish(model, restoring: start, emit: emit)
            }
            let started = Date()
            model.installModel()
            try await waitUntil(seconds: 20) { model.isInstallingModel }
            var lastLine = ""
            var lastWrite = Date.distantPast
            while model.isInstallingModel {
                let line = "\(model.installState)"
                if line != lastLine, Date().timeIntervalSince(lastWrite) >= 30 {
                    emit("progress", line)
                    lastLine = line
                    lastWrite = Date()
                }
                try await Task.sleep(for: .seconds(1))
            }
            emit("install-ended", "state=\(model.installState) "
                + "seconds=\(Int(Date().timeIntervalSince(started)))")
            state("after")
            guard model.isModelInstalled, model.modelUpgradeReason == nil else {
                emit("fail", "the update did not finish")
                return finish(model, restoring: start, emit: emit)
            }
            let loadStarted = Date()
            model.loadModel()
            try await waitUntil(seconds: 600) {
                model.loadState.isReady || model.loadState.isFailed
            }
            emit("loaded", "load=\(model.loadState) "
                + "s=\(Int(Date().timeIntervalSince(loadStarted)))")
            model.unloadModel()
        } catch {
            emit("fail", String(describing: error))
        }
        finish(model, restoring: start, emit: emit)
    }

    private static func finish(_ model: AppModel, restoring start: AppModelInstallDescriptor,
                               emit: (String, String) -> Void) {
        if model.installDescriptor != start, !model.isInstallingModel {
            ChatSession.selectModel(start, in: model)
        }
        emit("done", "model=\(model.installDescriptor.key)")
    }

    private static func waitUntil(seconds: Double,
                                  _ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() {
            guard Date() < deadline else { throw CheckError("timed out after \(Int(seconds)) s") }
            try await Task.sleep(for: .milliseconds(200))
        }
    }

    private struct CheckError: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}

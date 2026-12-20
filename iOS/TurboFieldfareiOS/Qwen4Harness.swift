import Foundation
import UIKit
import TurboFieldfare
import TurboFieldfareAppCore

/// The Qwen4 port's device harness, reached with `--autorun --qwen4` and one
/// mode:
///
/// - `--qwen4-iq-install [--qwen4-iq-layers n,n] [--qwen4-iq-check-folder <name>]`:
///   install ISTA's i-quant experts (`installIQ`).
/// - `--qwen4-ista-install --qwen4-folder <name>`: install format 2.0 from
///   ISTA's GGUF into `Documents/<name>/qwen4.gturbo` beside the model
///   (`istaInstall`). The first run mirrors the model there by hard links, so
///   on a 1.x model the run is the real upgrade, and the model is never
///   written. The app installs and updates through the same installer
///   (`RepackModelInstallerClient.qwen4`).
/// - `--qwen4-remove-folder --qwen4-folder <name>`: delete the side model
///   folder `Documents/<name>` (`removeSideFolder`), never the model.
/// - `--qwen4-folder <name>` with any other mode loads or installs
///   `Documents/<name>/qwen4.gturbo` instead of the model.
/// - `--qwen4-check <folder>`: compare every layer against the reference
///   dumps pushed to `Documents/<folder>` (`reference_dump.py`).
/// - `--qwen4-generate [--case <id> | --qwen4-text <message>] [--max-new N] [--qwen4-thinking]`:
///   one chat turn, greedy, with timings. `--case` takes a frozen
///   `real-generation-v1` prompt (short and medium fit v1's 2048-token
///   context; long does not) and defaults to 1024 new tokens.
///   `--qwen4-repeat N` runs the prompt N times on one loaded
///   model, each from an empty context. `--qwen4-drain A,B,B,A` is the
///   battery drain test instead (`drain`), `--qwen4-sustain A,C,C,A` the
///   sustained-speed test from a cool start (`sustain`).
///   The GPU keep-alive in decode follows the app (on, since 2026-12-14);
///   `--qwen4-no-keepalive` turns it off, `--qwen4-keepalive` on, and
///   `--qwen4-keepalive-thermal` runs it only below `serious`. `--qwen4-warm none|read|forward`
///   warms the resident weights after the load (`Qwen4Engine.WeightWarmup`;
///   the default is the app's, `read`).
///   `--qwen4-no-autoreleasepool` runs each forward without its own
///   autorelease pool (A/B only; every mode).
///   `--qwen4-tiled-attention` puts prefill's dense full
///   attention back on the scalar tiled kernel (A/B only). `--qwen4-no-overlap` reads, runs and waits prefill's
///   routed tiles one at a time (A/B only). `--qwen4-chunk N` sets the
///   prefill chunk (default 1024, the app's). `--qwen4-early-read N` reads N predicted experts of the next layer
///   while storage is idle (0 is off; the default is the app's, 2).
///   `--qwen4-early-guess router` scores those reads with the next layer's
///   router instead of the shipped fitted guess (the default since
///   2026-12-14); `--qwen4-early-guess <file in Documents>` with another
///   fitted guess file (`Qwen4NextLayerGuess`).
///   `--qwen4-expert-skip <spec>` drops routed experts in decode, which
///   changes the output (an `ExpertSkipPolicy` spec such as `miss:0.10`;
///   off by default).
///   `--slots` is taken literally, unlike the app's setting, which counts
///   the memory of the affine slots Qwen4 used before 2026-12-13.
///   Generation logs a `mem` line (footprint and phone-wide wired, free and
///   compressor memory) after the warm-up, every 128 tokens and at the end.
///   `--qwen4-gpu-profile` adds GPU time per block (a profiling run: its
///   tok/s is not a speed figure). `--qwen4-prompt-ids <file in Documents>
///   [--qwen4-prompt-length N]` replaces the prompt with the file's `ids`
///   (JSON), raw and repeated to N tokens: a context of a chosen length.
///   `--qwen4-dense` attends densely past position 2,051 (a control).
///   `--qwen4-ungrouped-attention` decodes full attention on the per-Q-head
///   kernel over a gathered copy, as before 2026-12-17 (an A/B control).
/// - `--qwen4-chat`: the app's conversation path, greedy. Three turns, the
///   first cut by its token budget so the second replays the boundary token;
///   then the first two turns restored from their record and the third run
///   again, which should match the continued conversation.
/// - `--qwen4-context N` (any mode that loads the model): the context to
///   allocate, default 2,048 (the app's is 8,192 since 2026-12-18). Past
///   2,051 tokens the full-attention layers attend sparsely (`Qwen4Indexer`).
/// - `--qwen4-fill`: one chat grown to the context (2,048 by default) with the app's
///   Qwen4 sampling (seed 1), as a user would fill it: long answers, then a
///   question about the first message, then short messages until one is
///   refused. Then the whole chat restored from its record, as a reopened
///   chat is, and one more message, which must be refused too.
///
/// - `--qwen4-teacher <file in Documents> [--qwen4-dense]`: the sparse-attention
///   check. The file is JSON, `{"ids": [...], "regions": [[a, b], ...],
///   "select": [...]}`; the text is teacher-forced through `regions`
///   (`Qwen4Engine.teacherForce`). `--qwen4-dense` is the control arm. Use
///   it with a `--qwen4-context` that holds the text.
///
/// Writes `Documents/qwen4-<mode>-<stamp>.log`, which `devicectl` pulls.
enum Qwen4Harness {
    static var requested: Bool { LaunchArguments.all.contains("--qwen4") }

    final class Log: @unchecked Sendable {
        let url: URL
        private let lock = NSLock()
        private let handle: FileHandle?
        private let start = DispatchTime.now().uptimeNanoseconds
        let mirror: @Sendable (String) -> Void

        init(mode: String, mirror: @escaping @Sendable (String) -> Void) {
            let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            url = docs.appendingPathComponent("qwen4-\(mode)-\(stamp).log")
            FileManager.default.createFile(atPath: url.path, contents: nil)
            handle = try? FileHandle(forWritingTo: url)
            self.mirror = mirror
        }

        func write(_ line: String) {
            let t = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            let text = String(format: "[%8.2f] ", t) + line
            lock.lock()
            handle?.write((text + "\n").data(using: .utf8)!)
            try? handle?.synchronize()
            lock.unlock()
            mirror(text)
        }
    }

    static func value(after flag: String) -> String? {
        let args = LaunchArguments.all
        guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    static var defaultModelDirectory: URL { ModelLocation.directory(named: Qwen4DeviceInstall.folderName) }

    /// `Documents/<name>` from `--qwen4-folder <name>`, or nil.
    static var sideFolder: URL? {
        guard let name = value(after: "--qwen4-folder"), !name.isEmpty, !name.contains("/"),
              !name.hasPrefix(".") else { return nil }
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(name, isDirectory: true)
    }

    static var modelDirectory: URL {
        sideFolder?.appendingPathComponent(Qwen4DeviceInstall.folderName, isDirectory: true)
            ?? defaultModelDirectory
    }

    static func run(context: MetalContext, mirror: @escaping @Sendable (String) -> Void) async throws {
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        let args = LaunchArguments.all
        if args.contains("--qwen4-iq-install") {
            try await installIQ(mirror: mirror)
        } else if args.contains("--qwen4-ista-install") {
            try await istaInstall(mirror: mirror)
        } else if args.contains("--qwen4-remove-folder") {
            try removeSideFolder(mirror: mirror)
        } else if let folder = value(after: "--qwen4-check") {
            try await check(context: context, folder: folder, mirror: mirror)
        } else if args.contains("--qwen4-chat") {
            try await chat(context: context, mirror: mirror)
        } else if args.contains("--qwen4-fill") {
            try await fill(context: context, mirror: mirror)
        } else if let file = value(after: "--qwen4-teacher") {
            try await teacher(context: context, file: file, mirror: mirror)
        } else {
            try await generate(context: context, mirror: mirror)
        }
    }

    /// `--qwen4-iq-install [--qwen4-iq-layers n,n] [--qwen4-iq-check-folder <name>]`:
    /// installs ISTA's i-quant experts as the app does. With a check folder
    /// they go into `Documents/<name>/qwen4.gturbo` instead of the model, so
    /// a few layers can be fetched and hashed without touching it; the folder
    /// is removed at the end unless `--qwen4-iq-keep`.
    static func installIQ(mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "iq-install", mirror: mirror)
        var target = modelDirectory
        var checkFolder: URL?
        if let folder = value(after: "--qwen4-iq-check-folder"), !folder.isEmpty, !folder.contains("/"),
           !folder.hasPrefix(".") {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            checkFolder = docs.appendingPathComponent(folder, isDirectory: true)
            target = checkFolder!.appendingPathComponent(Qwen4DeviceInstall.folderName, isDirectory: true)
            try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        }
        let layers = value(after: "--qwen4-iq-layers").map { $0.split(separator: ",").compactMap { Int($0) } }
        log.write("iq-install target=\(target.path) layers=\(layers.map { "\($0)" } ?? "all") free=\(DeviceState.freeSpaceBytes())")
        let started = Date()
        let lastLine = LastLine()
        do {
            let result = try await Qwen4DeviceInstall.installIQExperts(modelDirectory: target, layers: layers) { event in
                if lastLine.changed(event) { log.write("progress \(event)") }
            }
            log.write("iq-install-done written=\(result.written) kept=\(result.kept) bytes=\(result.bytes)"
                      + " finished=\(result.finished) seconds=\(Int(Date().timeIntervalSince(started)))"
                      + " free=\(DeviceState.freeSpaceBytes())")
        } catch {
            log.write("iq-install-failed \(String(describing: error))")
            throw error
        }
        if let checkFolder, !LaunchArguments.all.contains("--qwen4-iq-keep") {
            try FileManager.default.removeItem(at: checkFolder)
            log.write("iq-install-check-folder-removed \(checkFolder.lastPathComponent)")
        }
    }

    /// `--qwen4-ista-install --qwen4-folder <name>`: format 2.0 beside the
    /// model. When neither the side model nor its partial folder exists, the
    /// 1.x model is mirrored there first: directories made, files hard-linked
    /// (no bytes copied). The installer writes only new files in its partial
    /// folder and unlinks the old ones, so the model's own files are never
    /// written, and the side run is the real 1.x upgrade.
    static func istaInstall(mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "ista-install", mirror: mirror)
        guard let side = sideFolder else {
            log.write("ista-install-failed needs --qwen4-folder <name>; it never installs over the model")
            throw CocoaError(.featureUnsupported)
        }
        let target = modelDirectory
        let fm = FileManager.default
        let partial = target.deletingLastPathComponent()
            .appendingPathComponent(target.lastPathComponent + ".partial", isDirectory: true)
        if !fm.fileExists(atPath: target.path), !fm.fileExists(atPath: partial.path) {
            let source = defaultModelDirectory
            try fm.createDirectory(at: side, withIntermediateDirectories: true)
            let linked = try mirrorByHardLinks(from: source, to: target)
            log.write("ista-install mirrored \(source.lastPathComponent) files=\(linked)")
        }
        log.write("ista-install target=\(target.path) free=\(DeviceState.freeSpaceBytes())")
        let started = Date()
        let lastLine = LastLine()
        do {
            let result = try await Qwen4DeviceInstall.installFormatV2(modelDirectory: target) { event in
                if lastLine.changed(event) { log.write("progress \(event)") }
            }
            log.write("ista-install-done finished=\(result.finished) upgraded=\(result.upgraded)"
                      + " written=\(result.written.joined(separator: ",")) bytes=\(result.bytes)"
                      + " seconds=\(Int(Date().timeIntervalSince(started))) free=\(DeviceState.freeSpaceBytes())")
        } catch {
            log.write("ista-install-failed \(String(describing: error))")
            throw error
        }
    }

    /// `--qwen4-remove-folder --qwen4-folder <name>`: deletes `Documents/<name>`,
    /// a side model a `--qwen4-ista-install` made. Refuses unless the folder is
    /// a direct child of Documents, holds a `qwen4.gturbo` with a manifest, and
    /// is not the model's own folder or inside it. Its expert files are hard
    /// links shared with the model, so removing them only drops a link.
    static func removeSideFolder(mirror: @escaping @Sendable (String) -> Void) throws {
        let log = Log(mode: "remove-folder", mirror: mirror)
        let fm = FileManager.default
        let documents = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].resolvingSymlinksInPath()
        guard let side = sideFolder?.resolvingSymlinksInPath() else {
            log.write("remove-folder-refused needs --qwen4-folder <name>")
            throw CocoaError(.featureUnsupported)
        }
        let model = defaultModelDirectory.resolvingSymlinksInPath().standardizedFileURL.path
        let target = side.standardizedFileURL.path
        let manifest = side.appendingPathComponent(Qwen4DeviceInstall.folderName)
            .appendingPathComponent("manifest.json").path
        guard side.deletingLastPathComponent().standardizedFileURL.path == documents.standardizedFileURL.path,
              target != model, !model.hasPrefix(target + "/"), !target.hasPrefix(model + "/"),
              fm.fileExists(atPath: manifest) else {
            log.write("remove-folder-refused target=\(side.lastPathComponent) not a side model folder")
            throw CocoaError(.featureUnsupported)
        }
        log.write("remove-folder target=Documents/\(side.lastPathComponent) free=\(DeviceState.freeSpaceBytes())"
                  + " model-intact=\(fm.fileExists(atPath: defaultModelDirectory.appendingPathComponent("manifest.json").path))")
        try fm.removeItem(at: side)
        log.write("remove-folder-done exists=\(fm.fileExists(atPath: side.path)) free=\(DeviceState.freeSpaceBytes())"
                  + " model-intact=\(fm.fileExists(atPath: defaultModelDirectory.appendingPathComponent("manifest.json").path))")
    }

    /// Recreates `source`'s tree at `destination` with every regular file
    /// hard-linked; returns the number of files linked.
    static func mirrorByHardLinks(from source: URL, to destination: URL) throws -> Int {
        let fm = FileManager.default
        try fm.createDirectory(at: destination, withIntermediateDirectories: false)
        var linked = 0
        for name in try fm.contentsOfDirectory(atPath: source.path) {
            let from = source.appendingPathComponent(name)
            let to = destination.appendingPathComponent(name)
            let type = try fm.attributesOfItem(atPath: from.path)[.type] as? FileAttributeType
            if type == .typeDirectory {
                linked += try mirrorByHardLinks(from: from, to: to)
            } else if type == .typeRegular {
                try fm.linkItem(at: from, to: to)
                linked += 1
            }
        }
        return linked
    }

    /// Drops repeats of the same progress line (byte counters change often).
    final class LastLine: @unchecked Sendable {
        private let lock = NSLock()
        private var last = ""
        private var lastTime = Date.distantPast
        func changed(_ line: String) -> Bool {
            lock.lock(); defer { lock.unlock() }
            let head = String(line.prefix(40))
            let now = Date()
            if head != last || now.timeIntervalSince(lastTime) > 10 {
                last = head
                lastTime = now
                return true
            }
            return false
        }
    }

    static func load(context: MetalContext, log: Log) throws -> Qwen4Engine {
        let slots = Int(value(after: "--slots") ?? "") ?? 24
        let t0 = Date()
        let chunk = Int(value(after: "--qwen4-chunk") ?? "") ?? Qwen4Engine.defaultMaxChunk
        let maxContext = Int(value(after: "--qwen4-context") ?? "") ?? 2048
        let engine = try Qwen4Engine(modelDirectory: modelDirectory, context: context, slots: slots,
                                     maxContext: maxContext, maxChunk: chunk)
        log.write("model-loaded slots=\(slots) chunk=\(chunk) context=\(maxContext) seconds=\(String(format: "%.2f", Date().timeIntervalSince(t0)))"
            + " footprint=\(Mem.footprint())")
        log.write("model-format=\(engine.formatSummary) folder=\(modelDirectory.deletingLastPathComponent().lastPathComponent)")
        let iq = engine.iqExpertsSummary
        log.write("iq-experts source=\(iq.source) slot-bytes-all-layers=\(iq.strideSum)")
        // Here rather than in `generate`, so the layer check takes it too.
        engine.prefillTensorOpsAttention = !LaunchArguments.all.contains("--qwen4-tiled-attention")
        log.write("prefill-tensorops-attention=\(engine.prefillTensorOpsAttention)")
        engine.drainsAutoreleasePool = !LaunchArguments.all.contains("--qwen4-no-autoreleasepool")
        log.write("autoreleasepool-per-forward=\(engine.drainsAutoreleasePool)")
        return engine
    }

    static func check(context: MetalContext, folder: String, mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "check", mirror: mirror)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dumps = docs.appendingPathComponent(folder, isDirectory: true)
        log.write("check dumps=\(dumps.path)")
        let engine = try load(context: context, log: log)
        let summary = try await Task.detached(priority: .userInitiated) {
            try engine.layerCheck(dumpDirectory: dumps) { log.write($0) }
        }.value
        log.write("check-done worst=\(summary.worstLayerRel) peak=\(Mem.peak())")
    }

    static func teacher(context: MetalContext, file: String, mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "teacher", mirror: mirror)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        guard !file.contains("/"),
              let root = try JSONSerialization.jsonObject(with: Data(contentsOf: docs.appendingPathComponent(file)))
                as? [String: Any],
              let ids = (root["ids"] as? [NSNumber])?.map({ Int32(truncating: $0) }),
              let regions = (root["regions"] as? [[NSNumber]])?.map({ $0[0].intValue..<$0[1].intValue }) else {
            log.write("teacher-error malformed \(file)")
            return
        }
        let select = Set(((root["select"] as? [NSNumber]) ?? []).map(\.intValue))
        let sparse = !LaunchArguments.all.contains("--qwen4-dense")
        let engine = try load(context: context, log: log)
        log.write("teacher file=\(file) tokens=\(ids.count) regions=\(regions) sparse=\(sparse)"
            + " thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery())")
        let t0 = Date()
        try await Task.detached(priority: .userInitiated) {
            try engine.teacherForce(ids: ids, regions: regions, selectPositions: select, sparse: sparse) { log.write($0) }
        }.value
        log.write(String(format: "teacher-done seconds=%.1f", Date().timeIntervalSince(t0)) + " peak=\(Mem.peak()) mem \(Mem.line())")
    }

    static func chat(context: MetalContext, mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "chat", mirror: mirror)
        let tokenizer = try await Qwen4Tokenizer.load(
            from: Qwen4Tokenizer.tokenizerFolder(forModelDirectory: modelDirectory))
        let engine = try load(context: context, log: log)
        log.write("thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery())")
        try await Task.detached(priority: .userInitiated) {
            let conversation = Qwen4Conversation(engine: engine, tokenizer: tokenizer)
            let turns: [(String, Int)] = [
                ("Name three rivers in Europe and one fact about each.", 24),
                ("Now the longest of them: which countries does it flow through?", 96),
                ("Answer in one sentence: which of those rivers is the shortest?", 64),
            ]
            func text(_ ids: [Int32]) -> String {
                tokenizer.decode(ids, skipSpecialTokens: false).debugDescription
            }
            var records: [Qwen4Conversation.Turn] = []
            for (i, (message, maxNew)) in turns.enumerated() {
                let turn = try conversation.send(message, enableThinking: false, maxNewTokens: maxNew,
                                                 sampling: .greedy)
                records.append(turn)
                log.write(String(format: "turn %d reason=%@ prompt=%d cached=%d computed=%d generated=%d kv=%d"
                                 + " replay=%@ prefill_s=%.2f decode_s=%.2f tok_s=%.3f hit=%.4f",
                                 i, "\(turn.reason)", turn.promptTokenIDs.count, turn.cachedTokens,
                                 turn.computedPrefillTokens, turn.completionTokens, turn.kvTokens,
                                 "\(turn.boundaryNeedsReplay)", turn.prefillSeconds, turn.decodeSeconds,
                                 turn.decodeSeconds > 0 ? Double(turn.completionTokens) / turn.decodeSeconds : 0,
                                 turn.expertsRequested > 0
                                    ? 1 - Double(turn.expertsMissed) / Double(turn.expertsRequested) : 0))
                log.write("turn \(i) text \(text(turn.generatedTokenIDs + turn.boundaryTokenIDs))")
            }
            // The record's invariant: every turn's prompt and generated tokens
            // are the state's tokens, in order.
            let recorded = records.flatMap { $0.promptTokenIDs + $0.generatedTokenIDs }
            log.write("lineage-match=\(recorded == conversation.kvTokenIDs) recorded=\(recorded.count)"
                + " kv=\(conversation.kvTokenCount)")

            // Restore the first two turns and run the third again.
            let firstTwo = records.prefix(2).flatMap { $0.promptTokenIDs + $0.generatedTokenIDs }
            conversation.reset()
            let r0 = DispatchTime.now().uptimeNanoseconds
            try conversation.restore(tokenIDs: firstTwo, boundaryTokenIDs: records[1].boundaryTokenIDs,
                                     boundaryNeedsReplay: records[1].boundaryNeedsReplay)
            let restoreSeconds = Double(DispatchTime.now().uptimeNanoseconds - r0) / 1e9
            let again = try conversation.send(turns[2].0, enableThinking: false,
                                              maxNewTokens: turns[2].1, sampling: .greedy)
            let a = records[2].generatedTokenIDs, b = again.generatedTokenIDs
            let common = zip(a, b).prefix { $0 == $1 }.count
            log.write(String(format: "restore tokens=%d seconds=%.2f prompt-match=%@ same-prefix=%d of %d/%d identical=%@",
                             firstTwo.count, restoreSeconds,
                             "\(again.promptTokenIDs == records[2].promptTokenIDs)", common, a.count, b.count,
                             "\(a == b)"))
            log.write("restored text \(text(b + again.boundaryTokenIDs))")
        }.value
        log.write("chat-done peak=\(Mem.peak()) thermal=\(DeviceState.thermal())")
    }

    static func fill(context: MetalContext, mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "fill", mirror: mirror)
        let tokenizer = try await Qwen4Tokenizer.load(
            from: Qwen4Tokenizer.tokenizerFolder(forModelDirectory: modelDirectory))
        let engine = try load(context: context, log: log)
        log.write("thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery())"
            + " low-power=\(DeviceState.lowPower()) max-context=\(engine.maxContext)")
        log.write("mem \(Mem.line())")
        try await Task.detached(priority: .userInitiated) {
            let conversation = Qwen4Conversation(engine: engine, tokenizer: tokenizer)
            // The app's Qwen4 defaults (`AppModelSettingsProfile.qwen4`).
            let sampling = Qwen4Engine.Sampling(temperature: 0.7, topP: 0.80, topK: 20, seed: 1)
            // Run 1 (700, 700, 400) filled 1,911 tokens in three turns and
            // the fourth was refused, so nothing decoded near the cap. The
            // last turn here starts near 1,250 and runs into it.
            let turns: [(String, Int)] = [
                ("Explain in detail how a household refrigerator keeps food cold. Cover the "
                    + "refrigerant cycle, the compressor, the condenser and the evaporator.", 600),
                ("Now explain how a heat pump that heats a house differs from that, in as much detail.", 500),
                ("Going back to the very start of our chat: what was the first thing I asked you, "
                    + "and which four parts did I ask you to cover? After answering that, write "
                    + "as long an essay as you can on the history of refrigeration.", 1024),
            ]
            let followUps = Array(repeating: ("Go on.", 1024), count: 8)
            var records: [Qwen4Conversation.Turn] = []
            func text(_ ids: [Int32]) -> String {
                tokenizer.decode(ids, skipSpecialTokens: false).debugDescription
            }
            var refused: String?
            for (i, (message, maxNew)) in (turns + followUps).enumerated() {
                do {
                    let turn = try conversation.send(message, enableThinking: false,
                                                     maxNewTokens: maxNew, sampling: sampling)
                    records.append(turn)
                    log.write(String(format: "turn %d reason=%@ prompt=%d generated=%d kv=%d replay=%@"
                                     + " prefill_s=%.2f decode_s=%.2f tok_s=%.3f",
                                     i, "\(turn.reason)", turn.promptTokenIDs.count, turn.completionTokens,
                                     turn.kvTokens, "\(turn.boundaryNeedsReplay)", turn.prefillSeconds,
                                     turn.decodeSeconds,
                                     turn.decodeSeconds > 0 ? Double(turn.completionTokens) / turn.decodeSeconds : 0))
                    log.write("turn \(i) text \(text(turn.generatedTokenIDs + turn.boundaryTokenIDs))")
                    log.write("mem turn=\(i) \(Mem.line())")
                } catch let error as Qwen4ConversationError {
                    refused = "\(error)"
                    log.write("turn \(i) refused \(error) kv=\(conversation.kvTokenCount)"
                        + " stale=\(conversation.stale)")
                    break
                }
            }
            log.write("fill refused=\(refused != nil) turns=\(records.count) kv=\(conversation.kvTokenCount)")
            let recorded = records.flatMap { $0.promptTokenIDs + $0.generatedTokenIDs }
            log.write("lineage-match=\(recorded == conversation.kvTokenIDs) recorded=\(recorded.count)")

            // Reopened from the record, as the app replays a stored chat. The
            // conversation refuses a lineage without room for a turn, which is
            // what the app's history row reports before it gets here.
            guard let last = records.last else { return }
            conversation.reset()
            let r0 = DispatchTime.now().uptimeNanoseconds
            do {
                try conversation.restore(tokenIDs: recorded, boundaryTokenIDs: last.boundaryTokenIDs,
                                         boundaryNeedsReplay: last.boundaryNeedsReplay)
                log.write(String(format: "restore tokens=%d seconds=%.2f kv=%d", recorded.count,
                                 Double(DispatchTime.now().uptimeNanoseconds - r0) / 1e9,
                                 conversation.kvTokenCount))
                do {
                    let turn = try conversation.send("Go on.", enableThinking: false, maxNewTokens: 64,
                                                     sampling: sampling)
                    log.write("restored-send accepted generated=\(turn.completionTokens) kv=\(turn.kvTokens)")
                } catch {
                    log.write("restored-send refused \(error)")
                }
            } catch {
                log.write("restore refused \(error)")
            }
        }.value
        log.write("mem end \(Mem.line())")
        log.write("fill-done peak=\(Mem.peak()) thermal=\(DeviceState.thermal())")
    }

    static func generate(context: MetalContext, mirror: @escaping @Sendable (String) -> Void) async throws {
        let log = Log(mode: "generate", mirror: mirror)
        let tokenizer = try await Qwen4Tokenizer.load(
            from: Qwen4Tokenizer.tokenizerFolder(forModelDirectory: modelDirectory))
        let thinking = LaunchArguments.all.contains("--qwen4-thinking")
        let messages: [Qwen4ChatMessage]
        let caseID = value(after: "--case")
        if let caseID {
            // A frozen `real-generation-v1` case, logged with its SHA-256.
            let loaded = try PromptCase.load(caseID)
            messages = try loaded.messages.map { m in
                guard let role = Qwen4ChatMessage.Role(rawValue: m.role.rawValue) else {
                    throw HarnessError.badPromptCase("role \(m.role) in \(caseID).json")
                }
                return Qwen4ChatMessage(role: role, content: m.content)
            }
            log.write("case=\(caseID) sha256=\(loaded.sha256)")
        } else {
            messages = [.user(value(after: "--qwen4-text")
                ?? "Explain in three short paragraphs why the sky is blue.")]
        }
        // The protocol's 1024 new tokens for a case; 256 for a free prompt.
        let maxNew = Int(value(after: "--max-new") ?? "") ?? (caseID == nil ? 256 : 1024)
        var prompt = try tokenizer.encodeChat(messages, enableThinking: thinking)
        if let file = value(after: "--qwen4-prompt-ids") {
            // Raw token ids, no chat format: a context of a chosen length for
            // profiling. The file's `ids`, repeated to `--qwen4-prompt-length`.
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            guard !file.contains("/"),
                  let root = try JSONSerialization.jsonObject(with: Data(contentsOf: docs.appendingPathComponent(file)))
                    as? [String: Any],
                  let ids = (root["ids"] as? [NSNumber])?.map({ Int32(truncating: $0) }), !ids.isEmpty else {
                throw HarnessError.badSetting("--qwen4-prompt-ids \(file)")
            }
            let length = Int(value(after: "--qwen4-prompt-length") ?? "") ?? ids.count
            prompt = (0..<length).map { ids[$0 % ids.count] }
            log.write("prompt-ids file=\(file) length=\(length)")
        }
        log.write("prompt tokens=\(prompt.count) thinking=\(thinking) max-new=\(maxNew)"
            + " thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery()) low-power=\(DeviceState.lowPower())")
        let engine = try load(context: context, log: log)
        let profiling = LaunchArguments.all.contains("--qwen4-gpu-profile")
        engine.gpuProfiling = profiling
        engine.sparseAttention = !LaunchArguments.all.contains("--qwen4-dense")
        engine.groupedDecodeAttention = !LaunchArguments.all.contains("--qwen4-ungrouped-attention")
        log.write("sparse-attention=\(engine.sparseAttention)"
            + " grouped-decode-attention=\(engine.groupedDecodeAttention)")
        engine.overlapPrefillReads = !LaunchArguments.all.contains("--qwen4-no-overlap")
        log.write("prefill-overlap=\(engine.overlapPrefillReads)")
        // The app's default (`Qwen4Engine.defaultGPUKeepAlive`) unless a flag says otherwise.
        if LaunchArguments.all.contains("--qwen4-keepalive-thermal") {
            engine.gpuKeepAliveMode = .thermal
        } else if LaunchArguments.all.contains("--qwen4-keepalive") {
            engine.gpuKeepAliveMode = .on
        } else if LaunchArguments.all.contains("--qwen4-no-keepalive") {
            engine.gpuKeepAliveMode = .off
        }
        log.write("gpu-keepalive=\(engine.gpuKeepAliveMode.rawValue)")
        engine.earlyExpertReadsPerLayer = Int(value(after: "--qwen4-early-read") ?? "")
            ?? Qwen4Engine.defaultEarlyReadsPerLayer
        log.write("early-read per-layer=\(engine.earlyExpertReadsPerLayer)")
        if value(after: "--qwen4-early-guess") == "router" {
            try engine.setNextLayerGuess(fileURL: nil)
        } else if let guess = value(after: "--qwen4-early-guess") {
            let docs = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: false)
            try engine.setNextLayerGuess(fileURL: docs.appendingPathComponent(guess))
        }
        log.write("early-guess=\(engine.nextLayerGuessDescription)")
        try engine.setExpertSkip(value(after: "--qwen4-expert-skip"))
        log.write("expert-skip=\(engine.expertSkipPolicy ?? "off")")
        let warmArg = value(after: "--qwen4-warm") ?? Qwen4Engine.defaultWarmup.rawValue
        guard let warm = Qwen4Engine.WeightWarmup(rawValue: warmArg) else {
            throw HarnessError.badSetting("--qwen4-warm \(warmArg)")
        }
        let w0 = Date()
        let warmed = try await Task.detached(priority: .userInitiated) {
            try engine.warmResidentWeights(warm)
        }.value
        log.write("warm mode=\(warm.rawValue) bytes=\(warmed) seconds=\(String(format: "%.2f", Date().timeIntervalSince(w0)))")
        log.write("mem \(Mem.line())")
        // One generation of the prompt with its footer lines. `onToken` runs
        // after every token; returning false stops the pass there.
        func runPass(_ onToken: @escaping @Sendable () -> Bool) async throws {
            let stats = try await Task.detached(priority: .userInitiated) { () -> Qwen4Engine.Stats in
                var detok = Qwen4Detokenizer(tokenizer: tokenizer, skipSpecialTokens: false)
                var pending = ""
                var produced = 0
                let s = try engine.generate(prompt: prompt, maxNew: maxNew) { id in
                    produced += 1
                    if produced % 128 == 0 { log.write("mem tokens=\(produced) \(Mem.line())") }
                    pending += detok.push(id)
                    if pending.contains("\n") || pending.count > 80 {
                        log.write("text \(pending.debugDescription)")
                        pending = ""
                    }
                    return onToken()
                }
                pending += detok.flush()
                if !pending.isEmpty { log.write("text \(pending.debugDescription)") }
                return s
            }.value
            log.write(String(format: "done prompt=%d prefill_s=%.2f generated=%d decode_s=%.2f tok_s=%.3f io_s=%.2f cb1wait_s=%.2f hit=%.4f",
                             stats.promptTokens, stats.prefillSeconds, stats.generatedTokens, stats.decodeSeconds,
                             stats.decodeTokensPerSecond, stats.ioSeconds, stats.cb1WaitSeconds, stats.hitRate)
                + " peak=\(Mem.peak()) thermal=\(DeviceState.thermal())")
            log.write("mem end \(Mem.line())")
            log.write(String(format: "prefill io_s=%.2f gpu_wait_s=%.2f experts=%d missed=%d",
                             stats.prefillIOSeconds, stats.prefillGPUWaitSeconds,
                             stats.prefillExpertsRequested, stats.prefillExpertsMissed))
            log.write(String(format: "expert-io decode_bytes_per_token_mib=%.2f prefill_mib=%.1f early_reads=%llu used=%llu precision=%.3f",
                             stats.bytesPerToken / 1_048_576, Double(stats.prefillBytesRead) / 1_048_576,
                             stats.earlyReads, stats.earlyReadsUsed,
                             stats.earlyReads > 0 ? Double(stats.earlyReadsUsed) / Double(stats.earlyReads) : 0))
            log.write(String(format: "storage reads=%llu read_s=%.2f busy_s=%.2f busy_share=%.3f mean_read_ms=%.3f",
                             stats.reads, stats.readSeconds, stats.storageBusySeconds,
                             stats.decodeSeconds > 0 ? stats.storageBusySeconds / stats.decodeSeconds : 0,
                             stats.reads > 0 ? stats.readSeconds * 1000 / Double(stats.reads) : 0))
            if let skip = engine.expertSkipSummary { log.write("expert-skip \(skip)") }
            log.write("gpu-keepalive windows=\(stats.keepAliveWindows) links=\(stats.keepAliveLinks) last_ran_out=\(stats.keepAliveLastRanOut) gated_tokens=\(stats.keepAliveGatedTokens)")
            if profiling {
                func lines(_ phase: String, _ entries: [Qwen4GPUProfile.Entry], per: Int) {
                    let total = entries.reduce(0) { $0 + $1.seconds }
                    log.write(String(format: "[gpu-time %@ profiled] total_s=%.3f per_forward_ms=%.2f",
                                     phase, total, total * 1000 / Double(max(per, 1))))
                    for e in entries {
                        log.write(String(format: "  %@ %@ s=%.3f ms_per_forward=%.3f buffers=%d",
                                         phase, e.label, e.seconds, e.seconds * 1000 / Double(max(per, 1)), e.count))
                    }
                }
                lines("prefill", engine.prefillGPUProfile, per: 1)
                lines("decode", engine.decodeGPUProfile, per: stats.generatedTokens)
            }
        }
        if let arms = value(after: "--qwen4-drain") {
            try await drain(arms: arms, engine: engine, log: log, runPass: runPass)
            return
        }
        if let arms = value(after: "--qwen4-sustain") {
            try await sustain(arms: arms, engine: engine, log: log, runPass: runPass)
            return
        }
        let passes = max(1, Int(value(after: "--qwen4-repeat") ?? "") ?? 1)
        for pass in 0..<passes {
            if passes > 1 { log.write("pass \(pass + 1) of \(passes)") }
            try await runPass { true }
        }
    }

    /// What the drain test is doing, shared between the generating thread
    /// and the main-actor battery poll.
    final class DrainBox: @unchecked Sendable {
        private let lock = NSLock()
        private var level = -1
        private var isUnplugged = false
        private var block = "-"
        private var active = false
        private var drops = 0
        private var tokens = 0

        var unplugged: Bool { lock.withLock { isUnplugged } }
        var batteryLevel: Int { lock.withLock { level } }

        /// Records a poll. Returns a log line when the level or the plug changed.
        func observe(level newLevel: Int, unplugged newUnplugged: Bool) -> String? {
            lock.withLock {
                guard newLevel != level || newUnplugged != isUnplugged else { return nil }
                if active, level >= 0, newLevel < level, newUnplugged { drops += 1 }
                level = newLevel
                isUnplugged = newUnplugged
                return "battery level=\(level)% unplugged=\(isUnplugged) block=\(block)"
                    + " drops=\(drops) block_tokens=\(tokens)"
            }
        }

        func start(block name: String) {
            lock.withLock { block = name; active = true; drops = 0; tokens = 0 }
        }

        func stop() { lock.withLock { active = false } }

        func token() { lock.withLock { tokens += 1 } }

        /// The block ends at the drop that completes `steps` whole steps after its first.
        func done(steps: Int) -> Bool { lock.withLock { drops >= steps + 1 } }
    }

    /// The keep-alive mode of a test arm: A off, B on, C thermal.
    static func keepAliveArm(_ arm: String) -> Qwen4GPUKeepAlive? {
        ["A": .off, "B": .on, "C": .thermal][arm]
    }

    /// `--qwen4-sustain A,C,C,A`: sustained speed from a cool start. Before
    /// each block, waits until the phone is `nominal` (at most 60 minutes),
    /// then runs the prompt `--qwen4-sustain-passes` times back to back
    /// (default 10) in the block's keep-alive mode (`keepAliveArm`). Logs
    /// every thermal change with the block and pass.
    static func sustain(arms spec: String, engine: Qwen4Engine, log: Log,
                        runPass: (@escaping @Sendable () -> Bool) async throws -> Void) async throws {
        let arms = spec.split(separator: ",").map(String.init)
        guard !arms.isEmpty, arms.allSatisfy({ keepAliveArm($0) != nil }) else {
            throw HarnessError.badSetting("--qwen4-sustain \(spec)")
        }
        let passes = max(1, Int(value(after: "--qwen4-sustain-passes") ?? "") ?? 10)
        log.write("sustain arms=\(spec) passes=\(passes) battery=\(DeviceState.battery())"
            + " low-power=\(DeviceState.lowPower()) thermal=\(DeviceState.thermal())")
        final class Where: @unchecked Sendable {
            let lock = NSLock()
            var text = "block=- pass=0"
        }
        let at = Where()
        let watcher = Task.detached {
            var last = ""
            while !Task.isCancelled {
                let now = DeviceState.thermal()
                if now != last {
                    last = now
                    log.write("thermal state=\(now) " + at.lock.withLock { at.text })
                }
                try? await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
        defer { watcher.cancel() }
        for (i, arm) in arms.enumerated() {
            let name = "\(arm)\(arms[...i].filter { $0 == arm }.count)"
            let w0 = Date()
            at.lock.withLock { at.text = "block=\(name) pass=0 (cooling)" }
            while ProcessInfo.processInfo.thermalState != .nominal && Date().timeIntervalSince(w0) < 3600 {
                try await Task.sleep(nanoseconds: 15_000_000_000)
            }
            engine.gpuKeepAliveMode = keepAliveArm(arm)!
            log.write("sustain block=\(name) gpu-keepalive=\(engine.gpuKeepAliveMode.rawValue)"
                + " waited_s=\(Int(Date().timeIntervalSince(w0))) thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery())")
            let b0 = Date()
            for pass in 1...passes {
                at.lock.withLock { at.text = "block=\(name) pass=\(pass)" }
                log.write("pass \(pass) block=\(name)")
                try await runPass { true }
            }
            log.write("sustain block=\(name) done seconds=\(String(format: "%.1f", Date().timeIntervalSince(b0))) thermal=\(DeviceState.thermal())")
        }
        log.write("sustain done")
    }

    /// `--qwen4-drain A,B,B,A`: energy per token from the battery level,
    /// which iOS reports in 5% steps. Waits until the phone is unplugged,
    /// then runs the prompt back to back in each arm (A: keep-alive off,
    /// B: on, C: thermal) until the level has dropped `--qwen4-drain-steps` + 1 times
    /// (default 2 + 1), with `--qwen4-drain-cooldown` seconds between arms
    /// (default 300). The level is polled every 5 s and logged with the
    /// block's generated-token count, so the time and tokens between a
    /// block's first and last drop are whole 5% steps of the battery.
    /// Holds the screen at half brightness. Stops at 20%, when plugged in,
    /// or after 75 minutes in one block.
    static func drain(arms spec: String, engine: Qwen4Engine, log: Log,
                      runPass: (@escaping @Sendable () -> Bool) async throws -> Void) async throws {
        let arms = spec.split(separator: ",").map(String.init)
        guard !arms.isEmpty, arms.allSatisfy({ keepAliveArm($0) != nil }) else {
            throw HarnessError.badSetting("--qwen4-drain \(spec)")
        }
        let steps = max(1, Int(value(after: "--qwen4-drain-steps") ?? "") ?? 2)
        let cooldown = max(0, Int(value(after: "--qwen4-drain-cooldown") ?? "") ?? 300)
        let floor = 20
        let maxBlockSeconds = 75.0 * 60
        // Sets the screen to half brightness and reads back what took, a
        // second later: a set made during launch did not hold.
        func holdBrightness() async throws -> String {
            await MainActor.run {
                UIDevice.current.isBatteryMonitoringEnabled = true
                UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.screen }.first?.brightness = 0.5
            }
            try await Task.sleep(nanoseconds: 1_000_000_000)
            let now = await MainActor.run {
                UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.screen }.first?.brightness ?? -1
            }
            return String(format: "%.2f", Double(now))
        }
        log.write("drain arms=\(spec) steps=\(steps) cooldown_s=\(cooldown) brightness=\(try await holdBrightness())"
            + " low-power=\(DeviceState.lowPower()) battery=\(DeviceState.battery()) thermal=\(DeviceState.thermal())")
        let box = DrainBox()
        let watcher = Task { @MainActor in
            while !Task.isCancelled {
                let level = Int((UIDevice.current.batteryLevel * 100).rounded())
                if let line = box.observe(level: level, unplugged: UIDevice.current.batteryState == .unplugged) {
                    log.write(line + " thermal=\(DeviceState.thermal()) low-power=\(DeviceState.lowPower())")
                }
                try? await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
        defer { watcher.cancel() }
        try await Task.sleep(nanoseconds: 1_000_000_000)
        if !box.unplugged { log.write("drain waiting for the phone to be unplugged") }
        while !box.unplugged { try await Task.sleep(nanoseconds: 5_000_000_000) }
        log.write("drain unplugged battery=\(DeviceState.battery())")
        for (i, arm) in arms.enumerated() {
            if i > 0 {
                log.write("drain cooldown \(cooldown) s")
                try await Task.sleep(nanoseconds: UInt64(cooldown) * 1_000_000_000)
            }
            engine.gpuKeepAliveMode = keepAliveArm(arm)!
            let name = "\(arm)\(arms[...i].filter { $0 == arm }.count)"
            box.start(block: name)
            let t0 = Date()
            log.write("drain block=\(name) gpu-keepalive=\(engine.gpuKeepAliveMode.rawValue) brightness=\(try await holdBrightness()) battery=\(DeviceState.battery()) thermal=\(DeviceState.thermal())")
            var pass = 0
            while !box.done(steps: steps) {
                guard box.unplugged else { log.write("drain stopped: plugged in"); return }
                guard box.batteryLevel > floor else { log.write("drain stopped: battery at \(floor)%"); return }
                guard Date().timeIntervalSince(t0) < maxBlockSeconds else {
                    log.write("drain stopped: block \(name) ran 75 minutes"); return
                }
                pass += 1
                log.write("pass \(pass) block=\(name)")
                try await runPass {
                    box.token()
                    return !box.done(steps: steps) && box.unplugged
                }
            }
            box.stop()
            log.write("drain block=\(name) done seconds=\(Int(Date().timeIntervalSince(t0))) battery=\(DeviceState.battery()) thermal=\(DeviceState.thermal())")
        }
        log.write("drain done battery=\(DeviceState.battery())")
    }
}

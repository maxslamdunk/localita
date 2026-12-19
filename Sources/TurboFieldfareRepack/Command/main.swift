import Foundation
import TurboFieldfareRepackCore

private let sourceList = SupportedModelSource.all.map(\.key).joined(separator: ", ")

private let usage = """
Usage:
  TurboFieldfareRepack --output <model.gturbo> [--source <name>]
                       [--overwrite] [--resume]
  TurboFieldfareRepack --discard-partial --output <model.gturbo>
  TurboFieldfareRepack --verify-install --input-gturbo <model.gturbo>
  TurboFieldfareRepack --check-source <owner/name>[@<revision>]
  TurboFieldfareRepack --vision-output <model.vision.gturbo>
                       --text-model <model.gturbo> [--overwrite] [--resume]
  TurboFieldfareRepack --verify-vision-install
                       --vision-output <model.vision.gturbo>
                       --text-model <model.gturbo>
  TurboFieldfareRepack --activate-vision-install
                       --vision-output <model.vision.gturbo>
                       --text-model <model.gturbo>
  TurboFieldfareRepack --remove-vision-install
                       --vision-output <model.vision.gturbo>
  TurboFieldfareRepack --discard-partial
                       --vision-output <model.vision.gturbo>
  TurboFieldfareRepack --qwen4-iq-experts <qwen4.gturbo> [--iq-layers <n,n,...>]
  TurboFieldfareRepack --qwen4-ista <qwen4.gturbo> [--ista-files <file,file,...>]
  TurboFieldfareRepack --help

The installer streams a supported Gemma 4 checkpoint from Hugging Face and
repackages it without materializing the source checkpoint on disk. --source
picks the checkpoint: \(sourceList). The default is gemma4. Set HF_TOKEN
only if Hugging Face requests authentication. A cancelled or interrupted
download can be continued with --resume or removed with --discard-partial.

--check-source reads a Hugging Face repository's config and weight headers
(a few MB) and says whether this runtime can install it, as the app's Add
Model does: a Gemma 4 26B-A4B checkpoint laid out exactly as the reference.

--qwen4-iq-experts installs ISTA's IQ3_XXS routed experts into an installed
Qwen4 model's packed_experts_iq/, streamed by range from a pinned GGUF and
checked against pinned SHA-256s (11.36 GiB). --iq-layers writes only those
layers into the partial folder and stops there: a check against the real
source without the whole download.

--qwen4-ista installs Qwen4 as a .gturbo 2.0 from ISTA's GGUF (both splits,
by range, every file checked against its pinned SHA-256), fresh or over a 1.x
install, which it replaces once the new one is complete. --ista-files writes
only those weight files (model_weights.bin, token_embd.bin, ngram.bin) and
resident_index.json into the partial folder and stops there.

The optional image companion pack installs beside an existing text model and
is bound to it. Without the pack the text runtime is unchanged; image input is
simply unavailable.
"""

private struct Arguments {
    var output: String?
    var source: SupportedModel?
    var overwrite = false
    var resume = false
    var discardPartial = false
    var verifyInstall = false
    var inputGTurbo: String?
    var visionOutput: String?
    var textModel: String?
    var verifyVisionInstall = false
    var activateVisionInstall = false
    var removeVisionInstall = false
    var checkSource: String?
    var qwen4IQExperts: String?
    var iqLayers: [Int]?
    var qwen4ISTA: String?
    var istaFiles: [String]?

    static func parse(_ values: [String]) throws -> Arguments {
        var parsed = Arguments()
        var index = 1
        while index < values.count {
            let flag = values[index]
            switch flag {
            case "--help":
                throw ParseError.help
            case "--overwrite":
                parsed.overwrite = true
                index += 1
            case "--resume":
                parsed.resume = true
                index += 1
            case "--discard-partial":
                parsed.discardPartial = true
                index += 1
            case "--verify-install":
                parsed.verifyInstall = true
                index += 1
            case "--verify-vision-install":
                parsed.verifyVisionInstall = true
                index += 1
            case "--activate-vision-install":
                parsed.activateVisionInstall = true
                index += 1
            case "--remove-vision-install":
                parsed.removeVisionInstall = true
                index += 1
            case "--check-source":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                parsed.checkSource = values[index + 1]
                index += 2
                guard values.count == 3 else {
                    throw ParseError.invalidMode("--check-source takes no other arguments")
                }
                return parsed
            case "--vision-output":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                parsed.visionOutput = values[index + 1]
                index += 2
            case "--qwen4-iq-experts":
                guard index + 1 < values.count else { throw ParseError.missingValue(flag) }
                parsed.qwen4IQExperts = values[index + 1]
                index += 2
            case "--qwen4-ista":
                guard index + 1 < values.count else { throw ParseError.missingValue(flag) }
                parsed.qwen4ISTA = values[index + 1]
                index += 2
            case "--ista-files":
                guard index + 1 < values.count else { throw ParseError.missingValue(flag) }
                let files = values[index + 1].split(separator: ",").map(String.init)
                guard !files.isEmpty else { throw ParseError.invalidMode("--ista-files takes file,file,...") }
                parsed.istaFiles = files
                index += 2
            case "--iq-layers":
                guard index + 1 < values.count else { throw ParseError.missingValue(flag) }
                let layers = values[index + 1].split(separator: ",").compactMap { Int($0) }
                guard !layers.isEmpty else { throw ParseError.invalidMode("--iq-layers takes n,n,...") }
                parsed.iqLayers = layers
                index += 2
            case "--source":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                guard let model = SupportedModelSource.model(key: values[index + 1]) else {
                    throw ParseError.invalidMode(
                        "unknown source \(values[index + 1]); expected one of \(sourceList)")
                }
                parsed.source = model
                index += 2
            case "--text-model":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                parsed.textModel = values[index + 1]
                index += 2
            case "--output", "--input-gturbo":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                if flag == "--output" {
                    parsed.output = values[index + 1]
                } else {
                    parsed.inputGTurbo = values[index + 1]
                }
                index += 2
            default:
                throw ParseError.unknown(flag)
            }
        }

        if parsed.qwen4ISTA != nil || parsed.istaFiles != nil {
            guard parsed.qwen4ISTA != nil else { throw ParseError.missingRequired("--qwen4-ista") }
            return parsed
        }
        if parsed.qwen4IQExperts != nil || parsed.iqLayers != nil {
            guard parsed.qwen4IQExperts != nil else { throw ParseError.missingRequired("--qwen4-iq-experts") }
            return parsed
        }

        let visionModes = [parsed.verifyVisionInstall,
                           parsed.activateVisionInstall,
                           parsed.removeVisionInstall].filter { $0 }.count
        guard visionModes <= 1 else {
            throw ParseError.invalidMode("vision install modes are mutually exclusive")
        }
        if visionModes == 1 || parsed.visionOutput != nil {
            guard parsed.visionOutput != nil else {
                throw ParseError.missingRequired("--vision-output")
            }
            guard parsed.output == nil, parsed.inputGTurbo == nil,
                  parsed.source == nil, !parsed.verifyInstall else {
                throw ParseError.invalidMode(
                    "vision install operations do not accept text install arguments")
            }
            // Discard runs first below, so accepting it alongside another mode
            // would silently perform the discard and exit 0 without ever doing
            // what was asked.
            guard !(parsed.discardPartial && visionModes == 1) else {
                throw ParseError.invalidMode(
                    "--discard-partial is mutually exclusive with the other vision "
                        + "install operations")
            }
            if parsed.removeVisionInstall || parsed.discardPartial {
                guard parsed.textModel == nil, !parsed.overwrite, !parsed.resume else {
                    throw ParseError.invalidMode(
                        "this vision operation only accepts --vision-output")
                }
            } else if parsed.verifyVisionInstall || parsed.activateVisionInstall {
                guard parsed.textModel != nil else {
                    throw ParseError.missingRequired("--text-model")
                }
                // Neither reads a download, so a transfer flag here is a
                // request this mode cannot honour rather than a no-op.
                guard !parsed.overwrite, !parsed.resume else {
                    throw ParseError.invalidMode(
                        "this vision operation only accepts --vision-output and "
                            + "--text-model")
                }
            } else {
                guard parsed.textModel != nil else {
                    throw ParseError.missingRequired("--text-model")
                }
            }
            return parsed
        }
        guard parsed.textModel == nil else {
            throw ParseError.invalidMode("--text-model requires --vision-output")
        }
        guard parsed.source == nil || (!parsed.discardPartial && !parsed.verifyInstall) else {
            throw ParseError.invalidMode("--source applies only to a text install")
        }
        guard !(parsed.resume && parsed.discardPartial) else {
            throw ParseError.invalidMode("--resume and --discard-partial are mutually exclusive")
        }
        if parsed.discardPartial {
            guard parsed.output != nil else {
                throw ParseError.missingRequired("--output")
            }
            guard parsed.inputGTurbo == nil, !parsed.overwrite, !parsed.verifyInstall else {
                throw ParseError.invalidMode("--discard-partial only accepts --output")
            }
            return parsed
        }
        if parsed.verifyInstall {
            guard parsed.inputGTurbo != nil else {
                throw ParseError.missingRequired("--input-gturbo")
            }
            guard parsed.output == nil, !parsed.overwrite, !parsed.resume else {
                throw ParseError.invalidMode("verification accepts only --input-gturbo")
            }
        } else {
            guard parsed.output != nil else {
                throw ParseError.missingRequired("--output")
            }
            guard parsed.inputGTurbo == nil else {
                throw ParseError.invalidMode("--input-gturbo requires --verify-install")
            }
        }
        return parsed
    }
}

private enum ParseError: Error, CustomStringConvertible {
    case help
    case unknown(String)
    case missingValue(String)
    case missingRequired(String)
    case invalidMode(String)

    var description: String {
        switch self {
        case .help: return "help"
        case .unknown(let flag): return "unknown argument: \(flag)"
        case .missingValue(let flag): return "missing value for \(flag)"
        case .missingRequired(let flag): return "missing required argument: \(flag)"
        case .invalidMode(let message): return message
        }
    }
}

private func printError(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func runVisionInstall(_ arguments: Arguments) async -> Int32? {
    guard let visionOutput = arguments.visionOutput else { return nil }

    if arguments.discardPartial {
        do {
            try RemoteVisionPackInstaller.discardPartial(outputDirectory: visionOutput)
            print("Discarded saved image-pack download for \(visionOutput)")
            return 0
        } catch {
            printError("discard failed: \(error)")
            return 1
        }
    }

    if arguments.removeVisionInstall {
        do {
            try RemoteVisionPackInstaller.removeInstalled(outputDirectory: visionOutput)
            print("Removed image pack \(visionOutput)")
            return 0
        } catch {
            printError("remove-vision-install failed: \(error)")
            return 1
        }
    }

    guard let textModel = arguments.textModel else { return 2 }

    if arguments.verifyVisionInstall {
        do {
            let verification = try VisionPackVerifier.verify(
                directory: URL(fileURLWithPath: visionOutput, isDirectory: true),
                installedDirectory: URL(fileURLWithPath: visionOutput, isDirectory: true),
                textModelDirectory: URL(fileURLWithPath: textModel, isDirectory: true),
                verifyWeights: true)
            print("Verified image pack \(visionOutput)")
            print("Bound to text model \(textModel)")
            print("Text manifest sha256 \(verification.compatibleTextManifestSha256)")
            return 0
        } catch {
            printError("verify-vision-install failed: \(error)")
            return 1
        }
    }

    if arguments.activateVisionInstall {
        do {
            try RemoteVisionPackInstaller.activatePrepared(
                outputDirectory: visionOutput,
                textModelDirectory: textModel,
                repoID: SupportedModelSource.repoID,
                requestedRevision: SupportedModelSource.revision)
            print("Activated image pack \(visionOutput)")
            return 0
        } catch {
            printError("activate-vision-install failed: \(error)")
            return 1
        }
    }

    let options = RemoteVisionPackInstallOptions(
        repoID: SupportedModelSource.repoID,
        revision: SupportedModelSource.revision,
        textModelDirectory: textModel,
        outputDirectory: visionOutput,
        token: ProcessInfo.processInfo.environment["HF_TOKEN"],
        overwrite: arguments.overwrite,
        resume: arguments.resume)
    do {
        let progress = InstallProgressReporter()
        try await RemoteVisionPackInstaller(options: options).run(
            progress: { progress($0) })
        print("Installed image pack \(visionOutput)")
        print("Text model: \(textModel)")
        return 0
    } catch {
        printError("vision install failed: \(error)")
        return 1
    }
}

private func runQwen4IQExperts(modelDirectory: String, layers: [Int]?) async -> Int32 {
    do {
        let started = Date()
        let progress = InstallProgressReporter()
        let result = try await Qwen4IQExpertInstall.run(
            modelDirectory: modelDirectory, layers: layers,
            token: ProcessInfo.processInfo.environment["HF_TOKEN"],
            progress: { progress($0) })
        let seconds = Date().timeIntervalSince(started)
        print("IQ experts: \(result.layersWritten) layers written, \(result.layersReused) kept, "
              + "\(result.bytesDownloaded) bytes, \(String(format: "%.1f", seconds)) s"
              + (result.layersWritten > 0 ? "; each written layer matched its pinned SHA-256" : ""))
        print(result.directory.map { "Installed \($0)" } ?? "Partial folder kept; the set is not finished")
        return 0
    } catch {
        printError("IQ experts install failed: \(error)")
        return 1
    }
}

private func runQwen4ISTA(modelDirectory: String, files: [String]?) async -> Int32 {
    do {
        let started = Date()
        let progress = InstallProgressReporter()
        let result = try await Qwen4ISTAInstall.run(
            modelDirectory: modelDirectory, onlyOutputs: files,
            token: ProcessInfo.processInfo.environment["HF_TOKEN"],
            progress: { progress($0) })
        let seconds = Date().timeIntervalSince(started)
        print("Qwen4 2.0: wrote \(result.outputsWritten.joined(separator: ", ")), \(result.bytesDownloaded) bytes, "
              + "\(String(format: "%.1f", seconds)) s"
              + (result.outputsWritten.isEmpty ? "" : "; each matched its pinned SHA-256"))
        print(result.directory.map { "Installed \($0)" + (result.upgraded ? ", replacing a 1.x install" : "") }
              ?? "Partial folder kept; the install is not finished")
        return 0
    } catch {
        printError("Qwen4 2.0 install failed: \(error)")
        return 1
    }
}

private func checkSource(_ value: String) async -> Int32 {
    let parts = value.split(separator: "@", maxSplits: 1).map(String.init)
    do {
        let check = try await RemoteModelInspector.check(
            repoID: parts[0],
            revision: parts.count > 1 ? parts[1] : "main",
            token: ProcessInfo.processInfo.environment["HF_TOKEN"])
        switch check {
        case .compatible(let model):
            print("compatible: \(model.repoID)")
            print("commit: \(model.resolvedCommit)")
            print("index sha256: \(model.sourceIndexSHA256)")
            print("download bytes: \(model.approximateDownloadBytes)")
            print("installed bytes: \(model.installedBytes)")
            print("vision tower: \(model.hasVisionTower)")
            return 0
        case .incompatible(let reason, let layout):
            print("incompatible: \(reason)")
            if let layout { print("layout sha256: \(layout)") }
            return 3
        }
    } catch {
        printError("check failed: \(error)")
        return 1
    }
}

private func run(_ values: [String]) async -> Int32 {
    let arguments: Arguments
    do {
        arguments = try Arguments.parse(values)
    } catch ParseError.help {
        print(usage)
        return 0
    } catch {
        printError("error: \(error)\n\n\(usage)")
        return 2
    }

    if let source = arguments.checkSource {
        return await checkSource(source)
    }

    if let model = arguments.qwen4ISTA {
        return await runQwen4ISTA(modelDirectory: model, files: arguments.istaFiles)
    }

    if let model = arguments.qwen4IQExperts {
        return await runQwen4IQExperts(modelDirectory: model, layers: arguments.iqLayers)
    }

    if let code = await runVisionInstall(arguments) {
        return code
    }

    if arguments.discardPartial, let output = arguments.output {
        do {
            try RemoteStreamingRepacker.discardPartial(outputDirectory: output)
            print("Discarded saved download for \(output)")
            return 0
        } catch {
            printError("discard failed: \(error)")
            return 1
        }
    }

    if arguments.verifyInstall, let input = arguments.inputGTurbo {
        do {
            let result = try VerifiedInstallTool.run(
                options: VerifyInstallOptions(inputGTurbo: input))
            print("Verified \(result.fileCount) files (\(result.bytesVerified) bytes)")
            print("Receipt: \(result.receiptPath)")
            return 0
        } catch {
            printError("verification failed: \(error)")
            return 1
        }
    }

    guard let output = arguments.output else { return 2 }
    let source = arguments.source ?? SupportedModelSource.gemma4
    let options = source.installOptions(
        outputDirectory: URL(fileURLWithPath: output),
        overwrite: arguments.overwrite,
        token: ProcessInfo.processInfo.environment["HF_TOKEN"],
        resume: arguments.resume)
    do {
        let progress = InstallProgressReporter()
        let result = try await RemoteStreamingRepacker(options: options).run(
            progress: { progress($0) })
        print("Installed \(source.displayName)")
        print("Source revision: \(result.resolvedCommit)")
        print("Model: \(result.outputDir)")
        return 0
    } catch {
        printError("install failed: \(error)")
        return 1
    }
}

exit(await run(CommandLine.arguments))

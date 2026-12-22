import SwiftUI
import TurboFieldfareAppCore
import TurboFieldfareAppPresentation
import UIKit

/// The conversation, oldest turn first.
///
/// Unlike the Mac's transcript this is not an incremental document. The Mac
/// drives an `NSTextView` that appends and cannot take pairs back, which is why
/// `TranscriptSyncPlanner` exists to tell it what to draw, seal and reset.
/// SwiftUI renders declaratively from `model.transcriptHistory`, so there is no
/// append to plan and the planner has no analogue here — using it would be
/// ceremony around a diff SwiftUI already does. `ResponseBlockSplitter` and
/// `TranscriptScrollFollow` *are* used, because their logic is platform-neutral
/// and re-deriving either would be a second implementation that drifts.
struct ChatTranscriptView: View {
    let model: AppModel
    let blocks: StreamingBlocks
    /// Reasoning's own scan state. Separate from `blocks` because reasoning
    /// streams independently of the answer and is often long enough that
    /// re-parsing it per tick is the same quadratic `StreamingBlocks` exists
    /// to avoid.
    let thinkingBlocks: StreamingBlocks

    @State private var follow = TranscriptScrollFollow()
    /// Only the live turn has reasoning to show, so one is enough.
    @State private var reasoningDisclosure = ReasoningDisclosure()

    private static let bottomAnchor = "transcript.bottom"

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 18) {
                    ForEach(Array(model.transcriptHistory.enumerated()),
                            id: \.element.user.id) { index, pair in
                        // The rule the live conversation draws under the turns
                        // the model can no longer see. A fact about the live
                        // chat only, which is why `transcriptContextBreak` is
                        // nil for a stored copy.
                        if model.transcriptContextBreak == index {
                            contextBreak
                        }
                        // Empty, and not because it was dropped on the way here:
                        // `AppChatTurn` has no reasoning field, so an archived
                        // turn has none to draw. Reasoning is visible for the
                        // newest answer and goes when that answer becomes
                        // history — populating `ConversationRecord.thinking`,
                        // which exists and is unused, is what would change that.
                        turn(prompt: pair.user.text,
                             images: pair.user.images,
                             response: pair.assistant.text,
                             responseSplit: nil,
                             modelName: pair.assistant.modelID.map(
                                model.modelName(forModelID:)),
                             metrics: pair.assistant.metrics)
                    }

                    if model.showsLiveTurn, model.hasOutputTranscript {
                        liveTurn
                    }

                    Color.clear
                        .frame(height: 1)
                        .id(Self.bottomAnchor)
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)
                .padding(.bottom, 8)
            }
            .scrollDismissesKeyboard(.interactively)
            .gesture(KeyboardDismissTap())
            // A new run is pinned to the bottom and held there until the reader
            // takes over. `TranscriptScrollFollow` owns that decision; only the
            // signal differs from the Mac's. The Mac has to infer a reader
            // scroll from geometry — the view moved while the document did not
            // — because AppKit gives it nothing better. iOS reports the gesture
            // directly, which the type explicitly allows ("the reader scrolled
            // in a way the platform reported directly") and which avoids
            // mistaking our own programmatic scroll for the reader's.
            .onScrollPhaseChange { _, phase in
                if phase.isScrolling { follow.end() }
            }
            .onChange(of: model.isTranscriptTurnInFlight) { _, inFlight in
                if inFlight {
                    follow.beginRun()
                    reasoningDisclosure.beginRun()
                    scrollToBottom(proxy)
                }
            }
            .onChange(of: model.outputText) { _, text in
                blocks.update(text)
                if follow.isFollowing { scrollToBottom(proxy) }
            }
            .onChange(of: model.outputResponsePlainText.isEmpty) { _, isEmpty in
                if !isEmpty {
                    reasoningDisclosure.answerStarted(readerIsFollowing: follow.isFollowing)
                }
            }
            // Reasoning can run for many seconds before the first visible token,
            // and during that stretch `outputText` never changes — so without
            // this the view would sit still while grey text grew past the
            // bottom of the screen.
            .onChange(of: model.thinkingText) { _, text in
                thinkingBlocks.update(text)
                if follow.isFollowing { scrollToBottom(proxy) }
            }
            .onChange(of: model.displayedTranscriptID) { _, _ in
                // A different conversation: the split belongs to the old one.
                blocks.reset()
                blocks.update(model.outputText)
                thinkingBlocks.reset()
                thinkingBlocks.update(model.thinkingText)
                reasoningDisclosure.sync(hasAnswer: !model.outputResponsePlainText.isEmpty)
            }
            .onAppear {
                blocks.update(model.outputText)
                thinkingBlocks.update(model.thinkingText)
                reasoningDisclosure.sync(hasAnswer: !model.outputResponsePlainText.isEmpty)
            }
        }
    }

    private func scrollToBottom(_ proxy: ScrollViewProxy) {
        proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
    }

    private var liveTurn: some View {
        turn(prompt: model.outputPromptText,
             images: model.outputImageAttachments,
             response: model.outputResponsePlainText,
             responseSplit: blocks.split,
             streaming: blocks,
             thinking: model.thinkingText,
             thinkingSplit: thinkingBlocks.split,
             thinkingStreaming: thinkingBlocks,
             // The live turn is always the bound model's: switching models
             // ends the live conversation and reopens it as a stored copy.
             modelName: AppModelInstallDescriptor.shortName(
                forModelID: model.answeringModelID),
             metrics: model.outputMetrics,
             // The finalize the Mac does in `closeTail`, which this port was
             // missing entirely. Once nothing more is arriving the trailing
             // block stops being an open block: its math is typeset and its
             // auto-closed tail goes away. Without it the last block of every
             // answer kept its streaming dress permanently, because the
             // splitter never commits a trailing block.
             isTerminal: !model.isTranscriptTurnInFlight)
    }

    @ViewBuilder
    private func turn(prompt: String,
                      images: [ChatImage] = [],
                      response: String,
                      responseSplit: ResponseBlockSplitter.Split?,
                      streaming: StreamingBlocks? = nil,
                      thinking: String = "",
                      thinkingSplit: ResponseBlockSplitter.Split? = nil,
                      thinkingStreaming: StreamingBlocks? = nil,
                      modelName: String? = nil,
                      metrics: AppReplyMetrics? = nil,
                      isTerminal: Bool = true) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            // Above the prompt, on the user's side, in the order attached.
            if !images.isEmpty {
                HStack(spacing: 8) {
                    ForEach(images) { image in
                        ImageThumbnail(image: image, side: 96)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
            }
            if !prompt.isEmpty {
                Text(prompt)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(Color(uiColor: .secondarySystemBackground),
                                in: .rect(cornerRadius: 18))
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }

            // Above the answer, in grey, streaming as it arrives.
            //
            // This was a plain `Text`, on the stated grounds that reasoning is
            // prose with "no fences worth typesetting". That was wrong about
            // the model: it writes headings, lists and equations while it
            // reasons, and a plain `Text` put them on screen as literal `**`
            // and `\[`. It goes through the same splitter and the same
            // renderer as an answer now — the second scan state that argument
            // was avoiding is the price, and it is the same price the answer
            // already pays for the same reason.
            if !thinking.isEmpty {
                reasoning(thinking,
                          split: thinkingSplit,
                          streaming: thinkingStreaming,
                          isTerminal: isTerminal,
                          isStillReasoning: !isTerminal && response.isEmpty)
            }

            Group {
                if let responseSplit {
                    ResponseBlocksView(response: response,
                                       split: responseSplit,
                                       blocks: streaming,
                                       isTerminal: isTerminal)
                } else if !response.isEmpty {
                    // A frozen turn is split once, on the pass that draws it.
                    // Only the live answer is worth keeping resumable scan
                    // state for.
                    ResponseBlocksView(response: response,
                                       split: ResponseBlockSplitter.split(response))
                }
            }
            .environment(\.quotingModel, model)

            // Invisible until the answer is complete, because a half-streamed
            // answer copied now would be missing its end without saying so,
            // but it takes its space from the first word: appearing only at the
            // end, it was hidden behind the composer, or moved the text to
            // make room. A reply stopped while still reasoning has no answer
            // to copy, and still has its figures.
            if !response.isEmpty || (isTerminal && metrics != nil) {
                answerFooter(response: response, modelName: modelName,
                             metrics: metrics, isReserved: !isTerminal)
                    .opacity(isTerminal ? 1 : 0)
                    .allowsHitTesting(isTerminal)
                    .accessibilityHidden(!isTerminal)
            }

            if model.isTranscriptTurnInFlight, response.isEmpty {
                prefillNotice
            }
        }
    }

    /// The copy button, and beside it the model that wrote this answer: a chat
    /// can move between models, so each answer names its own. Under both, the
    /// reply's speed, first-token wait and length. `isReserved` keeps that
    /// line's height while the figures are not known yet.
    private func answerFooter(response: String,
                              modelName: String?,
                              metrics: AppReplyMetrics?,
                              isReserved: Bool) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            if !response.isEmpty {
                HStack(spacing: 2) {
                    CopyResponseButton(markdown: response)
                    if let modelName {
                        Text(modelName)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .accessibilityLabel("Written by \(modelName)")
                            .accessibilityIdentifier(.transcriptAnswerModel)
                    }
                }
            }
            if isReserved || metrics != nil {
                Text(metrics.map(ReplyMetricsFormat.line) ?? " ")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityLabel(metrics.map(ReplyMetricsFormat.spoken) ?? "")
                    .accessibilityIdentifier(.transcriptAnswerMetrics)
            }
        }
    }

    /// Reasoning: the same markdown and LaTeX an answer gets, in grey, behind
    /// a rule that says where it stops, under a header that folds it away.
    /// `ReasoningDisclosure` decides when it is open.
    ///
    /// The grey comes from the renderer rather than a `.foregroundStyle` over
    /// the top, because a typeset equation is a bitmap by the time SwiftUI sees
    /// it — an outside tint would recolour the prose and leave the maths at
    /// full contrast.
    private func reasoning(_ text: String,
                           split: ResponseBlockSplitter.Split?,
                           streaming: StreamingBlocks?,
                           isTerminal: Bool,
                           isStillReasoning: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            reasoningHeader(isStillReasoning: isStillReasoning)
            if reasoningDisclosure.isOpen {
                HStack(alignment: .top, spacing: 10) {
                    Rectangle()
                        .fill(Color(uiColor: .separator))
                        .frame(width: 2)
                    ResponseBlocksView(response: text,
                                       split: split ?? ResponseBlockSplitter.split(text),
                                       blocks: streaming,
                                       isTerminal: isTerminal,
                                       isReasoning: true)
                }
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func reasoningHeader(isStillReasoning: Bool) -> some View {
        Button {
            reasoningDisclosure.toggle()
        } label: {
            HStack(spacing: 4) {
                Text(isStillReasoning ? "Thinking…" : "Thought process")
                Image(systemName: "chevron.right")
                    .font(.caption2.weight(.semibold))
                    .rotationEffect(reasoningDisclosure.isOpen ? .degrees(90) : .zero)
            }
            .font(.footnote)
            .foregroundStyle(.secondary)
            .frame(minHeight: 32)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityValue(reasoningDisclosure.isOpen ? "Shown" : "Hidden")
        .accessibilityHint(reasoningDisclosure.isOpen ? "Hides the reasoning"
                                                      : "Shows the reasoning")
    }

    private var prefillNotice: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            Text(model.presentation.label)
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        // A reply on this device begins after a full prefill of the prompt,
        // which is tens of seconds. Without this the app looks like it dropped
        // the message — the same reason the Mac draws a placeholder.
        .accessibilityIdentifier(.hudPhase)
    }

    private var contextBreak: some View {
        HStack(spacing: 10) {
            line
            Text("Earlier turns are no longer in context")
                .font(.caption)
                .foregroundStyle(.secondary)
            line
        }
        .padding(.vertical, 4)
    }

    private var line: some View {
        Rectangle()
            .fill(Color(uiColor: .separator))
            .frame(height: 1)
    }
}

/// Copies an answer as the model wrote it: the markdown source, not the
/// rendered text, so it pastes into anything that reads markdown with its
/// headings, lists, code fences and LaTeX intact.
private struct CopyResponseButton: View {
    let markdown: String

    @State private var copied = false

    var body: some View {
        Button {
            UIPasteboard.general.string = markdown
            copied = true
            Task {
                try? await Task.sleep(for: .seconds(1.5))
                copied = false
            }
        } label: {
            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .frame(width: 32, height: 32)
                .contentShape(Rectangle())
                .contentTransition(.symbolEffect(.replace))
        }
        .buttonStyle(.plain)
        .sensoryFeedback(.success, trigger: copied) { _, new in new }
        .accessibilityLabel(copied ? "Copied" : "Copy answer")
        .padding(.leading, -8)
    }
}

/// Puts the keyboard away on a tap anywhere in the conversation, as soon as
/// the finger lifts.
///
/// Without it, a tap on empty space left the keyboard up, and a tap on an
/// answer put it away only by accident and late: the answer's `UITextView`
/// took first responder from the message box through its own single-tap
/// recognizer, which waits for a double tap to fail first, and on the
/// Simulator the keyboard began to hide 0.7–0.8 s after the tap. This one has
/// no double tap to wait for. It recognizes alongside the scroll view and the
/// text views rather than instead of them, so scrolling, selection and links
/// behave as before, and a tap that becomes a scroll is not a tap.
///
/// It acts only while the keyboard is up. With it down, the first responder
/// is an answer the reader is selecting in, and resigning it would take the
/// selection away.
private struct KeyboardDismissTap: UIGestureRecognizerRepresentable {
    func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator {
        Coordinator()
    }

    func makeUIGestureRecognizer(context: Context) -> UITapGestureRecognizer {
        let tap = UITapGestureRecognizer()
        tap.cancelsTouchesInView = false
        tap.delegate = context.coordinator
        return tap
    }

    func handleUIGestureRecognizerAction(_ recognizer: UITapGestureRecognizer,
                                         context: Context) {
        guard recognizer.state == .ended else { return }
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder),
                                        to: nil, from: nil, for: nil)
    }

    @MainActor
    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        private(set) var isKeyboardShown = false
        // Written once, in `init`, and read again only in `deinit`.
        private nonisolated(unsafe) var observers: [NSObjectProtocol] = []

        override init() {
            super.init()
            let center = NotificationCenter.default
            observers = [
                center.addObserver(forName: UIResponder.keyboardWillShowNotification,
                                   object: nil, queue: .main) { [weak self] _ in
                    MainActor.assumeIsolated { self?.isKeyboardShown = true }
                },
                center.addObserver(forName: UIResponder.keyboardWillHideNotification,
                                   object: nil, queue: .main) { [weak self] _ in
                    MainActor.assumeIsolated { self?.isKeyboardShown = false }
                },
            ]
        }

        deinit {
            for observer in observers {
                NotificationCenter.default.removeObserver(observer)
            }
        }

        func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
            isKeyboardShown
        }

        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer
        ) -> Bool { true }
    }
}

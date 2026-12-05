import Testing
import Foundation
@testable import TurboFieldfare

@Suite struct Qwen4EmbeddingRowsTests {
    @Test func gpuBufferStartsAfterAPageAlignedLeadingTable() {
        #expect(Qwen4EmbeddingRows.gpuStart(weightOffset: 0, weightSize: 32_768,
                                            residentSize: 100_000, pageSize: 16_384) == 32_768)
    }

    @Test func tableStaysInTheGPUBufferWhenItCannotBeCutOff() {
        // Not at the start of the file.
        #expect(Qwen4EmbeddingRows.gpuStart(weightOffset: 16_384, weightSize: 32_768,
                                            residentSize: 100_000, pageSize: 16_384) == 0)
        // Ends inside a page.
        #expect(Qwen4EmbeddingRows.gpuStart(weightOffset: 0, weightSize: 32_000,
                                            residentSize: 100_000, pageSize: 16_384) == 0)
        // Nothing would be left for the buffer.
        #expect(Qwen4EmbeddingRows.gpuStart(weightOffset: 0, weightSize: 32_768,
                                            residentSize: 32_768, pageSize: 16_384) == 0)
        #expect(Qwen4EmbeddingRows.gpuStart(weightOffset: 0, weightSize: 0,
                                            residentSize: 100_000, pageSize: 16_384) == 0)
    }

    /// A file of `rows` rows of `rowBytes`, row r filled with byte r + 1, after
    /// `lead` bytes of 0xEE.
    private func makeTable(rows: Int, rowBytes: Int, lead: Int) throws -> URL {
        var data = Data(repeating: 0xEE, count: lead)
        for r in 0..<rows { data.append(Data(repeating: UInt8(r + 1), count: rowBytes)) }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-embedding-rows-\(UUID().uuidString).bin")
        try data.write(to: url)
        return url
    }

    @Test func readsEachTokensRowInOrder() throws {
        let url = try makeTable(rows: 5, rowBytes: 16, lead: 32)
        defer { try? FileManager.default.removeItem(at: url) }
        let rows = try Qwen4EmbeddingRows(fileURL: url, fileOffset: 32, rows: 5, rowBytes: 16)
        let tokens: [Int32] = [3, 0, 4, 3]
        var out = [UInt8](repeating: 0, count: tokens.count * 16)
        try out.withUnsafeMutableBytes { try rows.read(tokens: tokens, into: $0.baseAddress!) }
        for (i, t) in tokens.enumerated() {
            #expect(out[i * 16 ..< (i + 1) * 16].allSatisfy { $0 == UInt8(t + 1) })
        }
    }

    @Test func rejectsATokenOutsideTheTable() throws {
        let url = try makeTable(rows: 5, rowBytes: 16, lead: 0)
        defer { try? FileManager.default.removeItem(at: url) }
        let rows = try Qwen4EmbeddingRows(fileURL: url, fileOffset: 0, rows: 5, rowBytes: 16)
        var out = [UInt8](repeating: 0, count: 16)
        for bad: Int32 in [5, -1] {
            #expect(throws: ModelError.self) {
                try out.withUnsafeMutableBytes { try rows.read(tokens: [bad], into: $0.baseAddress!) }
            }
        }
    }

    @Test func rejectsATableThatRunsPastTheFile() throws {
        let url = try makeTable(rows: 5, rowBytes: 16, lead: 0)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: ModelError.self) {
            _ = try Qwen4EmbeddingRows(fileURL: url, fileOffset: 16, rows: 5, rowBytes: 16)
        }
    }
}

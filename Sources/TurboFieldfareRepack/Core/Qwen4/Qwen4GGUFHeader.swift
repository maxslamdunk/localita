import Foundation

/// The tensor table of a GGUF (version 3) file's header: names, dims, types
/// and offsets. Key-value metadata is skipped, except `general.alignment`.
///
/// Parsed from a byte source read a window at a time (a staged range of the
/// header on disk), so even an 11 MB header with a 248K-entry vocabulary is
/// never in the heap whole.
struct Qwen4GGUFHeader: Equatable {
    struct Tensor: Equatable {
        let name: String
        /// GGUF order: `dims[0]` is the innermost extent (`ne0`).
        let dims: [UInt64]
        let typeID: UInt32
        /// Relative to `dataOffset`.
        let relativeOffset: UInt64
    }

    let version: UInt32
    let alignment: UInt64
    /// Where tensor data starts: the end of the header, aligned.
    let dataOffset: UInt64
    let tensors: [Tensor]

    /// Reads `count` bytes at `offset` of the file into the buffer; throws
    /// past the end of what is available.
    typealias Read = (_ offset: UInt64, _ count: Int, _ into: UnsafeMutableRawPointer) throws -> Void

    static let maxStringBytes: UInt64 = 1 << 20
    static let maxDims = 4

    static func parse(available: UInt64, read: @escaping Read, label: String) throws -> Qwen4GGUFHeader {
        var cursor = Cursor(available: available, read: read, label: label)
        defer { cursor.release() }
        guard try cursor.bytes(4) == Array("GGUF".utf8) else { throw cursor.fail("not a GGUF file") }
        let version: UInt32 = try cursor.scalar()
        guard version == 3 else { throw cursor.fail("GGUF version \(version), expected 3") }
        let tensorCount: UInt64 = try cursor.scalar()
        let kvCount: UInt64 = try cursor.scalar()
        guard tensorCount < 1 << 20, kvCount < 1 << 20 else { throw cursor.fail("implausible counts") }
        var alignment: UInt64 = 32
        for _ in 0..<kvCount {
            let key = try cursor.string()
            let type: UInt32 = try cursor.scalar()
            if key == "general.alignment" {
                guard type == 4 else { throw cursor.fail("general.alignment is not a uint32") }
                let value: UInt32 = try cursor.scalar()
                alignment = UInt64(value)
            } else {
                try cursor.skipValue(type: type)
            }
        }
        guard alignment > 0, alignment & (alignment - 1) == 0 else { throw cursor.fail("bad alignment") }
        var tensors: [Tensor] = []
        tensors.reserveCapacity(Int(tensorCount))
        for _ in 0..<tensorCount {
            let name = try cursor.string()
            let rank: UInt32 = try cursor.scalar()
            guard rank >= 1, rank <= maxDims else { throw cursor.fail("\(name): rank \(rank)") }
            var dims: [UInt64] = []
            for _ in 0..<rank { dims.append(try cursor.scalar()) }
            let type: UInt32 = try cursor.scalar()
            let offset: UInt64 = try cursor.scalar()
            tensors.append(Tensor(name: name, dims: dims, typeID: type, relativeOffset: offset))
        }
        let end = cursor.position
        let dataOffset = (end + alignment - 1) / alignment * alignment
        return Qwen4GGUFHeader(version: version, alignment: alignment, dataOffset: dataOffset, tensors: tensors)
    }

    func tensor(named name: String) -> Tensor? { tensors.first { $0.name == name } }

    /// A forward reader over `read` through a 1 MiB window.
    private struct Cursor {
        let available: UInt64
        let read: Read
        let label: String
        private(set) var position: UInt64 = 0
        private var window: UnsafeMutableRawPointer
        private var windowStart: UInt64 = 0
        private var windowCount = 0
        private static let windowBytes = 1 << 20

        init(available: UInt64, read: @escaping Read, label: String) {
            self.available = available
            self.read = read
            self.label = label
            self.window = UnsafeMutableRawPointer.allocate(byteCount: Self.windowBytes, alignment: 16)
        }

        func release() { window.deallocate() }

        func fail(_ reason: String) -> RepackError {
            .configurationInvalid(detail: "\(label): \(reason)")
        }

        /// Makes `count` bytes at `position` readable in the window.
        private mutating func ensure(_ count: Int) throws -> UnsafeRawPointer {
            precondition(count <= Self.windowBytes)
            guard position + UInt64(count) <= available else { throw fail("header runs past the bytes read") }
            if position < windowStart || position + UInt64(count) > windowStart + UInt64(windowCount) {
                let n = Int(min(UInt64(Self.windowBytes), available - position))
                try read(position, n, window)
                windowStart = position
                windowCount = n
            }
            return UnsafeRawPointer(window.advanced(by: Int(position - windowStart)))
        }

        mutating func scalar<T: FixedWidthInteger>() throws -> T {
            let pointer = try ensure(MemoryLayout<T>.size)
            let value = pointer.loadUnaligned(as: T.self)
            position += UInt64(MemoryLayout<T>.size)
            return T(littleEndian: value)
        }

        mutating func bytes(_ count: Int) throws -> [UInt8] {
            let pointer = try ensure(count)
            position += UInt64(count)
            return Array(UnsafeRawBufferPointer(start: pointer, count: count))
        }

        mutating func skip(_ count: UInt64) throws {
            guard position + count <= available else { throw fail("header runs past the bytes read") }
            position += count
        }

        mutating func string() throws -> String {
            let count: UInt64 = try scalar()
            guard count <= Qwen4GGUFHeader.maxStringBytes else { throw fail("string of \(count) bytes") }
            guard let value = String(bytes: try bytes(Int(count)), encoding: .utf8) else {
                throw fail("string is not UTF-8")
            }
            return value
        }

        private static func scalarBytes(_ type: UInt32) -> UInt64? {
            switch type {
            case 0, 1, 7: 1         // uint8, int8, bool
            case 2, 3: 2            // uint16, int16
            case 4, 5, 6: 4         // uint32, int32, float32
            case 10, 11, 12: 8      // uint64, int64, float64
            default: nil
            }
        }

        mutating func skipValue(type: UInt32) throws {
            if let size = Self.scalarBytes(type) { return try skip(size) }
            switch type {
            case 8:
                let count: UInt64 = try scalar()
                guard count <= Qwen4GGUFHeader.maxStringBytes else { throw fail("string of \(count) bytes") }
                try skip(count)
            case 9:
                let elementType: UInt32 = try scalar()
                let count: UInt64 = try scalar()
                if let size = Self.scalarBytes(elementType) {
                    let (total, overflow) = size.multipliedReportingOverflow(by: count)
                    guard !overflow else { throw fail("array overflows") }
                    try skip(total)
                } else if elementType == 8 {
                    for _ in 0..<count {
                        let length: UInt64 = try scalar()
                        guard length <= Qwen4GGUFHeader.maxStringBytes else { throw fail("string of \(length) bytes") }
                        try skip(length)
                    }
                } else {
                    throw fail("array of type \(elementType)")
                }
            default:
                throw fail("value type \(type)")
            }
        }
    }
}

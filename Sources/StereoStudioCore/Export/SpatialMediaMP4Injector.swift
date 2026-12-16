import Foundation

/// Meta Quest / YouTube VR 向けの ISO BMFF (MP4) 空間メディアメタデータ (`st3d` / `sv3d`) インジェクター
public enum SpatialMediaMP4Injector {

    public enum StereoMode: UInt8, Sendable {
        case mono = 0
        case topBottom = 1
        case leftRight = 2
    }

    /// MP4 ファイルのビデオトラック SampleEntry 内に `st3d` および `sv3d` (Equirectangular) ボックスを注入する
    @discardableResult
    public static func inject(into mp4URL: URL, stereoMode: StereoMode, isHalfSphere: Bool = false) -> Bool {
        guard var data = try? Data(contentsOf: mp4URL) else { return false }

        guard let moovRange = findBox(in: data, range: 0..<data.count, targetType: "moov") else {
            return false
        }
        let mdatOffset = findBox(in: data, range: 0..<data.count, targetType: "mdat")?.lowerBound

        let st3dBox = makeST3DBox(stereoMode: stereoMode)
        let sv3dBox = makeSV3DBox(isHalfSphere: isHalfSphere)
        var injectedPayload = Data()
        injectedPayload.append(st3dBox)
        injectedPayload.append(sv3dBox)
        let delta = injectedPayload.count

        // moov 内のビデオ trak を走査して stsd の sample entry 末尾に挿入
        var cursor = moovRange.lowerBound + 8
        var inserted = false
        var updatedChunks = false

        while cursor + 8 <= moovRange.upperBound {
            guard let box = readBoxHeader(in: data, offset: cursor, limit: moovRange.upperBound) else { break }
            if box.type == "trak" {
                if injectIntoVideoTrack(data: &data, trakRange: box.range, payload: injectedPayload) {
                    inserted = true
                    break
                }
            }
            cursor = box.range.upperBound
        }

        guard inserted else { return false }

        // moov サイズを更新（親サイズ更新は injectIntoVideoTrack 内でも実施済みだが moov 自体も更新）
        updateBoxSize(in: &data, boxStart: moovRange.lowerBound, delta: delta)

        // moov が mdat より前にある場合のみ、全 trak の stco / co64 チャンクオフセットを delta 分シフト
        if let mdatStart = mdatOffset, moovRange.lowerBound < mdatStart {
            let newMoovUpper = moovRange.upperBound + delta
            var c = moovRange.lowerBound + 8
            while c + 8 <= newMoovUpper {
                guard let box = readBoxHeader(in: data, offset: c, limit: newMoovUpper) else { break }
                if box.type == "trak" {
                    shiftChunkOffsets(in: &data, range: box.range, delta: delta)
                    updatedChunks = true
                }
                c = box.range.upperBound
            }
            _ = updatedChunks
        }

        do {
            try data.write(to: mp4URL, options: .atomic)
            return true
        } catch {
            print("[SpatialMediaMP4Injector] Failed to write updated MP4: \(error)")
            return false
        }
    }

    // MARK: - Box Builders

    private static func makeST3DBox(stereoMode: StereoMode) -> Data {
        var box = Data()
        box.appendUInt32BE(13) // 8 (header) + 4 (version/flags) + 1 (stereo_mode)
        box.appendASCII("st3d")
        box.appendUInt32BE(0) // version=0, flags=0
        box.append(stereoMode.rawValue)
        return box
    }

    private static func makeSV3DBox(isHalfSphere: Bool) -> Data {
        // svhd: Spherical Video Header
        var svhd = Data()
        let sourceStr = "PanorStereo\0".data(using: .utf8)!
        svhd.appendUInt32BE(UInt32(12 + sourceStr.count))
        svhd.appendASCII("svhd")
        svhd.appendUInt32BE(0)
        svhd.append(sourceStr)

        // prhd: Projection Header (yaw=0, pitch=0, roll=0)
        var prhd = Data()
        prhd.appendUInt32BE(24)
        prhd.appendASCII("prhd")
        prhd.appendUInt32BE(0) // version/flags
        prhd.appendUInt32BE(0) // pose_yaw_degrees
        prhd.appendUInt32BE(0) // pose_pitch_degrees
        prhd.appendUInt32BE(0) // pose_roll_degrees

        // equi: Equirectangular Projection Box
        // bounds_top, bounds_bottom, bounds_left, bounds_right (0.32 fixed point)
        // 0x00000000 = 0.0, 0x40000000 = 0.25, 0x80000000 = 0.5
        var equi = Data()
        equi.appendUInt32BE(28)
        equi.appendASCII("equi")
        equi.appendUInt32BE(0) // version/flags
        equi.appendUInt32BE(0) // projection_bounds_top (0.0)
        equi.appendUInt32BE(0) // projection_bounds_bottom (0.0)
        equi.appendUInt32BE(isHalfSphere ? 0x4000_0000 : 0) // projection_bounds_left (0.25 if 180)
        equi.appendUInt32BE(isHalfSphere ? 0x4000_0000 : 0) // projection_bounds_right (0.25 if 180)

        // proj: Projection Box
        var proj = Data()
        proj.appendUInt32BE(UInt32(8 + prhd.count + equi.count))
        proj.appendASCII("proj")
        proj.append(prhd)
        proj.append(equi)

        // sv3d: Spherical Video V2 Box
        var sv3d = Data()
        sv3d.appendUInt32BE(UInt32(8 + svhd.count + proj.count))
        sv3d.appendASCII("sv3d")
        sv3d.append(svhd)
        sv3d.append(proj)
        return sv3d
    }

    // MARK: - MP4 Tree Traversal & Mutation

    private struct BoxInfo {
        let type: String
        let range: Range<Int>
    }

    private static func readBoxHeader(in data: Data, offset: Int, limit: Int) -> BoxInfo? {
        guard offset + 8 <= limit else { return nil }
        let size32 = data.readUInt32BE(at: offset)
        guard size32 >= 8 else { return nil }
        let size = Int(size32)
        guard offset + size <= limit else { return nil }
        let typeData = data.subdata(in: (offset + 4)..<(offset + 8))
        let type = String(data: typeData, encoding: .ascii) ?? ""
        return BoxInfo(type: type, range: offset..<(offset + size))
    }

    private static func findBox(in data: Data, range: Range<Int>, targetType: String) -> Range<Int>? {
        var cursor = range.lowerBound
        while cursor + 8 <= range.upperBound {
            guard let box = readBoxHeader(in: data, offset: cursor, limit: range.upperBound) else { break }
            if box.type == targetType {
                return box.range
            }
            cursor = box.range.upperBound
        }
        return nil
    }

    private static func injectIntoVideoTrack(data: inout Data, trakRange: Range<Int>, payload: Data) -> Bool {
        guard let mdia = findBox(in: data, range: (trakRange.lowerBound + 8)..<trakRange.upperBound, targetType: "mdia"),
              let hdlr = findBox(in: data, range: (mdia.lowerBound + 8)..<mdia.upperBound, targetType: "hdlr") else {
            return false
        }
        // hdlr component_subtype is at offset + 16 (8 header + 4 ver/flags + 4 pre_defined)
        guard hdlr.lowerBound + 20 <= data.count else { return false }
        let subtype = String(data: data.subdata(in: (hdlr.lowerBound + 16)..<(hdlr.lowerBound + 20)), encoding: .ascii)
        guard subtype == "vide" else { return false }

        guard let minf = findBox(in: data, range: (mdia.lowerBound + 8)..<mdia.upperBound, targetType: "minf"),
              let stbl = findBox(in: data, range: (minf.lowerBound + 8)..<minf.upperBound, targetType: "stbl"),
              let stsd = findBox(in: data, range: (stbl.lowerBound + 8)..<stbl.upperBound, targetType: "stsd") else {
            return false
        }

        // stsd: 8 (header) + 4 (ver/flags) + 4 (entry_count) -> first sample entry starts at stsd.lowerBound + 16
        let entryOffset = stsd.lowerBound + 16
        guard let sampleEntry = readBoxHeader(in: data, offset: entryOffset, limit: stsd.upperBound) else {
            return false
        }

        let insertPos = sampleEntry.range.upperBound
        let delta = payload.count
        data.insert(contentsOf: payload, at: insertPos)

        // 内側から外側へボックスサイズを更新 (sampleEntry -> stsd -> stbl -> minf -> mdia -> trak)
        updateBoxSize(in: &data, boxStart: sampleEntry.range.lowerBound, delta: delta)
        updateBoxSize(in: &data, boxStart: stsd.lowerBound, delta: delta)
        updateBoxSize(in: &data, boxStart: stbl.lowerBound, delta: delta)
        updateBoxSize(in: &data, boxStart: minf.lowerBound, delta: delta)
        updateBoxSize(in: &data, boxStart: mdia.lowerBound, delta: delta)
        updateBoxSize(in: &data, boxStart: trakRange.lowerBound, delta: delta)

        return true
    }

    private static func shiftChunkOffsets(in data: inout Data, range: Range<Int>, delta: Int) {
        var cursor = range.lowerBound + 8
        while cursor + 8 <= range.upperBound {
            guard let box = readBoxHeader(in: data, offset: cursor, limit: range.upperBound) else { break }
            if box.type == "mdia" || box.type == "minf" || box.type == "stbl" {
                shiftChunkOffsets(in: &data, range: box.range, delta: delta)
            } else if box.type == "stco" {
                let countOffset = box.range.lowerBound + 12
                if countOffset + 4 <= box.range.upperBound {
                    let count = Int(data.readUInt32BE(at: countOffset))
                    for i in 0..<count {
                        let off = countOffset + 4 + i * 4
                        if off + 4 <= box.range.upperBound {
                            let val = data.readUInt32BE(at: off)
                            data.writeUInt32BE(val &+ UInt32(delta), at: off)
                        }
                    }
                }
            } else if box.type == "co64" {
                let countOffset = box.range.lowerBound + 12
                if countOffset + 4 <= box.range.upperBound {
                    let count = Int(data.readUInt32BE(at: countOffset))
                    for i in 0..<count {
                        let off = countOffset + 4 + i * 8
                        if off + 8 <= box.range.upperBound {
                            let val = data.readUInt64BE(at: off)
                            data.writeUInt64BE(val &+ UInt64(delta), at: off)
                        }
                    }
                }
            }
            cursor = box.range.upperBound
        }
    }

    private static func updateBoxSize(in data: inout Data, boxStart: Int, delta: Int) {
        let oldSize = data.readUInt32BE(at: boxStart)
        data.writeUInt32BE(oldSize &+ UInt32(delta), at: boxStart)
    }
}

private extension Data {
    mutating func appendASCII(_ string: String) {
        if let d = string.data(using: .ascii) {
            append(d)
        }
    }

    mutating func appendUInt32BE(_ value: UInt32) {
        var be = value.bigEndian
        Swift.withUnsafeBytes(of: &be) { append(contentsOf: $0) }
    }

    func readUInt32BE(at offset: Int) -> UInt32 {
        var val: UInt32 = 0
        _ = Swift.withUnsafeMutableBytes(of: &val) { copyBytes(to: $0, from: offset..<(offset + 4)) }
        return UInt32(bigEndian: val)
    }

    func readUInt64BE(at offset: Int) -> UInt64 {
        var val: UInt64 = 0
        _ = Swift.withUnsafeMutableBytes(of: &val) { copyBytes(to: $0, from: offset..<(offset + 8)) }
        return UInt64(bigEndian: val)
    }

    mutating func writeUInt32BE(_ value: UInt32, at offset: Int) {
        var be = value.bigEndian
        Swift.withUnsafeBytes(of: &be) { replaceSubrange(offset..<(offset + 4), with: $0) }
    }

    mutating func writeUInt64BE(_ value: UInt64, at offset: Int) {
        var be = value.bigEndian
        Swift.withUnsafeBytes(of: &be) { replaceSubrange(offset..<(offset + 8), with: $0) }
    }
}

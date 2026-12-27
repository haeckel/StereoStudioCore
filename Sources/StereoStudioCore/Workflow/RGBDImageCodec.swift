import Foundation
import CoreGraphics
import Accelerate
import ImageIO
import UniformTypeIdentifiers

/// Side-by-Side RGB+D 画像（左半分=RGBカラー、右半分=グレースケール深度マップ）を
/// 安全に判定・分離・デコード・合成するための共通コーデック。
public enum RGBDImageCodec {
    public struct SplitResult {
        public let colorImage: CGImage
        public let depthImage: CGImage
        public let disparityValues: [Float]
        public let width: Int
        public let height: Int

        public init(
            colorImage: CGImage,
            depthImage: CGImage,
            disparityValues: [Float],
            width: Int,
            height: Int
        ) {
            self.colorImage = colorImage
            self.depthImage = depthImage
            self.disparityValues = disparityValues
            self.width = width
            self.height = height
        }

        /// 左半分（純粋な RGB 画像）を PNG Data として出力する
        public func encodeColorToPNGData() -> Data? {
            RGBDImageCodec.encodeCGImageToPNGData(colorImage)
        }

        /// 抽出済み Disparity 配列を 16-bit グレースケール PNG として出力する
        public func encodeDepthTo16BitPNG() -> Data? {
            RGBDImageCodec.encodeDisparityTo16BitPNG(
                values: disparityValues,
                width: width,
                height: height
            )
        }
    }

    /// URL のファイル名が RGB+D 系命名規約（`*_rgbd.*`, `*-rgbd.*`, `*_view_rgbd.*` 等）に一致するか判定する
    public static func isLikelyRGBDFilename(_ url: URL) -> Bool {
        let stem = url.deletingPathExtension().lastPathComponent.lowercased()
        if stem == "rgbd" { return true }
        return stem.hasSuffix("_rgbd")
            || stem.hasSuffix("-rgbd")
            || stem.hasSuffix(".rgbd")
            || stem.contains("_rgbd_")
            || stem.contains("-rgbd-")
    }

    /// 画像ファイル URL を読み込み、条件を満たす場合のみ Side-by-Side RGB+D として分離する。
    /// 通常の色付き Side-by-Side ステレオ写真（ファイル名に `_rgbd` が無い等）を誤って分離しないよう厳格にチェックする。
    public static func autoSplitRGBDFileIfApplicable(url: URL) -> SplitResult? {
        guard isLikelyRGBDFilename(url),
              let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return nil
        }
        guard hasGrayscaleRightHalf(cgImage) else {
            return nil
        }
        return splitSideBySide(cgImage: cgImage)
    }

    /// ファイル名に関わらず、Side-by-Side RGB+D 画像として左半分(Color)と右半分(Depth)を分離する
    public static func splitSideBySide(cgImage: CGImage) -> SplitResult? {
        let totalW = cgImage.width
        let height = cgImage.height
        guard totalW >= 4, totalW % 2 == 0, height >= 2 else { return nil }
        let halfW = totalW / 2

        let leftRect = CGRect(x: 0, y: 0, width: halfW, height: height)
        let rightRect = CGRect(x: halfW, y: 0, width: halfW, height: height)

        guard let leftRaw = cgImage.cropping(to: leftRect),
              let rightRaw = cgImage.cropping(to: rightRect),
              let colorCG = normalizeRGBACopy(leftRaw),
              let disparity = extractNormalizedDisparity(from: rightRaw) else {
            return nil
        }

        return SplitResult(
            colorImage: colorCG,
            depthImage: rightRaw,
            disparityValues: disparity,
            width: halfW,
            height: height
        )
    }

    /// URL が RGB+D 画像であれば自動分離し、左側 RGB 画像を一時 PNG ファイルへ保存した上で
    /// 元画像ベースのカラーURLと 16-bit グレースケール PNG 深度データを返す（全アプリ共通ヘルパー）。
    public static func prepareTemporaryRGBDImportIfApplicable(url: URL) -> (colorFileURL: URL, depth16BitPNG: Data)? {
        guard let split = autoSplitRGBDFileIfApplicable(url: url),
              let colorData = split.encodeColorToPNGData(),
              let depthData = split.encodeDepthTo16BitPNG() else {
            return nil
        }

        let rawStem = url.deletingPathExtension().lastPathComponent
        let cleanStem: String
        let lower = rawStem.lowercased()
        if lower.hasSuffix("_rgbd") && rawStem.count > 5 {
            cleanStem = String(rawStem.dropLast(5))
        } else if lower.hasSuffix("-rgbd") && rawStem.count > 5 {
            cleanStem = String(rawStem.dropLast(5))
        } else if lower.hasSuffix(".rgbd") && rawStem.count > 5 {
            cleanStem = String(rawStem.dropLast(5))
        } else {
            cleanStem = rawStem
        }

        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("StereoStudio_RGBD", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            let outColorURL = workDir.appendingPathComponent("\(cleanStem).png")
            try colorData.write(to: outColorURL)
            return (outColorURL, depthData)
        } catch {
            return nil
        }
    }

    /// 右半分のピクセルがグレースケール（R≈G≈B）であることを高速サンプリングで検証する
    public static func hasGrayscaleRightHalf(_ cgImage: CGImage, maxChannelDelta: UInt8 = 6) -> Bool {
        let totalW = cgImage.width
        let height = cgImage.height
        guard totalW >= 4, totalW % 2 == 0, height >= 2 else { return false }
        let halfW = totalW / 2
        let rightRect = CGRect(x: halfW, y: 0, width: halfW, height: height)
        guard let rightCG = cgImage.cropping(to: rightRect) else { return false }

        // 小さいグリッド（最大 32x32）へ描画して R/G/B 差を検査
        let sampleW = min(32, halfW)
        let sampleH = min(32, height)
        var rgba = [UInt8](repeating: 0, count: sampleW * sampleH * 4)
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: sampleW,
            height: sampleH,
            bitsPerComponent: 8,
            bytesPerRow: sampleW * 4,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return false
        }
        ctx.interpolationQuality = .none
        ctx.draw(rightCG, in: CGRect(x: 0, y: 0, width: sampleW, height: sampleH))

        let pixelCount = sampleW * sampleH
        var nonGrayCount = 0
        for i in 0..<pixelCount {
            let base = i * 4
            let r = Int(rgba[base])
            let g = Int(rgba[base + 1])
            let b = Int(rgba[base + 2])
            let maxDiff = max(abs(r - g), max(abs(g - b), abs(r - b)))
            if maxDiff > Int(maxChannelDelta) {
                nonGrayCount += 1
            }
        }
        // ごく僅かなリサンプリング端数を除き 98% 以上が無彩色であること
        return nonGrayCount * 50 <= pixelCount
    }

    /// 任意の CGImage（8-bit / 16-bit / RGB / Grayscale）から 0.0...1.0 の Disparity Float 配列を抽出する。
    /// sRGB ↔ DeviceGray 間の ColorSync ガンマ変換による中間値歪みを完全に防ぐため、
    /// 標準 16-bit / 8-bit 整数フォーマットでは色空間変換を経由せず生ピクセル値を直接読み出す。
    public static func extractNormalizedDisparity(from cgImage: CGImage) -> [Float]? {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }
        let count = width * height

        if let direct = extractNormalizedDisparityDirectNoColorSync(from: cgImage) {
            return direct
        }

        // 特殊フォーマット（インデックスカラー・Float 等）向けフォールバック
        var decodedU16 = [UInt16](repeating: 0, count: count)
        let cs = CGColorSpaceCreateDeviceGray()
        let bitmapInfo = CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        guard let ctx = CGContext(
            data: &decodedU16,
            width: width,
            height: height,
            bitsPerComponent: 16,
            bytesPerRow: width * 2,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        var outFloats = [Float](repeating: 0, count: count)
        var invScale: Float = 1.0 / 65535.0
        vDSP_vfltu16(decodedU16, 1, &outFloats, 1, vDSP_Length(count))
        vDSP_vsmul(outFloats, 1, &invScale, &outFloats, 1, vDSP_Length(count))
        return outFloats
    }

    /// ColorSync 色空間変換をバイパスして 16-bit / 8-bit の生チャンネル値から厳密に 0.0...1.0 を抽出する
    private static func extractNormalizedDisparityDirectNoColorSync(from cgImage: CGImage) -> [Float]? {
        let width = cgImage.width
        let height = cgImage.height
        let bpc = cgImage.bitsPerComponent
        let bpp = cgImage.bitsPerPixel
        let bpr = cgImage.bytesPerRow
        let info = cgImage.bitmapInfo
        guard (bpc == 16 || bpc == 8),
              !info.contains(.floatComponents),
              bpp % bpc == 0 else {
            return nil
        }
        let channels = bpp / bpc
        guard channels >= 1 && channels <= 4 else { return nil }
        guard let cfData = cgImage.dataProvider?.data else { return nil }
        let data = cfData as Data
        guard data.count >= height * bpr else { return nil }

        let alphaInfo = cgImage.alphaInfo
        let alphaFirst: Bool
        switch alphaInfo {
        case .premultipliedFirst, .first, .noneSkipFirst:
            alphaFirst = true
        default:
            alphaFirst = false
        }
        let chOffset = (alphaFirst && channels >= 2) ? 1 : 0
        let colorChannels = (channels == 1 || channels == 2) ? 1 : 3
        guard chOffset + colorChannels <= channels else { return nil }

        var out = [Float](repeating: 0, count: width * height)

        if bpc == 16 {
            let orderMask = info.rawValue & CGBitmapInfo.byteOrderMask.rawValue
            let isBigEndian: Bool
            if orderMask == CGBitmapInfo.byteOrder16Big.rawValue {
                isBigEndian = true
            } else if orderMask == CGBitmapInfo.byteOrder16Little.rawValue {
                isBigEndian = false
            } else {
                // byteOrderDefault: CoreGraphics の 16-bit PNG デコードはホスト順 / Big-Endian に依存するため明示判定不可なら Big-Endian 扱いを避けフォールバックせず確認
                #if _endian(little)
                isBigEndian = false
                #else
                isBigEndian = true
                #endif
            }
            let bytesPerPixel = channels * 2
            let inv65535: Float = 1.0 / 65535.0
            let inv3x65535: Float = 1.0 / (3.0 * 65535.0)

            data.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                @inline(__always)
                func readU16(_ ptr: UnsafePointer<UInt8>) -> UInt16 {
                    if isBigEndian {
                        return (UInt16(ptr[0]) << 8) | UInt16(ptr[1])
                    } else {
                        return UInt16(ptr[0]) | (UInt16(ptr[1]) << 8)
                    }
                }
                for y in 0..<height {
                    let rowPtr = base.advanced(by: y * bpr)
                    let dstRow = y * width
                    for x in 0..<width {
                        let px = rowPtr.advanced(by: x * bytesPerPixel + chOffset * 2)
                        if colorChannels == 1 {
                            out[dstRow + x] = Float(readU16(px)) * inv65535
                        } else {
                            let r = UInt32(readU16(px))
                            let g = UInt32(readU16(px.advanced(by: 2)))
                            let b = UInt32(readU16(px.advanced(by: 4)))
                            out[dstRow + x] = Float(r + g + b) * inv3x65535
                        }
                    }
                }
            }
            return out
        } else {
            let bytesPerPixel = channels
            let inv255: Float = 1.0 / 255.0
            let inv3x255: Float = 1.0 / (3.0 * 255.0)
            data.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for y in 0..<height {
                    let rowPtr = base.advanced(by: y * bpr)
                    let dstRow = y * width
                    for x in 0..<width {
                        let px = rowPtr.advanced(by: x * bytesPerPixel + chOffset)
                        if colorChannels == 1 {
                            out[dstRow + x] = Float(px[0]) * inv255
                        } else {
                            let sum = UInt32(px[0]) + UInt32(px[1]) + UInt32(px[2])
                            out[dstRow + x] = Float(sum) * inv3x255
                        }
                    }
                }
            }
            return out
        }
    }

    /// 正規化 Disparity Float 配列を 16-bit グレースケール PNG Data へエンコードする
    public static func encodeDisparityTo16BitPNG(values: [Float], width: Int, height: Int) -> Data? {
        guard width > 0, height > 0, values.count == width * height else { return nil }
        let count = width * height

        var clipped = [Float](repeating: 0, count: count)
        var low: Float = 0.0
        var high: Float = 1.0
        vDSP_vclip(values, 1, &low, &high, &clipped, 1, vDSP_Length(count))

        var scale: Float = 65535.0
        vDSP_vsmul(clipped, 1, &scale, &clipped, 1, vDSP_Length(count))

        var u16 = [UInt16](repeating: 0, count: count)
        vDSP_vfixru16(clipped, 1, &u16, 1, vDSP_Length(count))

        let cs = CGColorSpaceCreateDeviceGray()
        let bitmapInfo = CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        let rawData = u16.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: rawData as CFData),
              let cgImg = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 16,
                bitsPerPixel: 16,
                bytesPerRow: width * 2,
                space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return encodeCGImageToPNGData(cgImg)
    }

    /// Color CGImage と正規化深度配列（0.0...1.0）を **16-bit Side-by-Side RGB+D PNG Data** として合成する。
    /// 左半分 = 16-bit 拡張 sRGB カラー、右半分 = 16-bit グレースケール深度（R=G=B=u16）。
    /// `RGBDImageCodec.autoSplitRGBDFileIfApplicable` / `extractNormalizedDisparity` で ColorSync 歪みゼロ・16-bit 精度無劣化で復元可能。
    public static func composeRGBD16BitSideBySidePNG(
        colorImage: CGImage,
        disparityValues: [Float],
        width: Int,
        height: Int
    ) -> Data? {
        guard width > 0, height > 0, disparityValues.count == width * height else { return nil }

        // 左半分カラーを width x height の 8-bit sRGB RGBA へ正規化描画
        var rgba8 = [UInt8](repeating: 255, count: width * height * 4)
        let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let ctxInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba8,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: srgb,
            bitmapInfo: ctxInfo
        ) else {
            return nil
        }
        ctx.interpolationQuality = .high
        ctx.draw(colorImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        // 16-bit RGB (3ch x 16-bit = 48 bpp, Big-Endian) Side-by-Side バッファを構築
        let totalW = width * 2
        let bytesPerRow = totalW * 6 // 3 channels * 2 bytes
        var outBytes = [UInt8](repeating: 0, count: height * bytesPerRow)

        outBytes.withUnsafeMutableBytes { outRaw in
            guard let base = outRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<height {
                let rowBase = base.advanced(by: y * bytesPerRow)
                let srcRow = y * width
                // 左半分: RGB (v * 257 -> 0..65535, Big-Endian)
                for x in 0..<width {
                    let s = (srcRow + x) * 4
                    let d = rowBase.advanced(by: x * 6)
                    let r8 = rgba8[s]
                    let g8 = rgba8[s + 1]
                    let b8 = rgba8[s + 2]
                    // v * 257 == (v << 8) | v なので上位・下位バイトとも同一
                    d[0] = r8; d[1] = r8
                    d[2] = g8; d[3] = g8
                    d[4] = b8; d[5] = b8
                }
                // 右半分: 16-bit 深度 (R=G=B=u16, Big-Endian)
                let rightBase = rowBase.advanced(by: width * 6)
                for x in 0..<width {
                    let rawVal = disparityValues[srcRow + x]
                    let clamped = rawVal.isFinite ? min(1.0, max(0.0, rawVal)) : 0.0
                    let u16 = UInt16((clamped * 65535.0).rounded())
                    let hi = UInt8(u16 >> 8)
                    let lo = UInt8(u16 & 0xFF)
                    let d = rightBase.advanced(by: x * 6)
                    d[0] = hi; d[1] = lo
                    d[2] = hi; d[3] = lo
                    d[4] = hi; d[5] = lo
                }
            }
        }

        let rawData = Data(outBytes)
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Big.rawValue)
        guard let provider = CGDataProvider(data: rawData as CFData),
              let cgCombined = CGImage(
                width: totalW,
                height: height,
                bitsPerComponent: 16,
                bitsPerPixel: 48,
                bytesPerRow: bytesPerRow,
                space: srgb,
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return encodeCGImageToPNGData(cgCombined)
    }

    /// Color CGImage と Depth CGImage を左右 Side-by-Side 8-bit sRGB PNG Data として合成する
    public static func composeRGBDSideBySidePNG(colorImage: CGImage, depthImage: CGImage) -> Data? {
        let w = colorImage.width
        let h = colorImage.height
        guard w > 0, h > 0 else { return nil }
        let totalW = w * 2
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: totalW,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: totalW * 4,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }
        ctx.interpolationQuality = .high
        ctx.draw(colorImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        ctx.draw(depthImage, in: CGRect(x: w, y: 0, width: w, height: h))
        guard let combined = ctx.makeImage() else { return nil }
        return encodeCGImageToPNGData(combined)
    }

    public static func encodeCGImageToPNGData(_ cgImage: CGImage) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    private static func normalizeRGBACopy(_ cgImage: CGImage) -> CGImage? {
        let w = cgImage.width
        let h = cgImage.height
        guard w > 0, h > 0 else { return nil }
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return cgImage
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage()
    }
}

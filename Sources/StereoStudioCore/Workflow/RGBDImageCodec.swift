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

    /// 任意の CGImage（8-bit / 16-bit / RGB / Grayscale）から 0.0...1.0 の Disparity Float 配列を抽出する
    public static func extractNormalizedDisparity(from cgImage: CGImage) -> [Float]? {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }
        let count = width * height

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

import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// ステレオ画像（MPO / iPhone 空間写真 HEIC / SBS 画像）を検出し、
/// 左右ペア抽出 → `StudioWAFTStereoEngine` 実測深度推定 → 16-bit 深度 PNG + 左眼カラー一時ファイルへ変換する共通インポータ。
///
/// `DepthStereo` / `SplatStereo` の既存の `RGBDImageCodec` インポート導線（`colorFileURL` + `depth16BitPNG`）に
/// 最小差分で接続できる設計。
public enum StereoWAFTPairImporter {

    public enum StereoSourceKind: String, Sendable, Equatable {
        case mpo
        case spatialHEIC
        case sbs
    }

    public struct ImportedPair: Sendable {
        public let kind: StereoSourceKind
        public let colorFileURL: URL
        public let depth16BitPNG: Data
        public let width: Int
        public let height: Int
        public let elapsedMs: Double
    }

    /// URL が WAFT-Stereo 自動取り込み対象（MPO / SBS ファイル名 / 空間写真 HEIC）である可能性が高いか高速判定する。
    public static func isLikelyStereoInput(url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        if ext == "mpo" {
            return true
        }
        let stem = url.deletingPathExtension().lastPathComponent.lowercased()
        if isLikelySBSFilename(stem) {
            return true
        }
        if ext == "heic" || ext == "heif" {
            return isSpatialHEIC(url: url)
        }
        return false
    }

    /// ファイル名（拡張子なし・小文字）が Side-by-Side を示唆するパターンか判定する。
    /// `RGBD` は除外して既存の `RGBDImageCodec` 経路を優先させる。
    public static func isLikelySBSFilename(_ lowerStem: String) -> Bool {
        if lowerStem.contains("rgbd") || lowerStem.contains("_depth") {
            return false
        }
        let markers = ["_sbs", "-sbs", " sbs", ".sbs", "_lr.", "_halfsbs", "_fullsbs"]
        if markers.contains(where: { lowerStem.contains($0) }) {
            return true
        }
        return lowerStem.hasSuffix("_lr") || lowerStem.hasSuffix("-lr")
    }

    /// HEIC / HEIF ファイルに左右 2 視点の空間写真（Stereo Group / 複数画像）が格納されているか軽量ヘッダ検査する。
    public static func isSpatialHEIC(url: URL) -> Bool {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return false }
        let count = CGImageSourceGetCount(src)
        guard count >= 2 else { return false }

        if let props = CGImageSourceCopyProperties(src, nil) as? [CFString: Any],
           let groups = props[kCGImagePropertyGroups] as? [[CFString: Any]] {
            for group in groups {
                if let type = group[kCGImagePropertyGroupType] as? String,
                   type == (kCGImagePropertyGroupTypeStereoPair as String) {
                    return true
                }
            }
        }
        return false
    }

    /// 入力 URL からステレオ左右ペアを抽出する。非ステレオまたは読み込み失敗時は `nil`。
    public static func extractStereoPair(url: URL) -> (kind: StereoSourceKind, left: CGImage, right: CGImage)? {
        let ext = url.pathExtension.lowercased()
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }

        // 1. MPO (2フレーム以上のステレオJPEG)
        if ext == "mpo" {
            let count = CGImageSourceGetCount(src)
            guard count >= 2,
                  let left = decodeOrientedCGImage(source: src, index: 0),
                  let right = decodeOrientedCGImage(source: src, index: 1) else {
                return nil
            }
            return (.mpo, left, right)
        }

        // 2. iPhone 空間写真 HEIC / HEIF
        if (ext == "heic" || ext == "heif"), isSpatialHEIC(url: url) {
            let (leftIdx, rightIdx) = resolveSpatialPairIndices(source: src)
            guard let left = decodeOrientedCGImage(source: src, index: leftIdx),
                  let right = decodeOrientedCGImage(source: src, index: rightIdx) else {
                return nil
            }
            return (.spatialHEIC, left, right)
        }

        // 3. Side-by-Side (SBS) 画像
        let stem = url.deletingPathExtension().lastPathComponent.lowercased()
        if isLikelySBSFilename(stem),
           let full = decodeOrientedCGImage(source: src, index: 0) {
            let halfW = full.width / 2
            let h = full.height
            guard halfW >= 32, h >= 32,
                  let left = full.cropping(to: CGRect(x: 0, y: 0, width: halfW, height: h)),
                  let right = full.cropping(to: CGRect(x: halfW, y: 0, width: halfW, height: h)) else {
                return nil
            }
            return (.sbs, left, right)
        }

        return nil
    }

    /// 入力 URL がステレオ画像（MPO / 空間写真 HEIC / SBS）であり、かつ WAFT-Stereo モデルが導入済みの場合に、
    /// 実測 16-bit 深度 PNG と左眼一時ファイル URL を返す。
    /// 条件を満たさない場合や信頼性ゲート不通過時は `nil` を返す（呼び出し側は通常の単眼 AI 経路へフォールバック）。
    public static func prepareTemporaryWAFTImportIfApplicable(
        url: URL,
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        releaseAfterInference: Bool = true
    ) -> ImportedPair? {
        guard isLikelyStereoInput(url: url) else { return nil }
        guard StudioStereoDepthModel.waftStereoDAv2S640FP16.isInstalled(preferredAppFolder: preferredAppFolder) else {
            return nil
        }
        guard let pair = extractStereoPair(url: url) else { return nil }

        let w = min(pair.left.width, pair.right.width)
        let h = min(pair.left.height, pair.right.height)
        guard w >= 32, h >= 32 else { return nil }

        guard let leftRGB = renderRGB8(image: pair.left, width: w, height: h),
              let rightRGB = renderRGB8(image: pair.right, width: w, height: h) else {
            return nil
        }

        let opts = StudioWAFTStereoOptions(
            computeMode: .autoHybrid,
            releaseAfterInference: releaseAfterInference
        )
        guard let waft = try? StudioWAFTStereoEngine.shared.estimateDisparity(
            leftRGB: leftRGB,
            rightRGB: rightRGB,
            width: w,
            height: h,
            preferredAppFolder: preferredAppFolder,
            options: opts
        ),
        waft.isReliable,
        waft.width > 0,
        waft.height > 0,
        waft.disparitySourcePx.count == waft.width * waft.height else {
            return nil
        }

        // 視差マップ (大きいほど手前) を [0, 1] にロバスト正規化して 16-bit 深度 PNG へエンコード
        let normalized = normalizeDisparityRobust(waft.disparitySourcePx)
        guard let depthPNG = RGBDImageCodec.encodeDisparityTo16BitPNG(
            values: normalized,
            width: waft.width,
            height: waft.height
        ) else {
            return nil
        }

        guard let colorPNG = RGBDImageCodec.encodeCGImageToPNGData(pair.left) else {
            return nil
        }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("StereoStudio_WAFTImports", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            let base = url.deletingPathExtension().lastPathComponent
            let colorURL = tempDir.appendingPathComponent("\(base)_L.png")
            try colorPNG.write(to: colorURL, options: .atomic)
            return ImportedPair(
                kind: pair.kind,
                colorFileURL: colorURL,
                depth16BitPNG: depthPNG,
                width: waft.width,
                height: waft.height,
                elapsedMs: waft.elapsedMs
            )
        } catch {
            return nil
        }
    }

    // MARK: - Helpers

    private static func resolveSpatialPairIndices(source: CGImageSource) -> (Int, Int) {
        if let props = CGImageSourceCopyProperties(source, nil) as? [CFString: Any],
           let groups = props[kCGImagePropertyGroups] as? [[CFString: Any]] {
            for group in groups {
                if let type = group[kCGImagePropertyGroupType] as? String,
                   type == (kCGImagePropertyGroupTypeStereoPair as String),
                   let left = group[kCGImagePropertyGroupImageIndexLeft] as? Int,
                   let right = group[kCGImagePropertyGroupImageIndexRight] as? Int {
                    return (left, right)
                }
            }
        }
        return (0, 1)
    }

    private static func decodeOrientedCGImage(source: CGImageSource, index: Int) -> CGImage? {
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, index, opts as CFDictionary)
            ?? CGImageSourceCreateImageAtIndex(source, index, nil)
    }

    private static func renderRGB8(image: CGImage, width: Int, height: Int) -> [UInt8]? {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return nil
        }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        let n = width * height
        for i in 0..<n {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return rgb
    }

    /// 視差配列を P1〜P99 のロバストレンジで `[0.0, 1.0]` に正規化する（大きいほど手前）。
    public static func normalizeDisparityRobust(_ disparity: [Float]) -> [Float] {
        var finite: [Float] = []
        finite.reserveCapacity(disparity.count / 4)
        for i in stride(from: 0, to: disparity.count, by: 4) {
            let v = disparity[i]
            if v.isFinite {
                finite.append(v)
            }
        }
        guard finite.count >= 16 else {
            return [Float](repeating: 0.0, count: disparity.count)
        }
        finite.sort()
        let lo = finite[Int(Double(finite.count - 1) * 0.01)]
        let hi = finite[Int(Double(finite.count - 1) * 0.99)]
        let span = max(1e-4, hi - lo)
        return disparity.map { v in
            guard v.isFinite else { return 0.0 }
            return min(1.0, max(0.0, (v - lo) / span))
        }
    }
}

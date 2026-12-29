import CoreML
import CoreVideo
import Foundation

public extension StudioDepthConvention {
    /// `0.0 = 奥（最遠背景） 〜 1.0 = 手前（最近接前景）`（ViewStereo / StudioVideoDepthSynthesizer）
    static var nearIsOne: StudioDepthConvention { .disparityNearHigh }
    /// `0.0 = 手前（最近接前景） 〜 1.0 = 奥（最遠背景）`（DepthStereo / PanorStereo DepthMeshRenderer）
    static var nearIsZero: StudioDepthConvention { .depthNearLow }
}

/// ソース空間クリーンプレート（背景インペイント＋多層前景検出）生成オプション
public struct StudioCleanPlateOptions: Sendable, Equatable {
    public var useLaMa: Bool
    public var depthConvention: StudioDepthConvention
    public var isEquirectangular: Bool
    public var highResTileMode: Bool
    public var preferredAppFolder: String
    public var halfBaselinePx: Float?
    public var depthGamma: Double
    public var depthContrast: Double

    public init(
        useLaMa: Bool = true,
        depthConvention: StudioDepthConvention = .nearIsOne,
        isEquirectangular: Bool = false,
        highResTileMode: Bool = false,
        preferredAppFolder: String = "ViewStereo",
        halfBaselinePx: Float? = nil,
        depthGamma: Double = 1.0,
        depthContrast: Double = 0.0
    ) {
        self.useLaMa = useLaMa
        self.depthConvention = depthConvention
        self.isEquirectangular = isEquirectangular
        self.highResTileMode = highResTileMode
        self.preferredAppFolder = preferredAppFolder
        self.halfBaselinePx = halfBaselinePx
        self.depthGamma = depthGamma
        self.depthContrast = depthContrast
    }
}

/// ソース空間クリーンプレート生成結果（不要な 4K CPU 配列確保を避け、作業解像度で返す）
public struct StudioCleanPlateResult: Sendable {
    public let width: Int
    public let height: Int
    /// クリーン背景 RGB (`width * height * 3`)
    public let backgroundRGB: [UInt8]
    /// 入力の `depthConvention` に揃えた補完済み背景深度 (`width * height`)
    public let backgroundDepth: [Float]
    /// ハロー切除のため膨張済みの背景インペイントマスク (`width * height`, 0 or 255)
    public let holeMask: [UInt8]
    /// 深度段差伝播による多層前景検出マスク（膨張前, `width * height`, 0 or 255）
    public let foregroundMask: [UInt8]
    /// 実際に LaMa CoreML が使用されたか（未導入時や無効時は `false` で Push-Pull フォールバック）
    public let usedLaMa: Bool

    public init(
        width: Int,
        height: Int,
        backgroundRGB: [UInt8],
        backgroundDepth: [Float],
        holeMask: [UInt8],
        foregroundMask: [UInt8],
        usedLaMa: Bool
    ) {
        self.width = width
        self.height = height
        self.backgroundRGB = backgroundRGB
        self.backgroundDepth = backgroundDepth
        self.holeMask = holeMask
        self.foregroundMask = foregroundMask
        self.usedLaMa = usedLaMa
    }
}

/// Stereo Studio 全アプリ共通のソース空間背景クリーンプレート生成エンジン。
///
/// 深度段差伝播（左→右・右→左 2パス）による多層前景自動検出と、`LaMa.mlmodelc`（Core ML FFC、`.cpuAndGPU`）
/// および 2D マルチスケール Push-Pull ピラミッド（背景深度補完＋LaMa 未導入時フォールバック）を統合提供する。
public final class StudioCleanPlateGenerator: @unchecked Sendable {
    private static let lock = NSLock()
    private static var cachedLaMaModel: MLModel?
    private static var didAttemptLaMaLoad = false

    private struct CacheEntry {
        let key: UInt64
        let result: StudioCleanPlateResult
    }
    private static var cacheEntries: [CacheEntry] = []
    private static let maxCacheEntries = 2

    /// キャッシュ済みのクリーンプレートと LaMa モデル参照を解放する
    public static func clearCache(releaseModel: Bool = false) {
        lock.lock()
        cacheEntries.removeAll()
        if releaseModel {
            cachedLaMaModel = nil
            didAttemptLaMaLoad = false
        }
        lock.unlock()
    }

    /// キャッシュ済みの LaMa Core ML モデルおよびクリーンプレート結果を即座に解放する（スレッドセーフ）
    public static func releaseCachedModel() {
        clearCache(releaseModel: true)
    }

    internal static var hasCachedLaMaModel: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cachedLaMaModel != nil
    }

    private static func resolveLaMaModel(preferredAppFolder: String) -> MLModel? {
        lock.lock()
        if let m = cachedLaMaModel {
            lock.unlock()
            return m
        }
        if didAttemptLaMaLoad {
            lock.unlock()
            return nil
        }
        didAttemptLaMaLoad = true
        lock.unlock()

        let candidates = [
            "Models/LaMa.mlmodelc",
            "Models/LaMa.mlpackage"
        ]
        var foundURL: URL? = nil
        for subpath in candidates {
            if let hit = StudioModelLocator.locateExistingItem(
                relativeSubpath: subpath,
                preferredAppFolder: preferredAppFolder
            ) {
                foundURL = hit.url
                break
            }
        }
        guard let url = foundURL else { return nil }

        do {
            let compiledURL: URL
            if url.pathExtension.lowercased() == "mlmodelc" {
                compiledURL = url
            } else {
                let cacheDir = FileManager.default.temporaryDirectory
                    .appendingPathComponent("StereoStudioModelCache", isDirectory: true)
                try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
                compiledURL = cacheDir.appendingPathComponent("LaMa.mlmodelc", isDirectory: true)
                if !FileManager.default.fileExists(atPath: compiledURL.path) {
                    let temp = try MLModel.compileModel(at: url)
                    try? FileManager.default.removeItem(at: compiledURL)
                    try FileManager.default.moveItem(at: temp, to: compiledURL)
                }
            }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndGPU
            let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
            lock.lock()
            cachedLaMaModel = model
            lock.unlock()
            return model
        } catch {
            print("[StudioCleanPlateGenerator] LaMa CoreML load failed: \(error.localizedDescription)")
            return nil
        }
    }

    private static func inpaintColorWithLaMa(
        workRGB: [Float],
        holeMask: [UInt8],
        workW: Int,
        workH: Int,
        preferredAppFolder: String
    ) -> [UInt8]? {
        guard let model = resolveLaMaModel(preferredAppFolder: preferredAppFolder) else { return nil }
        return runSingleLaMaInference(
            model: model,
            workRGB: workRGB,
            holeMask: holeMask,
            workW: workW,
            workH: workH
        )
    }

    private static func runSingleLaMaInference(
        model: MLModel,
        workRGB: [Float],
        holeMask: [UInt8],
        workW: Int,
        workH: Int
    ) -> [UInt8]? {
        let lamaSize = 800

        var imgPB: CVPixelBuffer? = nil
        var mskPB: CVPixelBuffer? = nil
        guard CVPixelBufferCreate(kCFAllocatorDefault, lamaSize, lamaSize, kCVPixelFormatType_32BGRA, nil, &imgPB) == kCVReturnSuccess,
              CVPixelBufferCreate(kCFAllocatorDefault, lamaSize, lamaSize, kCVPixelFormatType_OneComponent8, nil, &mskPB) == kCVReturnSuccess,
              let imageBuffer = imgPB,
              let maskBuffer = mskPB else {
            return nil
        }

        let scale = min(Double(lamaSize) / Double(workW), Double(lamaSize) / Double(workH))
        let fitW = min(max(Int((Double(workW) * scale).rounded()), 1), lamaSize)
        let fitH = min(max(Int((Double(workH) * scale).rounded()), 1), lamaSize)
        let offX = (lamaSize - fitW) / 2
        let offY = (lamaSize - fitH) / 2

        CVPixelBufferLockBaseAddress(imageBuffer, [])
        CVPixelBufferLockBaseAddress(maskBuffer, [])
        let imgBpr = CVPixelBufferGetBytesPerRow(imageBuffer)
        let mskBpr = CVPixelBufferGetBytesPerRow(maskBuffer)
        guard let imgBase = CVPixelBufferGetBaseAddress(imageBuffer)?.assumingMemoryBound(to: UInt8.self),
              let mskBase = CVPixelBufferGetBaseAddress(maskBuffer)?.assumingMemoryBound(to: UInt8.self) else {
            CVPixelBufferUnlockBaseAddress(imageBuffer, [])
            CVPixelBufferUnlockBaseAddress(maskBuffer, [])
            return nil
        }

        for ly in 0..<lamaSize {
            let isInsideY = (ly >= offY && ly < offY + fitH)
            let clpLy = min(max(ly, offY), offY + fitH - 1)
            let wy = min(workH - 1, max(0, Int(((Double(clpLy - offY) + 0.5) / Double(fitH)) * Double(workH))))
            let wRow = wy * workW
            let iRow = ly * imgBpr
            let mRow = ly * mskBpr

            for lx in 0..<lamaSize {
                let isInsideX = (lx >= offX && lx < offX + fitW)
                let clpLx = min(max(lx, offX), offX + fitW - 1)
                let wx = min(workW - 1, max(0, Int(((Double(clpLx - offX) + 0.5) / Double(fitW)) * Double(workW))))
                let srcIdx = (wRow + wx) * 3
                let iOff = iRow + lx * 4
                let mOff = mRow + lx

                imgBase[iOff + 0] = UInt8(clamping: Int(workRGB[srcIdx + 2].rounded())) // B
                imgBase[iOff + 1] = UInt8(clamping: Int(workRGB[srcIdx + 1].rounded())) // G
                imgBase[iOff + 2] = UInt8(clamping: Int(workRGB[srcIdx + 0].rounded())) // R
                imgBase[iOff + 3] = 255

                if isInsideX && isInsideY {
                    mskBase[mOff] = (holeMask[wRow + wx] != 0) ? 255 : 0
                } else {
                    mskBase[mOff] = 0
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(imageBuffer, [])
        CVPixelBufferUnlockBaseAddress(maskBuffer, [])

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: imageBuffer),
            "mask": MLFeatureValue(pixelBuffer: maskBuffer)
        ]),
        let pred = try? model.prediction(from: provider),
        let outPB = pred.featureValue(for: "output")?.imageBufferValue else {
            return nil
        }

        CVPixelBufferLockBaseAddress(outPB, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(outPB, .readOnly) }
        let outBpr = CVPixelBufferGetBytesPerRow(outPB)
        guard let outBase = CVPixelBufferGetBaseAddress(outPB)?.assumingMemoryBound(to: UInt8.self) else {
            return nil
        }

        var outRGB = [UInt8](repeating: 0, count: workW * workH * 3)
        for wy in 0..<workH {
            let ly = min(lamaSize - 1, max(0, offY + Int(((Double(wy) + 0.5) / Double(workH)) * Double(fitH))))
            let oRow = outBase + ly * outBpr
            let dRow = wy * workW
            for wx in 0..<workW {
                let lx = min(lamaSize - 1, max(0, offX + Int(((Double(wx) + 0.5) / Double(workW)) * Double(fitW))))
                let sOff = lx * 4
                let dOff = (dRow + wx) * 3
                outRGB[dOff + 0] = oRow[sOff + 2] // R
                outRGB[dOff + 1] = oRow[sOff + 1] // G
                outRGB[dOff + 2] = oRow[sOff + 0] // B
            }
        }
        return outRGB
    }

    /// タイル分割開始位置を最小タイル数・均等オーバーラップで算出する
    internal static func computeTileStarts(total: Int, tileSize: Int, overlap: Int) -> [Int] {
        guard total > tileSize, tileSize > overlap else { return [0] }
        let effectiveStride = max(1, tileSize - overlap)
        let count = max(2, Int(ceil(Double(total - overlap) / Double(effectiveStride))))
        let span = total - tileSize
        var starts: [Int] = []
        starts.reserveCapacity(count)
        for i in 0..<count {
            let pos = (i == count - 1) ? span : Int((Double(span) * Double(i) / Double(count - 1)).rounded())
            if starts.last != pos {
                starts.append(pos)
            }
        }
        return starts
    }

    /// 2 パス階層型 ROI タイル高解像度インペインティング（Pass A グローバルベース ＋ Pass B 穴あり ROI タイル精細化）。
    /// - テスト容易性のためインペイント実行関数を注入可能に分離している。
    /// - Returns: 合成済み高解像度 RGB と、実際に推論されたアクティブ ROI タイル数。
    internal static func runTiledInpainting(
        workRGB: [Float],
        holeMask: [UInt8],
        workW: Int,
        workH: Int,
        globalBaseRGB: [UInt8],
        tileSize: Int = 800,
        overlap: Int = 128,
        maxTileHoleRatio: Double = 0.75,
        inpaintTile: (_ tileRGB: [Float], _ tileMask: [UInt8], _ tw: Int, _ th: Int) -> [UInt8]?
    ) -> (rgb: [UInt8], activeTileCount: Int, guardedHugeHoleTileCount: Int) {
        let workCount = workW * workH
        guard workCount > 0,
              workRGB.count >= workCount * 3,
              holeMask.count >= workCount,
              globalBaseRGB.count >= workCount * 3 else {
            return (globalBaseRGB, 0, 0)
        }

        let xStarts = computeTileStarts(total: workW, tileSize: tileSize, overlap: overlap)
        let yStarts = computeTileStarts(total: workH, tileSize: tileSize, overlap: overlap)

        var accumR = [Float](repeating: 0, count: workCount)
        var accumG = [Float](repeating: 0, count: workCount)
        var accumB = [Float](repeating: 0, count: workCount)
        var accumW = [Float](repeating: 0, count: workCount)

        var activeTileCount = 0
        var guardedHugeHoleTileCount = 0

        @inline(__always)
        func smoothstep01(_ x: Float) -> Float {
            let t = min(1.0, max(0.0, x))
            return t * t * (3.0 - 2.0 * t)
        }

        for y0 in yStarts {
            let th = min(tileSize, workH - y0)
            let hasTopNeighbor = y0 > 0
            let hasBottomNeighbor = (y0 + th) < workH
            let featherY = Float(max(1, min(overlap, th / 3)))

            for x0 in xStarts {
                let tw = min(tileSize, workW - x0)
                let tilePixels = tw * th
                var tileHoleCount = 0
                for ty in 0..<th {
                    let rowOff = (y0 + ty) * workW + x0
                    for tx in 0..<tw {
                        if holeMask[rowOff + tx] != 0 {
                            tileHoleCount += 1
                        }
                    }
                }

                // 穴が 1 画素も無いタイルは推論を完全スキップ（ROI 最適化）
                if tileHoleCount == 0 {
                    continue
                }

                let holeRatio = Double(tileHoleCount) / Double(max(1, tilePixels))
                let tileOutRGB: [UInt8]

                if holeRatio > maxTileHoleRatio {
                    // 巨大穴ガード: タイル内の背景コンテキストが不足する場合は Pass A グローバルベースをシームレス採用
                    guardedHugeHoleTileCount += 1
                    var fallback = [UInt8](repeating: 0, count: tilePixels * 3)
                    for ty in 0..<th {
                        let sRow = (y0 + ty) * workW + x0
                        let dRow = ty * tw
                        for tx in 0..<tw {
                            let s = (sRow + tx) * 3
                            let d = (dRow + tx) * 3
                            fallback[d + 0] = globalBaseRGB[s + 0]
                            fallback[d + 1] = globalBaseRGB[s + 1]
                            fallback[d + 2] = globalBaseRGB[s + 2]
                        }
                    }
                    tileOutRGB = fallback
                } else {
                    var tileRGB = [Float](repeating: 0, count: tilePixels * 3)
                    var tileMask = [UInt8](repeating: 0, count: tilePixels)
                    for ty in 0..<th {
                        let sRow = (y0 + ty) * workW + x0
                        let dRow = ty * tw
                        for tx in 0..<tw {
                            let sIdx = sRow + tx
                            let dIdx = dRow + tx
                            tileRGB[dIdx * 3 + 0] = workRGB[sIdx * 3 + 0]
                            tileRGB[dIdx * 3 + 1] = workRGB[sIdx * 3 + 1]
                            tileRGB[dIdx * 3 + 2] = workRGB[sIdx * 3 + 2]
                            tileMask[dIdx] = holeMask[sIdx]
                        }
                    }

                    if let inferred = inpaintTile(tileRGB, tileMask, tw, th),
                       inferred.count >= tilePixels * 3 {
                        tileOutRGB = inferred
                        activeTileCount += 1
                    } else {
                        // 個別タイル失敗時も Pass A グローバルベースへ安全フォールバック
                        var fallback = [UInt8](repeating: 0, count: tilePixels * 3)
                        for ty in 0..<th {
                            let sRow = (y0 + ty) * workW + x0
                            let dRow = ty * tw
                            for tx in 0..<tw {
                                let s = (sRow + tx) * 3
                                let d = (dRow + tx) * 3
                                fallback[d + 0] = globalBaseRGB[s + 0]
                                fallback[d + 1] = globalBaseRGB[s + 1]
                                fallback[d + 2] = globalBaseRGB[s + 2]
                            }
                        }
                        tileOutRGB = fallback
                    }
                }

                let hasLeftNeighbor = x0 > 0
                let hasRightNeighbor = (x0 + tw) < workW
                let featherX = Float(max(1, min(overlap, tw / 3)))

                var weightX = [Float](repeating: 1.0, count: tw)
                for tx in 0..<tw {
                    var wx: Float = 1.0
                    if hasLeftNeighbor && Float(tx) < featherX {
                        wx *= smoothstep01((Float(tx) + 0.5) / featherX)
                    }
                    if hasRightNeighbor && Float(tw - 1 - tx) < featherX {
                        wx *= smoothstep01((Float(tw - 1 - tx) + 0.5) / featherX)
                    }
                    weightX[tx] = max(1e-4, wx)
                }

                for ty in 0..<th {
                    var wy: Float = 1.0
                    if hasTopNeighbor && Float(ty) < featherY {
                        wy *= smoothstep01((Float(ty) + 0.5) / featherY)
                    }
                    if hasBottomNeighbor && Float(th - 1 - ty) < featherY {
                        wy *= smoothstep01((Float(th - 1 - ty) + 0.5) / featherY)
                    }
                    let wyClamped = max(1e-4, wy)

                    let dstRow = (y0 + ty) * workW + x0
                    let srcRow = ty * tw
                    for tx in 0..<tw {
                        let w = weightX[tx] * wyClamped
                        let dIdx = dstRow + tx
                        let sOff = (srcRow + tx) * 3
                        accumR[dIdx] += Float(tileOutRGB[sOff + 0]) * w
                        accumG[dIdx] += Float(tileOutRGB[sOff + 1]) * w
                        accumB[dIdx] += Float(tileOutRGB[sOff + 2]) * w
                        accumW[dIdx] += w
                    }
                }
            }
        }

        // 最終合成: 非穴画素は高解像度 workRGB を 100% 無劣化保持し、穴画素のみタイル合成結果を適用
        var outRGB = [UInt8](repeating: 0, count: workCount * 3)
        for i in 0..<workCount {
            let off = i * 3
            if holeMask[i] == 0 {
                outRGB[off + 0] = UInt8(clamping: Int(workRGB[off + 0].rounded()))
                outRGB[off + 1] = UInt8(clamping: Int(workRGB[off + 1].rounded()))
                outRGB[off + 2] = UInt8(clamping: Int(workRGB[off + 2].rounded()))
            } else if accumW[i] > 1e-6 {
                let inv = 1.0 / accumW[i]
                outRGB[off + 0] = UInt8(clamping: Int((accumR[i] * inv).rounded()))
                outRGB[off + 1] = UInt8(clamping: Int((accumG[i] * inv).rounded()))
                outRGB[off + 2] = UInt8(clamping: Int((accumB[i] * inv).rounded()))
            } else {
                outRGB[off + 0] = globalBaseRGB[off + 0]
                outRGB[off + 1] = globalBaseRGB[off + 1]
                outRGB[off + 2] = globalBaseRGB[off + 2]
            }
        }
        return (outRGB, activeTileCount, guardedHugeHoleTileCount)
    }

    private static func inpaintHighResTiledWithLaMa(
        workRGB: [Float],
        holeMask: [UInt8],
        workW: Int,
        workH: Int,
        preferredAppFolder: String
    ) -> [UInt8]? {
        guard let model = resolveLaMaModel(preferredAppFolder: preferredAppFolder) else { return nil }

        // Pass A: グローバル 800px LaMa 推論（大域構造・巨大前景裏側の安定ベース）
        guard let globalBase = runSingleLaMaInference(
            model: model,
            workRGB: workRGB,
            holeMask: holeMask,
            workW: workW,
            workH: workH
        ) else {
            return nil
        }

        // 作業解像度が 800px 以下なら単一パスで 1:1 解像度推論済みのため即返却
        if max(workW, workH) <= 800 {
            return globalBase
        }

        // Pass B: 穴ありアクティブ ROI タイルのみ 1:1 解像度（800×800, 128px オーバーラップ）で高精細リファイン
        let tiled = runTiledInpainting(
            workRGB: workRGB,
            holeMask: holeMask,
            workW: workW,
            workH: workH,
            globalBaseRGB: globalBase,
            tileSize: 800,
            overlap: 128,
            maxTileHoleRatio: 0.75
        ) { tileRGB, tileMask, tw, th in
            runSingleLaMaInference(
                model: model,
                workRGB: tileRGB,
                holeMask: tileMask,
                workW: tw,
                workH: th
            )
        }
        return tiled.rgb
    }

    private static func computeCacheKey(
        baseRGB: [UInt8],
        width: Int,
        height: Int,
        depthMap: [Float],
        depthW: Int,
        depthH: Int,
        options: StudioCleanPlateOptions
    ) -> UInt64 {
        var h: UInt64 = 1469598103934665603
        func mix(_ v: UInt64) {
            h ^= v
            h &*= 1099511628211
        }
        mix(UInt64(width))
        mix(UInt64(height))
        mix(UInt64(depthW))
        mix(UInt64(depthH))
        mix(options.useLaMa ? 1 : 0)
        mix(options.depthConvention == .nearIsOne ? 1 : 2)
        mix(options.isEquirectangular ? 1 : 0)
        mix(options.highResTileMode ? 1 : 0)
        mix(UInt64(bitPattern: Int64((options.depthGamma * 1000.0).rounded())))
        mix(UInt64(bitPattern: Int64((options.depthContrast * 1000.0).rounded())))

        let rgbStep = max(1, baseRGB.count / 64)
        var i = 0
        while i < baseRGB.count {
            mix(UInt64(baseRGB[i]))
            i += rgbStep
        }
        let dStep = max(1, depthMap.count / 64)
        var j = 0
        while j < depthMap.count {
            mix(UInt64(depthMap[j].bitPattern))
            j += dStep
        }
        return h
    }

    /// 24-bit RGB バッファと深度マップからソース空間の背景クリーンプレートを生成する。
    /// - Parameters:
    ///   - baseRGB: 24-bit RGB (`width * height * 3`)
    ///   - width: 元画像幅
    ///   - height: 元画像高さ
    ///   - depthMap: 深度または視差マップ (`depthW * depthH`)
    ///   - depthW: 深度マップ幅
    ///   - depthH: 深度マップ高さ
    ///   - options: 深度規約・LaMa 利用可否等のオプション
    /// - Returns: 作業解像度（最大長辺 800px / 512px）のクリーンプレート一式
    public static func generate(
        baseRGB: [UInt8],
        width: Int,
        height: Int,
        depthMap: [Float],
        depthW: Int,
        depthH: Int,
        options: StudioCleanPlateOptions = StudioCleanPlateOptions()
    ) -> StudioCleanPlateResult {
        guard width > 0, height > 0, depthW > 0, depthH > 0,
              baseRGB.count >= width * height * 3,
              depthMap.count >= depthW * depthH else {
            return StudioCleanPlateResult(
                width: max(1, width),
                height: max(1, height),
                backgroundRGB: [],
                backgroundDepth: [],
                holeMask: [],
                foregroundMask: [],
                usedLaMa: false
            )
        }

        let cacheKey = computeCacheKey(
            baseRGB: baseRGB,
            width: width,
            height: height,
            depthMap: depthMap,
            depthW: depthW,
            depthH: depthH,
            options: options
        )

        lock.lock()
        if let idx = cacheEntries.firstIndex(where: { $0.key == cacheKey }) {
            let entry = cacheEntries.remove(at: idx)
            cacheEntries.append(entry)
            lock.unlock()
            return entry.result
        }
        lock.unlock()

        let maxDim = max(width, height)
        let targetMax: Float
        if options.highResTileMode {
            targetMax = options.useLaMa ? 1600.0 : 1024.0
        } else {
            targetMax = options.useLaMa ? 800.0 : 512.0
        }
        let scale: Float = maxDim > Int(targetMax) ? (targetMax / Float(maxDim)) : 1.0
        let baseW = max(16, Int((Float(width) * scale).rounded()))
        let workH = max(16, Int((Float(height) * scale).rounded()))
        // 360° Equirectangular モード時は左右 12% の循環パディングを付与し、経度 ±180° を跨ぐ前景・背景の連続性を保証
        let padX: Int = options.isEquirectangular
            ? max(8, min(baseW / 4, Int((Float(baseW) * 0.12).rounded())))
            : 0
        let workW = baseW + padX * 2
        let workCount = workW * workH

        let halfBaseline = options.halfBaselinePx ?? (Float(width) * 0.015)
        let invertInput = (options.depthConvention == .nearIsZero)

        // 1. 作業グリッドへ RGB と正規化視差（内部統一規約: 0.0=奥, 1.0=手前）をダウンサンプル（360°時は左右循環）
        var workRGB = [Float](repeating: 0, count: workCount * 3)
        var workDisp = [Float](repeating: 0, count: workCount)

        for wy in 0..<workH {
            let iy = min(height - 1, Int((Float(wy) + 0.5) * Float(height) / Float(workH)))
            let v = (Float(wy) + 0.5) / Float(workH)
            let dgy = v * Float(depthH) - 0.5
            let dy0 = max(0, min(depthH - 1, Int(floor(dgy))))
            let dy1 = min(depthH - 1, dy0 + 1)
            let fy = max(0, min(1, dgy - Float(dy0)))
            let wRow = wy * workW
            let iRow = iy * width

            for wx in 0..<workW {
                let origWx = (padX > 0) ? (((wx - padX) % baseW + baseW) % baseW) : wx
                let ix = min(width - 1, Int((Float(origWx) + 0.5) * Float(width) / Float(baseW)))
                let srcIdx = (iRow + ix) * 3
                let dstIdx = (wRow + wx) * 3
                workRGB[dstIdx] = Float(baseRGB[srcIdx])
                workRGB[dstIdx + 1] = Float(baseRGB[srcIdx + 1])
                workRGB[dstIdx + 2] = Float(baseRGB[srcIdx + 2])

                let u = (Float(origWx) + 0.5) / Float(baseW)
                let dgx = u * Float(depthW) - 0.5
                let dx0 = max(0, min(depthW - 1, Int(floor(dgx))))
                let dx1 = min(depthW - 1, dx0 + 1)
                let fx = max(0, min(1, dgx - Float(dx0)))

                let d00 = depthMap[dy0 * depthW + dx0]
                let d10 = depthMap[dy0 * depthW + dx1]
                let d01 = depthMap[dy1 * depthW + dx0]
                let d11 = depthMap[dy1 * depthW + dx1]
                var rawD = ((d00 * (1 - fx) + d10 * fx) * (1 - fy)) + ((d01 * (1 - fx) + d11 * fx) * fy)
                rawD = min(1.0, max(0.0, rawD))
                var d = invertInput ? (1.0 - rawD) : rawD
                if abs(options.depthGamma - 1.0) > 0.01 {
                    d = pow(max(0.0001, d), Float(1.0 / max(0.2, options.depthGamma)))
                }
                if abs(options.depthContrast) > 0.01 {
                    let s = d * d * (3.0 - 2.0 * d)
                    d = (1.0 - Float(options.depthContrast)) * d + Float(options.depthContrast) * s
                }
                workDisp[wRow + wx] = min(1.0, max(0.0, d))
            }
        }

        // 2. 深度段差伝播（左→右・右→左 2パス）により、多層前景オクルーダーを幅制限なく自動検出
        var fgMask = [UInt8](repeating: 0, count: workCount)
        let cliffStep: Float = 0.045
        let occluderDelta: Float = 0.055
        let rShift = max(4, min(32, Int(ceil(halfBaseline * scale * 1.25))))

        for wy in 0..<workH {
            let row = wy * workW

            var inFG = false
            var bgRef: Float = workDisp[row]
            for wx in 1..<workW {
                let dPrev = workDisp[row + wx - 1]
                let dCur = workDisp[row + wx]
                if !inFG {
                    if dCur - dPrev > cliffStep {
                        inFG = true
                        bgRef = dPrev
                        fgMask[row + wx] = 255
                    }
                } else {
                    if dCur <= bgRef + occluderDelta {
                        inFG = false
                    } else {
                        fgMask[row + wx] = 255
                    }
                }
            }

            inFG = false
            bgRef = workDisp[row + workW - 1]
            for wx in stride(from: workW - 2, through: 0, by: -1) {
                let dPrev = workDisp[row + wx + 1]
                let dCur = workDisp[row + wx]
                if !inFG {
                    if dCur - dPrev > cliffStep {
                        inFG = true
                        bgRef = dPrev
                        fgMask[row + wx] = 255
                    }
                } else {
                    if dCur <= bgRef + occluderDelta {
                        inFG = false
                    } else {
                        fgMask[row + wx] = 255
                    }
                }
            }

            for wx in 0..<workW {
                if fgMask[row + wx] != 0 { continue }
                let d0 = workDisp[row + wx]
                var localMin = d0
                let x0 = max(0, wx - rShift)
                let x1 = min(workW - 1, wx + rShift)
                for sx in x0...x1 {
                    let ds = workDisp[row + sx]
                    if ds < localMin { localMin = ds }
                }
                if d0 > localMin + occluderDelta * 1.4 {
                    fgMask[row + wx] = 255
                }
            }
        }

        // 3. 分離型ダイレーション（半径 2〜4px）で前景周囲のハロー帯域をクリーンプレートから切除
        let dilateR = max(2, min(4, Int(ceil(Float(workW) / 260.0))))
        var tempMask = [UInt8](repeating: 0, count: workCount)
        var holeMask = [UInt8](repeating: 0, count: workCount)

        for wy in 0..<workH {
            let row = wy * workW
            for wx in 0..<workW {
                if fgMask[row + wx] != 0 {
                    let x0 = max(0, wx - dilateR)
                    let x1 = min(workW - 1, wx + dilateR)
                    for tx in x0...x1 { tempMask[row + tx] = 255 }
                }
            }
        }
        for wy in 0..<workH {
            let y0 = max(0, wy - dilateR)
            let y1 = min(workH - 1, wy + dilateR)
            let row = wy * workW
            for wx in 0..<workW {
                if tempMask[row + wx] != 0 {
                    for ty in y0...y1 { holeMask[ty * workW + wx] = 255 }
                }
            }
        }

        // 4. 2D マルチスケール Push-Pull ピラミッドで背景 RGB と背景深度を同時に補完
        struct PPNode {
            var r: Float = 0
            var g: Float = 0
            var b: Float = 0
            var d: Float = 0
            var w: Float = 0
        }

        var levels: [(w: Int, h: Int, data: [PPNode])] = []
        var base = [PPNode](repeating: PPNode(), count: workCount)
        var sumR: Float = 0, sumG: Float = 0, sumB: Float = 0, sumD: Float = 0, sumW: Float = 0
        var holeCount = 0

        for i in 0..<workCount {
            if holeMask[i] == 0 {
                let r = workRGB[i * 3]
                let g = workRGB[i * 3 + 1]
                let b = workRGB[i * 3 + 2]
                let d = workDisp[i]
                base[i] = PPNode(r: r, g: g, b: b, d: d, w: 1.0)
                sumR += r; sumG += g; sumB += b; sumD += d; sumW += 1.0
            } else {
                holeCount += 1
            }
        }

        if sumW < 1.0 {
            let outCount = baseW * workH
            var outRGB = [UInt8](repeating: 0, count: outCount * 3)
            var outDepth = [Float](repeating: 0, count: outCount)
            var outHole = [UInt8](repeating: 0, count: outCount)
            var outFG = [UInt8](repeating: 0, count: outCount)
            for wy in 0..<workH {
                let extRow = wy * workW
                let outRow = wy * baseW
                for x in 0..<baseW {
                    let sIdx = extRow + padX + x
                    let dIdx = outRow + x
                    outRGB[dIdx * 3 + 0] = UInt8(clamping: Int(workRGB[sIdx * 3 + 0].rounded()))
                    outRGB[dIdx * 3 + 1] = UInt8(clamping: Int(workRGB[sIdx * 3 + 1].rounded()))
                    outRGB[dIdx * 3 + 2] = UInt8(clamping: Int(workRGB[sIdx * 3 + 2].rounded()))
                    let disp = workDisp[sIdx]
                    outDepth[dIdx] = invertInput ? (1.0 - disp) : disp
                    outHole[dIdx] = holeMask[sIdx]
                    outFG[dIdx] = fgMask[sIdx]
                }
            }
            return StudioCleanPlateResult(
                width: baseW,
                height: workH,
                backgroundRGB: outRGB,
                backgroundDepth: outDepth,
                holeMask: outHole,
                foregroundMask: outFG,
                usedLaMa: false
            )
        }

        let avgNode = PPNode(r: sumR / sumW, g: sumG / sumW, b: sumB / sumW, d: sumD / sumW, w: 1.0)
        levels.append((workW, workH, base))

        var curW = workW
        var curH = workH
        while curW > 1 || curH > 1 {
            let nextW = max(1, (curW + 1) / 2)
            let nextH = max(1, (curH + 1) / 2)
            let prev = levels.last!.data
            var next = [PPNode](repeating: PPNode(), count: nextW * nextH)

            for ny in 0..<nextH {
                let py0 = ny * 2
                let py1 = min(curH - 1, py0 + 1)
                for nx in 0..<nextW {
                    let px0 = nx * 2
                    let px1 = min(curW - 1, px0 + 1)
                    let n00 = prev[py0 * curW + px0]
                    let n10 = prev[py0 * curW + px1]
                    let n01 = prev[py1 * curW + px0]
                    let n11 = prev[py1 * curW + px1]
                    let wSum = n00.w + n10.w + n01.w + n11.w
                    if wSum > 1e-6 {
                        let inv = 1.0 / wSum
                        next[ny * nextW + nx] = PPNode(
                            r: (n00.r * n00.w + n10.r * n10.w + n01.r * n01.w + n11.r * n11.w) * inv,
                            g: (n00.g * n00.w + n10.g * n10.w + n01.g * n01.w + n11.g * n11.w) * inv,
                            b: (n00.b * n00.w + n10.b * n10.w + n01.b * n01.w + n11.b * n11.w) * inv,
                            d: (n00.d * n00.w + n10.d * n10.w + n01.d * n01.w + n11.d * n11.w) * inv,
                            w: min(1.0, wSum * 0.5)
                        )
                    }
                }
            }
            levels.append((nextW, nextH, next))
            curW = nextW
            curH = nextH
        }

        let topIdx = levels.count - 1
        for i in 0..<levels[topIdx].data.count {
            if levels[topIdx].data[i].w <= 1e-6 {
                levels[topIdx].data[i] = avgNode
            }
        }

        for lvl in stride(from: topIdx - 1, through: 0, by: -1) {
            let cw = levels[lvl + 1].w
            let ch = levels[lvl + 1].h
            let coarse = levels[lvl + 1].data
            let fw = levels[lvl].w
            let fh = levels[lvl].h
            var fine = levels[lvl].data

            for fy in 0..<fh {
                let cyF = (Float(fy) + 0.5) * Float(ch) / Float(fh) - 0.5
                let cy0 = max(0, min(ch - 1, Int(floor(cyF))))
                let cy1 = min(ch - 1, cy0 + 1)
                let wy = max(0, min(1, cyF - Float(cy0)))
                let fRow = fy * fw

                for fx in 0..<fw {
                    let fIdx = fRow + fx
                    if fine[fIdx].w >= 0.99 { continue }

                    let cxF = (Float(fx) + 0.5) * Float(cw) / Float(fw) - 0.5
                    let cx0 = max(0, min(cw - 1, Int(floor(cxF))))
                    let cx1 = min(cw - 1, cx0 + 1)
                    let wx = max(0, min(1, cxF - Float(cx0)))

                    let c00 = coarse[cy0 * cw + cx0]
                    let c10 = coarse[cy0 * cw + cx1]
                    let c01 = coarse[cy1 * cw + cx0]
                    let c11 = coarse[cy1 * cw + cx1]

                    let w00 = (1 - wx) * (1 - wy)
                    let w10 = wx * (1 - wy)
                    let w01 = (1 - wx) * wy
                    let w11 = wx * wy

                    let upR = c00.r * w00 + c10.r * w10 + c01.r * w01 + c11.r * w11
                    let upG = c00.g * w00 + c10.g * w10 + c01.g * w01 + c11.g * w11
                    let upB = c00.b * w00 + c10.b * w10 + c01.b * w01 + c11.b * w11
                    let upD = c00.d * w00 + c10.d * w10 + c01.d * w01 + c11.d * w11

                    let alpha = fine[fIdx].w
                    fine[fIdx] = PPNode(
                        r: fine[fIdx].r * alpha + upR * (1 - alpha),
                        g: fine[fIdx].g * alpha + upG * (1 - alpha),
                        b: fine[fIdx].b * alpha + upB * (1 - alpha),
                        d: fine[fIdx].d * alpha + upD * (1 - alpha),
                        w: 1.0
                    )
                }
            }
            levels[lvl].data = fine
        }

        let finalNodes = levels[0].data
        var cleanDepth = [Float](repeating: 0, count: workCount)
        for i in 0..<workCount {
            let dispBg = min(1.0, max(0.0, finalNodes[i].d))
            // 入力の depthConvention に厳密に揃えて出力（.nearIsZero なら 1.0 - dispBg）
            cleanDepth[i] = invertInput ? (1.0 - dispBg) : dispBg
        }

        let cleanRGB: [UInt8]
        let usedLaMa: Bool
        if options.useLaMa,
           max(workW, workH) >= 320,
           holeCount > 0,
           let lamaRGB = options.highResTileMode
            ? inpaintHighResTiledWithLaMa(
                workRGB: workRGB,
                holeMask: holeMask,
                workW: workW,
                workH: workH,
                preferredAppFolder: options.preferredAppFolder
            )
            : inpaintColorWithLaMa(
                workRGB: workRGB,
                holeMask: holeMask,
                workW: workW,
                workH: workH,
                preferredAppFolder: options.preferredAppFolder
            ) {
            cleanRGB = lamaRGB
            usedLaMa = true
        } else {
            var ppRGB = [UInt8](repeating: 0, count: workCount * 3)
            for i in 0..<workCount {
                let n = finalNodes[i]
                ppRGB[i * 3] = UInt8(clamping: Int(n.r.rounded()))
                ppRGB[i * 3 + 1] = UInt8(clamping: Int(n.g.rounded()))
                ppRGB[i * 3 + 2] = UInt8(clamping: Int(n.b.rounded()))
            }
            cleanRGB = ppRGB
            usedLaMa = false
        }

        // 5. 360° Equirectangular モード時は中央 360° 分を切り戻し、左右境界帯をシームレスにフェザリング合成
        let result: StudioCleanPlateResult
        if padX > 0 {
            let outCount = baseW * workH
            var outRGB = [UInt8](repeating: 0, count: outCount * 3)
            var outDepth = [Float](repeating: 0, count: outCount)
            var outHole = [UInt8](repeating: 0, count: outCount)
            var outFG = [UInt8](repeating: 0, count: outCount)
            let blendW = min(padX, max(4, baseW / 32))

            for wy in 0..<workH {
                let extRow = wy * workW
                let outRow = wy * baseW
                for x in 0..<baseW {
                    let mainX = padX + x
                    let mainIdx = extRow + mainX
                    let outIdx = outRow + x

                    var r = Float(cleanRGB[mainIdx * 3 + 0])
                    var g = Float(cleanRGB[mainIdx * 3 + 1])
                    var b = Float(cleanRGB[mainIdx * 3 + 2])
                    var d = cleanDepth[mainIdx]
                    var hM = holeMask[mainIdx]
                    var fM = fgMask[mainIdx]

                    if x < blendW {
                        // 左端帯域：右パディングの同一経度点と smoothstep フェザリング (x=0 で 0.5:0.5)
                        let wrapX = padX + baseW + x
                        let wrapIdx = extRow + wrapX
                        let t = Float(x) / Float(blendW)
                        let s = t * t * (3.0 - 2.0 * t)
                        let wMain = 0.5 + 0.5 * s
                        let wWrap = 1.0 - wMain
                        r = r * wMain + Float(cleanRGB[wrapIdx * 3 + 0]) * wWrap
                        g = g * wMain + Float(cleanRGB[wrapIdx * 3 + 1]) * wWrap
                        b = b * wMain + Float(cleanRGB[wrapIdx * 3 + 2]) * wWrap
                        d = d * wMain + cleanDepth[wrapIdx] * wWrap
                        hM = max(hM, holeMask[wrapIdx])
                        fM = max(fM, fgMask[wrapIdx])
                    } else if x >= baseW - blendW {
                        // 右端帯域：左パディングの同一経度点と対称 smoothstep フェザリング (x=baseW-1 で 0.5:0.5)
                        let wrapX = padX - (baseW - x)
                        let wrapIdx = extRow + wrapX
                        let t = Float(baseW - 1 - x) / Float(blendW)
                        let s = t * t * (3.0 - 2.0 * t)
                        let wMain = 0.5 + 0.5 * s
                        let wWrap = 1.0 - wMain
                        r = r * wMain + Float(cleanRGB[wrapIdx * 3 + 0]) * wWrap
                        g = g * wMain + Float(cleanRGB[wrapIdx * 3 + 1]) * wWrap
                        b = b * wMain + Float(cleanRGB[wrapIdx * 3 + 2]) * wWrap
                        d = d * wMain + cleanDepth[wrapIdx] * wWrap
                        hM = max(hM, holeMask[wrapIdx])
                        fM = max(fM, fgMask[wrapIdx])
                    }

                    outRGB[outIdx * 3 + 0] = UInt8(clamping: Int(r.rounded()))
                    outRGB[outIdx * 3 + 1] = UInt8(clamping: Int(g.rounded()))
                    outRGB[outIdx * 3 + 2] = UInt8(clamping: Int(b.rounded()))
                    outDepth[outIdx] = d
                    outHole[outIdx] = hM
                    outFG[outIdx] = fM
                }
            }

            result = StudioCleanPlateResult(
                width: baseW,
                height: workH,
                backgroundRGB: outRGB,
                backgroundDepth: outDepth,
                holeMask: outHole,
                foregroundMask: outFG,
                usedLaMa: usedLaMa
            )
        } else {
            result = StudioCleanPlateResult(
                width: workW,
                height: workH,
                backgroundRGB: cleanRGB,
                backgroundDepth: cleanDepth,
                holeMask: holeMask,
                foregroundMask: fgMask,
                usedLaMa: usedLaMa
            )
        }

        lock.lock()
        cacheEntries.append(CacheEntry(key: cacheKey, result: result))
        if cacheEntries.count > maxCacheEntries {
            cacheEntries.removeFirst(cacheEntries.count - maxCacheEntries)
        }
        lock.unlock()

        return result
    }
}

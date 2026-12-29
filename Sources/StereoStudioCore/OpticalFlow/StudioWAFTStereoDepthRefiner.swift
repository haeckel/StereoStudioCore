import Foundation
import Metal
import MetalPerformanceShaders

// MARK: - WAFT-Stereo Depth Refiner Options

/// `WAFT-Stereo` の密視差＋MixLaplace 不確実性からフル解像度 16-bit 深度マップ
/// （`.disparityNearHigh`: 白 `1.0` = 近 / 黒 `0.0` = 遠）を生成するためのオプション。
public struct StudioWAFTStereoDepthRefinerOptions: Sendable, Equatable {
    /// 軽量 `MPSImageGuidedFilter` のカーネル径（奇数 3...15、既定 5 — RAFT 用の 9 より軽量・細部保持）
    public var guidedFilterKernelDiameter: Int
    /// `MPSImageGuidedFilter` の正則化イプシロン（既定 5e-4 — 印刷網点・木目等の過剰転写を抑制）
    public var guidedFilterEpsilon: Float
    /// GPU `MPSImageGuidedFilter` 2 パス＋`weightsTexture` を使用するか（不可時は CPU フォールバック）
    public var useMetalGuidedFilter: Bool
    /// 正規化時の最小視差スパン [px]
    public var minDisparitySpanPx: Double
    /// MixLaplace 信頼度重みの減衰開始スケール [バケット px]（既定 1.5 px までは重み 1.0）
    public var confidenceFreeZonePx: Float
    /// MixLaplace 信頼度重みの指数減衰スケール [バケット px]（既定 3.0 px）
    public var confidenceDecayPx: Float
    /// 信頼度重みの下限（ゼロ除算防止・既定 0.05）
    public var minConfidenceWeight: Float
    /// 正規化レンジ（P2〜P98）統計に含める最小信頼度重み（既定 0.35）
    public var rangeStatMinWeight: Float

    public init(
        guidedFilterKernelDiameter: Int = 5,
        guidedFilterEpsilon: Float = 5e-4,
        useMetalGuidedFilter: Bool = true,
        minDisparitySpanPx: Double = 1.0,
        confidenceFreeZonePx: Float = 1.5,
        confidenceDecayPx: Float = 3.0,
        minConfidenceWeight: Float = 0.05,
        rangeStatMinWeight: Float = 0.35
    ) {
        self.guidedFilterKernelDiameter = guidedFilterKernelDiameter
        self.guidedFilterEpsilon = guidedFilterEpsilon
        self.useMetalGuidedFilter = useMetalGuidedFilter
        self.minDisparitySpanPx = minDisparitySpanPx
        self.confidenceFreeZonePx = confidenceFreeZonePx
        self.confidenceDecayPx = confidenceDecayPx
        self.minConfidenceWeight = minConfidenceWeight
        self.rangeStatMinWeight = rangeStatMinWeight
    }
}

// MARK: - StudioWAFTStereoDepthRefiner

/// `WAFT-Stereo` の密視差出力を、RAFT 用の水平スキャン穴埋め・強平滑化を通さずに
/// `MixLaplace` 信頼度重み付き軽量 `MPSImageGuidedFilter` 2 パスでフル解像度 RGB へエッジスナップする。
///
/// 出力は現行 `StudioRAFTDepthMapGenerator` と完全同一の `StudioRAFTDepthMapResult` 契約
/// （`.disparityNearHigh`: 白 = 近 `1.0` / 黒 = 遠 `0.0`、`cardMask` 外は `0.0` ゼロ埋め）。
public enum StudioWAFTStereoDepthRefiner {

    private final class MetalContext: @unchecked Sendable {
        static let shared = MetalContext()
        let device: MTLDevice?
        let queue: MTLCommandQueue?
        let lock = NSLock()

        private init() {
            if let dev = MTLCreateSystemDefaultDevice(),
               let q = dev.makeCommandQueue() {
                self.device = dev
                self.queue = q
            } else {
                self.device = nil
                self.queue = nil
            }
        }
    }

    /// MixLaplace 不確実性（バケット px）から信頼度重み配列 (`minConfidenceWeight...1.0`) を算出する
    public static func computeConfidenceWeights(
        uncertaintyBucketPx: [Float],
        options: StudioWAFTStereoDepthRefinerOptions = .init()
    ) -> [Float] {
        let freeZone = options.confidenceFreeZonePx
        let invDecay = 1.0 / max(1e-4, options.confidenceDecayPx)
        let minW = max(1e-3, min(1.0, options.minConfidenceWeight))
        var weights = [Float](repeating: minW, count: uncertaintyBucketPx.count)
        for i in 0..<uncertaintyBucketPx.count {
            let u = uncertaintyBucketPx[i]
            guard u.isFinite else {
                weights[i] = minW
                continue
            }
            let excess = max(0.0, u - freeZone)
            let w = exp(-excess * invDecay)
            weights[i] = max(minW, min(1.0, w))
        }
        return weights
    }

    /// `WAFT-Stereo` 推定結果と主視点フル解像度 RGB から、フル解像度正規化深度マップ（`.disparityNearHigh`）を生成する。
    /// - Parameters:
    ///   - guidePrimaryRGB: 主視点フル解像度 RGB8（`width * height * 3`）
    ///   - width: フル解像度幅
    ///   - height: フル解像度高さ
    ///   - waftResult: `StudioWAFTStereoEngine.estimateDisparity` の出力（`isReliable == true` であること）
    ///   - cardMask: 任意の実輪郭マスク（`width * height`、`>= 128` が有効、外側は `0.0` ゼロ埋め）
    ///   - shiftDeltaX: 視差推定時からの `windowShiftX` 差分 `Δtx`（奥シフトで正 → `effectiveDisp = disp - Δtx`）
    public static func refine(
        guidePrimaryRGB: [UInt8],
        width: Int,
        height: Int,
        waftResult: StudioWAFTStereoResult,
        cardMask: [UInt8]? = nil,
        shiftDeltaX: Double = 0.0,
        options: StudioWAFTStereoDepthRefinerOptions = .init()
    ) -> StudioRAFTDepthMapResult? {
        guard width >= 16, height >= 16,
              guidePrimaryRGB.count == width * height * 3,
              waftResult.isReliable,
              waftResult.width >= 8, waftResult.height >= 8,
              waftResult.disparitySourcePx.count == waftResult.width * waftResult.height,
              waftResult.uncertaintyBucketPx.count == waftResult.width * waftResult.height else {
            return nil
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        let lw = waftResult.width
        let lh = waftResult.height
        let lowCount = lw * lh

        // 1. MixLaplace 信頼度重み算出 & windowShiftX 差分適用
        // ViewStereo 規約: windowShiftX が +Δtx 増えるとパララックス p_eff = p + Δtx（奥へ移動）→ 近接度 d = -p_eff = d_orig - Δtx
        let deltaF = Float(shiftDeltaX)
        var weights = computeConfidenceWeights(uncertaintyBucketPx: waftResult.uncertaintyBucketPx, options: options)
        var effectiveDisp = [Float](repeating: 0, count: lowCount)
        for i in 0..<lowCount {
            let v = waftResult.disparitySourcePx[i]
            effectiveDisp[i] = v.isFinite ? (v - deltaF) : 0.0
        }

        // 2. 有効マスク内画素のみで正規化レンジ [dFar, dNear] を決定
        //    - dNear (P98): 高信頼度画素のみ（手前の極端スパイク抑制）
        //    - dFar: 高信頼度 P2 に加え、極端な崩壊外れ値 (unc > 7.5px / 最低重み張り付き) を除いた
        //            有効マスク内全画素の P1.5 も加味し、空や遠景ファサードの黒潰れ切り捨てを防止する。
        let hasMask = (cardMask?.count == width * height)
        var lowMaskValid = [Bool](repeating: true, count: lowCount)
        var highConfSamples: [Float] = []
        var relaxedFarSamples: [Float] = []
        var allMaskedSamples: [Float] = []
        highConfSamples.reserveCapacity(lowCount / 2)
        relaxedFarSamples.reserveCapacity(lowCount / 2)
        allMaskedSamples.reserveCapacity(lowCount / 2)

        let relaxedMinWeight = max(options.minConfidenceWeight * 1.5, 0.08)

        for y in 0..<lh {
            let my = hasMask ? min(height - 1, (y * height) / max(1, lh)) : 0
            let row = y * lw
            for x in 0..<lw {
                let idx = row + x
                if hasMask, let mask = cardMask {
                    let mx = min(width - 1, (x * width) / max(1, lw))
                    if mask[my * width + mx] < 128 {
                        lowMaskValid[idx] = false
                        // マスク外（アーチ外等）の重みを下限へ落とし、Guided Filter の境界滲みを抑止
                        weights[idx] = options.minConfidenceWeight
                        continue
                    }
                }
                let d = effectiveDisp[idx]
                guard d.isFinite else { continue }
                allMaskedSamples.append(d)
                let w = weights[idx]
                if w >= options.rangeStatMinWeight {
                    highConfSamples.append(d)
                }
                let u = waftResult.uncertaintyBucketPx[idx]
                if w > relaxedMinWeight && u.isFinite && u <= 7.5 {
                    relaxedFarSamples.append(d)
                }
            }
        }

        var primarySamples = highConfSamples.count >= 64 ? highConfSamples : allMaskedSamples
        guard primarySamples.count >= 16 else { return nil }
        primarySamples.sort()
        let dFarHigh = Double(primarySamples[Int(Double(primarySamples.count - 1) * 0.02)])
        let dNear = Double(primarySamples[Int(Double(primarySamples.count - 1) * 0.98)])
        let highSpan = max(options.minDisparitySpanPx, dNear - dFarHigh)

        let dFar: Double
        if relaxedFarSamples.count >= 64 {
            relaxedFarSamples.sort()
            let pRelaxedFar = Double(relaxedFarSamples[Int(Double(relaxedFarSamples.count - 1) * 0.015)])
            // 空・最遠部まで自然に拡張しつつ、極端な孤立スパイクでの過度なレンジ圧迫を防ぐ安全クランプ
            let minAllowedFar = dFarHigh - max(12.0, highSpan * 0.75)
            dFar = max(minAllowedFar, min(dFarHigh, pRelaxedFar))
        } else {
            dFar = dFarHigh
        }

        let span = max(options.minDisparitySpanPx, dNear - dFar)
        let invSpan = Float(1.0 / span)
        let dFarF = Float(dFar)

        var normLow = [Float](repeating: 0, count: lowCount)
        for i in 0..<lowCount {
            normLow[i] = min(1.0, max(0.0, (effectiveDisp[i] - dFarF) * invSpan))
        }

        // cardMask 外に WAFT 生値の極端な前景値等が残留してアーチ内縁へ滲むのを防ぐため、
        // マスク外画素を最近傍の有効画素値で 1 パス水平＋垂直延長してから Guided Filter へ渡す。
        if hasMask {
            var resolved = lowMaskValid
            for y in 0..<lh {
                let row = y * lw
                var lastValid: Float? = nil
                for x in 0..<lw {
                    let idx = row + x
                    if resolved[idx] {
                        lastValid = normLow[idx]
                    } else if let v = lastValid {
                        normLow[idx] = v
                        resolved[idx] = true
                    }
                }
                lastValid = nil
                for x in stride(from: lw - 1, through: 0, by: -1) {
                    let idx = row + x
                    if resolved[idx] {
                        lastValid = normLow[idx]
                    } else if let v = lastValid {
                        normLow[idx] = v
                        resolved[idx] = true
                    }
                }
            }
            for x in 0..<lw {
                var lastValid: Float? = nil
                for y in 0..<lh {
                    let idx = y * lw + x
                    if resolved[idx] {
                        lastValid = normLow[idx]
                    } else if let v = lastValid {
                        normLow[idx] = v
                        resolved[idx] = true
                    }
                }
                lastValid = nil
                for y in stride(from: lh - 1, through: 0, by: -1) {
                    let idx = y * lw + x
                    if resolved[idx] {
                        lastValid = normLow[idx]
                    } else if let v = lastValid {
                        normLow[idx] = v
                        resolved[idx] = true
                    }
                }
            }
        }

        // 3. 低解像度ガイド RGB 作成 → 軽量 MPSImageGuidedFilter 2 パス（weightsTexture 付き）
        let guideLowRGB = downsampleRGBBilinear(guidePrimaryRGB, srcW: width, srcH: height, dstW: lw, dstH: lh)
        var fullDepth: [Float]? = nil
        var usedMetal = false

        if options.useMetalGuidedFilter {
            if let gpuOut = refineWithWeightedMPSFastGuidedFilter(
                normDepthLow: normLow,
                weightsLow: weights,
                guideLowRGB: guideLowRGB,
                lowW: lw,
                lowH: lh,
                guideFullRGB: guidePrimaryRGB,
                fullW: width,
                fullH: height,
                kernelDiameter: options.guidedFilterKernelDiameter,
                epsilon: options.guidedFilterEpsilon
            ) {
                fullDepth = gpuOut
                usedMetal = true
            }
        }

        var output: [Float]
        if let gpuOut = fullDepth {
            output = gpuOut
        } else {
            output = upsampleWeightedJointBilateralCPU(
                normDepthLow: normLow,
                weightsLow: weights,
                guideLowRGB: guideLowRGB,
                lowW: lw,
                lowH: lh,
                guideFullRGB: guidePrimaryRGB,
                fullW: width,
                fullH: height
            )
        }

        // 4. クランプ & cardMask 外を 0.0（最背景）でクリーンゼロ埋め
        if hasMask, let mask = cardMask {
            for i in 0..<(width * height) {
                if mask[i] < 128 {
                    output[i] = 0.0
                } else {
                    let v = output[i]
                    output[i] = v.isFinite ? min(1.0, max(0.0, v)) : 0.0
                }
            }
        } else {
            for i in 0..<(width * height) {
                let v = output[i]
                output[i] = v.isFinite ? min(1.0, max(0.0, v)) : 0.0
            }
        }

        let zeroPlane = min(1.0, max(0.0, (0.0 - dFar) / span))
        let inlierRatio = Double(highConfSamples.count) / Double(max(1, allMaskedSamples.count))
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0

        return StudioRAFTDepthMapResult(
            width: width,
            height: height,
            disparityNearHigh: output,
            zeroDisparityPlane: zeroPlane,
            nearParallaxPx: -dNear,
            farParallaxPx: -dFar,
            inlierRatio: inlierRatio,
            isReliable: true,
            usedMetalGuidedFilter: usedMetal,
            elapsedMs: elapsedMs
        )
    }

    // MARK: - Weighted MPSImageGuidedFilter (2-Pass Fast Guided Filter)

    private static func refineWithWeightedMPSFastGuidedFilter(
        normDepthLow: [Float],
        weightsLow: [Float],
        guideLowRGB: [UInt8],
        lowW: Int,
        lowH: Int,
        guideFullRGB: [UInt8],
        fullW: Int,
        fullH: Int,
        kernelDiameter: Int,
        epsilon: Float
    ) -> [Float]? {
        let ctx = MetalContext.shared
        guard let device = ctx.device, let queue = ctx.queue else { return nil }

        let clampedDiameter = max(3, min(15, kernelDiameter | 1))
        let guideLowRGBA = rgbToRGBA8(guideLowRGB, pixelCount: lowW * lowH)
        let guideFullRGBA = rgbToRGBA8(guideFullRGB, pixelCount: fullW * fullH)

        ctx.lock.lock()
        defer { ctx.lock.unlock() }

        return autoreleasepool {
            let srcDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: lowW, height: lowH, mipmapped: false
            )
            srcDesc.usage = [.shaderRead]
            srcDesc.storageMode = .shared

            let weightDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: lowW, height: lowH, mipmapped: false
            )
            weightDesc.usage = [.shaderRead]
            weightDesc.storageMode = .shared

            let guideLowDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: lowW, height: lowH, mipmapped: false
            )
            guideLowDesc.usage = [.shaderRead]
            guideLowDesc.storageMode = .shared

            let guideFullDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: fullW, height: fullH, mipmapped: false
            )
            guideFullDesc.usage = [.shaderRead]
            guideFullDesc.storageMode = .shared

            let coeffLowDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float, width: lowW, height: lowH, mipmapped: false
            )
            coeffLowDesc.usage = [.shaderRead, .shaderWrite]
            coeffLowDesc.storageMode = .private

            let coeffFullDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float, width: fullW, height: fullH, mipmapped: false
            )
            coeffFullDesc.usage = [.shaderRead, .shaderWrite]
            coeffFullDesc.storageMode = .private

            let dstFullDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: fullW, height: fullH, mipmapped: false
            )
            dstFullDesc.usage = [.shaderRead, .shaderWrite]
            dstFullDesc.storageMode = .shared

            guard let srcTex = device.makeTexture(descriptor: srcDesc),
                  let weightTex = device.makeTexture(descriptor: weightDesc),
                  let guideLowTex = device.makeTexture(descriptor: guideLowDesc),
                  let guideFullTex = device.makeTexture(descriptor: guideFullDesc),
                  let coeffLowTex = device.makeTexture(descriptor: coeffLowDesc),
                  let coeffFullTex = device.makeTexture(descriptor: coeffFullDesc),
                  let dstFullTex = device.makeTexture(descriptor: dstFullDesc),
                  let cmdBuf = queue.makeCommandBuffer() else {
                return nil
            }

            normDepthLow.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    srcTex.replace(
                        region: MTLRegionMake2D(0, 0, lowW, lowH),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: lowW * MemoryLayout<Float>.size
                    )
                }
            }
            weightsLow.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    weightTex.replace(
                        region: MTLRegionMake2D(0, 0, lowW, lowH),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: lowW * MemoryLayout<Float>.size
                    )
                }
            }
            guideLowRGBA.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    guideLowTex.replace(
                        region: MTLRegionMake2D(0, 0, lowW, lowH),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: lowW * 4
                    )
                }
            }
            guideFullRGBA.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    guideFullTex.replace(
                        region: MTLRegionMake2D(0, 0, fullW, fullH),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: fullW * 4
                    )
                }
            }

            let filter = MPSImageGuidedFilter(device: device, kernelDiameter: clampedDiameter)
            filter.epsilon = epsilon
            filter.reconstructScale = 1.0
            filter.reconstructOffset = 0.0

            // Pass A: MixLaplace 信頼度 weightsTexture 付き線形回帰
            filter.encodeRegression(
                to: cmdBuf,
                sourceTexture: srcTex,
                guidanceTexture: guideLowTex,
                weightsTexture: weightTex,
                destinationCoefficientsTexture: coeffLowTex
            )

            // Pass B: 係数テクスチャ拡大＋フル解像度 RGB エッジスナップ再構成
            let coeffTexForRecon: MTLTexture
            if lowW == fullW && lowH == fullH {
                coeffTexForRecon = coeffLowTex
            } else {
                let scaler = MPSImageBilinearScale(device: device)
                scaler.encode(commandBuffer: cmdBuf, sourceTexture: coeffLowTex, destinationTexture: coeffFullTex)
                coeffTexForRecon = coeffFullTex
            }

            filter.encodeReconstruction(
                to: cmdBuf,
                guidanceTexture: guideFullTex,
                coefficientsTexture: coeffTexForRecon,
                destinationTexture: dstFullTex
            )

            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            if cmdBuf.status != .completed {
                return nil
            }

            var out = [Float](repeating: 0, count: fullW * fullH)
            out.withUnsafeMutableBytes { ptr in
                if let base = ptr.baseAddress {
                    dstFullTex.getBytes(
                        base,
                        bytesPerRow: fullW * MemoryLayout<Float>.size,
                        from: MTLRegionMake2D(0, 0, fullW, fullH),
                        mipmapLevel: 0
                    )
                }
            }
            return out
        }
    }

    // MARK: - CPU Confidence-Weighted Joint Bilateral Fallback

    private static func upsampleWeightedJointBilateralCPU(
        normDepthLow: [Float],
        weightsLow: [Float],
        guideLowRGB: [UInt8],
        lowW: Int,
        lowH: Int,
        guideFullRGB: [UInt8],
        fullW: Int,
        fullH: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: fullW * fullH)
        let sx = Float(lowW) / Float(fullW)
        let sy = Float(lowH) / Float(fullH)
        let invTwoSigmaR2: Float = 1.0 / (2.0 * 22.0 * 22.0)
        let invTwoSigmaS2: Float = 1.0 / (2.0 * 1.1 * 1.1)

        for y in 0..<fullH {
            let lyf = (Float(y) + 0.5) * sy - 0.5
            let lyCenter = Int(lyf.rounded())
            let rowFull = y * fullW
            for x in 0..<fullW {
                let lxf = (Float(x) + 0.5) * sx - 0.5
                let lxCenter = Int(lxf.rounded())
                let fRGB = (rowFull + x) * 3
                let fr = Float(guideFullRGB[fRGB])
                let fg = Float(guideFullRGB[fRGB + 1])
                let fb = Float(guideFullRGB[fRGB + 2])

                var sumW: Float = 0.0
                var sumD: Float = 0.0
                for dy in -1...1 {
                    let ly = min(lowH - 1, max(0, lyCenter + dy))
                    let dsy = Float(ly) - lyf
                    let rowLow = ly * lowW
                    for dx in -1...1 {
                        let lx = min(lowW - 1, max(0, lxCenter + dx))
                        let dsx = Float(lx) - lxf
                        let lIdx = rowLow + lx
                        let lRGB = lIdx * 3
                        let dr = Float(guideLowRGB[lRGB]) - fr
                        let dg = Float(guideLowRGB[lRGB + 1]) - fg
                        let db = Float(guideLowRGB[lRGB + 2]) - fb
                        let colorDist2 = (dr * dr + dg * dg + db * db) * (1.0 / 3.0)
                        let w = weightsLow[lIdx] * exp(-(dsx * dsx + dsy * dsy) * invTwoSigmaS2 - colorDist2 * invTwoSigmaR2)
                        sumW += w
                        sumD += w * normDepthLow[lIdx]
                    }
                }
                if sumW > 1e-6 {
                    out[rowFull + x] = sumD / sumW
                } else {
                    let cx = min(lowW - 1, max(0, lxCenter))
                    let cy = min(lowH - 1, max(0, lyCenter))
                    out[rowFull + x] = normDepthLow[cy * lowW + cx]
                }
            }
        }
        return out
    }

    // MARK: - Image Utilities

    private static func downsampleRGBBilinear(
        _ rgb: [UInt8],
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ) -> [UInt8] {
        if srcW == dstW && srcH == dstH { return rgb }
        var out = [UInt8](repeating: 0, count: dstW * dstH * 3)
        let sx = Double(srcW) / Double(dstW)
        let sy = Double(srcH) / Double(dstH)
        let maxX = Double(srcW - 1)
        let maxY = Double(srcH - 1)
        for y in 0..<dstH {
            let fy = min(maxY, max(0.0, (Double(y) + 0.5) * sy - 0.5))
            let y0 = Int(floor(fy))
            let y1 = min(srcH - 1, y0 + 1)
            let wy = fy - Double(y0)
            let row0 = y0 * srcW
            let row1 = y1 * srcW
            let dstRow = y * dstW
            for x in 0..<dstW {
                let fx = min(maxX, max(0.0, (Double(x) + 0.5) * sx - 0.5))
                let x0 = Int(floor(fx))
                let x1 = min(srcW - 1, x0 + 1)
                let wx = fx - Double(x0)
                let w00 = (1.0 - wx) * (1.0 - wy)
                let w10 = wx * (1.0 - wy)
                let w01 = (1.0 - wx) * wy
                let w11 = wx * wy
                let i00 = (row0 + x0) * 3
                let i10 = (row0 + x1) * 3
                let i01 = (row1 + x0) * 3
                let i11 = (row1 + x1) * 3
                let d = (dstRow + x) * 3
                out[d] = UInt8(min(255, max(0, Int((w00 * Double(rgb[i00]) + w10 * Double(rgb[i10]) + w01 * Double(rgb[i01]) + w11 * Double(rgb[i11])).rounded()))))
                out[d + 1] = UInt8(min(255, max(0, Int((w00 * Double(rgb[i00 + 1]) + w10 * Double(rgb[i10 + 1]) + w01 * Double(rgb[i01 + 1]) + w11 * Double(rgb[i11 + 1])).rounded()))))
                out[d + 2] = UInt8(min(255, max(0, Int((w00 * Double(rgb[i00 + 2]) + w10 * Double(rgb[i10 + 2]) + w01 * Double(rgb[i01 + 2]) + w11 * Double(rgb[i11 + 2])).rounded()))))
            }
        }
        return out
    }

    private static func rgbToRGBA8(_ rgb: [UInt8], pixelCount: Int) -> [UInt8] {
        var rgba = [UInt8](repeating: 255, count: pixelCount * 4)
        for i in 0..<pixelCount {
            let s = i * 3
            let d = i * 4
            rgba[d] = rgb[s]
            rgba[d + 1] = rgb[s + 1]
            rgba[d + 2] = rgb[s + 2]
        }
        return rgba
    }
}

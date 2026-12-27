import Foundation
import Metal
import MetalPerformanceShaders

// MARK: - RAFT Depth Map Generator Types

/// RAFT 双方向フローからフル解像度 16-bit 深度マップを生成するためのオプション
public struct StudioRAFTDepthMapOptions: Sendable, Equatable {
    public var disparityOptions: StudioRAFTDisparityOptions
    /// `MPSImageGuidedFilter` のカーネル径（奇数 3...15、既定 9）
    public var guidedFilterKernelDiameter: Int
    /// `MPSImageGuidedFilter` の正則化イプシロン（既定 1e-4）
    public var guidedFilterEpsilon: Float
    /// オクルージョン補完後の RGB 勾配重み付きエッジ保存平滑化反復回数（既定 2）
    public var smoothingIterations: Int
    /// GPU `MPSImageGuidedFilter`（Fast Guided Filter 2 パス）を使用するか（利用不可時は CPU Joint Bilateral へ自動フォールバック）
    public var useMetalGuidedFilter: Bool
    /// 正規化時の最小視差スパン [px]（平坦シーンでのノイズ増幅防止）
    public var minDisparitySpanPx: Double

    public init(
        disparityOptions: StudioRAFTDisparityOptions = .init(),
        guidedFilterKernelDiameter: Int = 9,
        guidedFilterEpsilon: Float = 1e-4,
        smoothingIterations: Int = 2,
        useMetalGuidedFilter: Bool = true,
        minDisparitySpanPx: Double = 1.0
    ) {
        self.disparityOptions = disparityOptions
        self.guidedFilterKernelDiameter = guidedFilterKernelDiameter
        self.guidedFilterEpsilon = guidedFilterEpsilon
        self.smoothingIterations = smoothingIterations
        self.useMetalGuidedFilter = useMetalGuidedFilter
        self.minDisparitySpanPx = minDisparitySpanPx
    }
}

/// 実写ステレオ RAFT フローから生成されたフル解像度深度マップ結果
public struct StudioRAFTDepthMapResult: Sendable {
    public let width: Int
    public let height: Int
    /// 正規化済み深度配列（`width * height`、`0.0...1.0`、`.disparityNearHigh`: 1.0 = 近（白）/ 0.0 = 遠（黒））
    public let disparityNearHigh: [Float]
    /// 現在の `windowShiftX` におけるゼロ視差面（`p_eff == 0`）に対応する正規化深度値（`0.0...1.0`）
    public let zeroDisparityPlane: Double
    public let nearParallaxPx: Double
    public let farParallaxPx: Double
    public let inlierRatio: Double
    public let isReliable: Bool
    public let usedMetalGuidedFilter: Bool
    public let elapsedMs: Double
}

// MARK: - Clean-Room RAFT Edge-Refined 16-bit Depth Map Generator

/// 実写ステレオの双方向 RAFT フローと主視点 RGB から、背景優先オクルージョン補完および
/// Fast Guided Filter（`MPSImageGuidedFilter` 2 パス）によるフル解像度エッジスナップ深度マップを生成する。
public enum StudioRAFTDepthMapGenerator {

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

    /// 整準済み主視点 RGB と RAFT 双方向フローからフル解像度正規化深度マップ（`.disparityNearHigh`: 白＝近・黒＝遠）を生成する。
    /// - Parameters:
    ///   - guidePrimaryRGB: 主視点 RGB バッファ（`isSwapped == false` のときは物理左眼、`isSwapped == true` のときは物理右眼）
    ///   - width: フル解像度幅
    ///   - height: フル解像度高さ
    ///   - flow: 物理 `L→R` / `R→L` 双方向 RAFT フロー
    ///   - precomputedAnalysis: 既に柱 ① で解析済みの結果があれば再利用（`nil` なら内部実行）
    ///   - cardMask: 任意の実輪郭交差マスク（`width * height`、`>= 128` が有効、外部は `0.0` でゼロ埋め）
    ///   - isSwapped: 左右スワップ状態
    ///   - shiftDeltaX: フロー推定時からの `windowShiftX` 差分 `Δtx`
    public static func generate(
        guidePrimaryRGB: [UInt8],
        width: Int,
        height: Int,
        flow: StudioRAFTFlowResult,
        precomputedAnalysis: StudioRAFTDisparityAnalysis? = nil,
        cardMask: [UInt8]? = nil,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        options: StudioRAFTDepthMapOptions = .init()
    ) -> StudioRAFTDepthMapResult? {
        guard width >= 16, height >= 16, guidePrimaryRGB.count == width * height * 3 else {
            return nil
        }
        let startTime = CFAbsoluteTimeGetCurrent()

        let analysis: StudioRAFTDisparityAnalysis
        if let pre = precomputedAnalysis,
           pre.isSwapped == isSwapped,
           abs(pre.shiftDeltaX - shiftDeltaX) <= 1e-4,
           pre.flowWidth == flow.flowWidth,
           pre.flowHeight == flow.flowHeight {
            analysis = pre
        } else {
            analysis = StudioRAFTDisparityAnalyzer.analyze(
                flow: flow,
                cardMask: cardMask,
                cardMaskWidth: width,
                cardMaskHeight: height,
                isSwapped: isSwapped,
                shiftDeltaX: shiftDeltaX,
                options: options.disparityOptions
            )
        }

        let fw = analysis.flowWidth
        let fh = analysis.flowHeight
        guard fw >= 8, fh >= 8, analysis.inlierCount >= 64 else {
            return nil
        }

        // 1. 近接度マップ d = -p_eff（大きいほど手前、小さいほど奥）に対して背景優先オクルージョン補完
        var filledLow = fillOcclusionsBackgroundPriority(
            parallaxMap: analysis.effectiveParallaxMap,
            validMask: analysis.validMask,
            width: fw,
            height: fh,
            fallbackDepth: Float(-analysis.medianParallaxPx)
        )

        // 2. フロー解像度のダウンサンプル RGB ガイドを構築し、RGB 勾配重み付きエッジ保存平滑化でスキャンライン筋を解消
        let guideLowRGB = downsampleRGBBilinear(guidePrimaryRGB, srcW: width, srcH: height, dstW: fw, dstH: fh)
        if options.smoothingIterations > 0 {
            filledLow = smoothEdgePreserving(
                depth: filledLow,
                guideRGB: guideLowRGB,
                width: fw,
                height: fh,
                iterations: options.smoothingIterations
            )
        }

        // 3. 正規化レンジ [dFar, dNear]（白 = 近景 1.0, 黒 = 遠景 0.0）
        let dFar = -analysis.farParallaxPx
        let dNear = -analysis.nearParallaxPx
        let span = max(options.minDisparitySpanPx, dNear - dFar)
        let invSpan = Float(1.0 / span)
        let dFarF = Float(dFar)

        var normLow = [Float](repeating: 0, count: fw * fh)
        for i in 0..<(fw * fh) {
            normLow[i] = min(1.0, max(0.0, (filledLow[i] - dFarF) * invSpan))
        }

        // 4. フル解像度エッジスナップ（MPSImageGuidedFilter 2 パス Fast Guided Filter 優先 → CPU Joint Bilateral フォールバック）
        var fullDepth: [Float]? = nil
        var usedMetal = false
        if options.useMetalGuidedFilter {
            if let gpuOut = refineWithMPSFastGuidedFilter(
                normDepthLow: normLow,
                guideLowRGB: guideLowRGB,
                lowW: fw,
                lowH: fh,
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
            output = upsampleJointBilateralCPU(
                normDepthLow: normLow,
                guideLowRGB: guideLowRGB,
                lowW: fw,
                lowH: fh,
                guideFullRGB: guidePrimaryRGB,
                fullW: width,
                fullH: height
            )
        }

        // 5. クランプ＆ cardMask 外（アーチ外・黒枠）を 0.0（最背景）でクリーンゼロ埋め
        let hasMask = (cardMask?.count == width * height)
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

        // 6. 現在の windowShiftX でのゼロ視差面 (p_eff == 0 <=> d == 0) に対応する正規化深度値
        let zeroPlane = min(1.0, max(0.0, (0.0 - dFar) / span))
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0

        return StudioRAFTDepthMapResult(
            width: width,
            height: height,
            disparityNearHigh: output,
            zeroDisparityPlane: zeroPlane,
            nearParallaxPx: analysis.nearParallaxPx,
            farParallaxPx: analysis.farParallaxPx,
            inlierRatio: analysis.inlierRatio,
            isReliable: analysis.isReliable,
            usedMetalGuidedFilter: usedMetal,
            elapsedMs: elapsedMs
        )
    }

    // MARK: - Stage 1: Background-Priority Occlusion Filling

    /// 水平左右スキャン（背景優先 = min(d_L, d_R)）＋全無効行の上下背景スキャンでオクルージョン穴を補完する。
    /// 入力は実効パララックス（近景 < 0）、出力は近接度 d = -p_eff（大きいほど手前）。
    static func fillOcclusionsBackgroundPriority(
        parallaxMap: [Float],
        validMask: [UInt8],
        width w: Int,
        height h: Int,
        fallbackDepth: Float
    ) -> [Float] {
        let n = w * h
        var depth = [Float](repeating: .nan, count: n)
        var leftVal = [Float](repeating: .nan, count: w)
        var rightVal = [Float](repeating: .nan, count: w)

        for y in 0..<h {
            let row = y * w
            var lastL: Float = .nan
            for x in 0..<w {
                let idx = row + x
                if validMask[idx] != 0 && parallaxMap[idx].isFinite {
                    lastL = -parallaxMap[idx]
                    depth[idx] = lastL
                }
                leftVal[x] = lastL
            }

            var lastR: Float = .nan
            for x in stride(from: w - 1, through: 0, by: -1) {
                let idx = row + x
                if validMask[idx] != 0 && parallaxMap[idx].isFinite {
                    lastR = -parallaxMap[idx]
                }
                rightVal[x] = lastR
            }

            for x in 0..<w {
                let idx = row + x
                if depth[idx].isFinite { continue }
                let l = leftVal[x]
                let r = rightVal[x]
                if l.isFinite && r.isFinite {
                    // 背景優先（近接度が小さい方＝より遠い背景側）
                    depth[idx] = min(l, r)
                } else if l.isFinite {
                    depth[idx] = l
                } else if r.isFinite {
                    depth[idx] = r
                }
            }
        }

        // 上下方向スキャン（行全体がマスク外・無効だった上下端帯の補完）
        var upVal = [Float](repeating: .nan, count: h)
        var downVal = [Float](repeating: .nan, count: h)
        for x in 0..<w {
            var lastU: Float = .nan
            for y in 0..<h {
                let v = depth[y * w + x]
                if v.isFinite { lastU = v }
                upVal[y] = lastU
            }
            var lastD: Float = .nan
            for y in stride(from: h - 1, through: 0, by: -1) {
                let v = depth[y * w + x]
                if v.isFinite { lastD = v }
                downVal[y] = lastD
            }
            for y in 0..<h {
                let idx = y * w + x
                if depth[idx].isFinite { continue }
                let u = upVal[y]
                let d = downVal[y]
                if u.isFinite && d.isFinite {
                    depth[idx] = min(u, d)
                } else if u.isFinite {
                    depth[idx] = u
                } else if d.isFinite {
                    depth[idx] = d
                } else {
                    depth[idx] = fallbackDepth
                }
            }
        }

        return depth
    }

    // MARK: - Stage 2: RGB-Guided Edge-Preserving Smoothing

    private static func smoothEdgePreserving(
        depth: [Float],
        guideRGB: [UInt8],
        width w: Int,
        height h: Int,
        iterations: Int
    ) -> [Float] {
        var src = depth
        var dst = depth
        let invTwoSigmaR2: Float = 1.0 / (2.0 * 18.0 * 18.0)

        for _ in 0..<iterations {
            for y in 0..<h {
                let y0 = max(0, y - 1)
                let y1 = min(h - 1, y + 1)
                let rowOff = y * w
                for x in 0..<w {
                    let x0 = max(0, x - 1)
                    let x1 = min(w - 1, x + 1)
                    let cIdx = rowOff + x
                    let cRGB = cIdx * 3
                    let cr = Float(guideRGB[cRGB])
                    let cg = Float(guideRGB[cRGB + 1])
                    let cb = Float(guideRGB[cRGB + 2])

                    var sumW: Float = 0.0
                    var sumD: Float = 0.0
                    for ny in y0...y1 {
                        let nRow = ny * w
                        for nx in x0...x1 {
                            let nIdx = nRow + nx
                            let nRGB = nIdx * 3
                            let dr = Float(guideRGB[nRGB]) - cr
                            let dg = Float(guideRGB[nRGB + 1]) - cg
                            let db = Float(guideRGB[nRGB + 2]) - cb
                            let dist2 = (dr * dr + dg * dg + db * db) * (1.0 / 3.0)
                            let spatial: Float = (nx == x && ny == y) ? 1.5 : ((nx == x || ny == y) ? 1.0 : 0.7)
                            let weight = spatial * exp(-dist2 * invTwoSigmaR2)
                            sumW += weight
                            sumD += weight * src[nIdx]
                        }
                    }
                    dst[cIdx] = sumW > 1e-6 ? (sumD / sumW) : src[cIdx]
                }
            }
            swap(&src, &dst)
        }
        return src
    }

    // MARK: - Stage 3A: MPSImageGuidedFilter (2-Pass Fast Guided Filter on Metal GPU)

    private static func refineWithMPSFastGuidedFilter(
        normDepthLow: [Float],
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
            srcDesc.usage = [.shaderRead, .shaderWrite]
            srcDesc.storageMode = .shared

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

            // Pass A: 低解像度（RAFT768）で RGB→Depth 線形回帰係数 (a_r, a_g, a_b, b) を算出
            filter.encodeRegression(
                to: cmdBuf,
                sourceTexture: srcTex,
                guidanceTexture: guideLowTex,
                weightsTexture: nil,
                destinationCoefficientsTexture: coeffLowTex
            )

            // Pass B: 係数テクスチャをフル解像度へハードウェアバイリニア拡大し、フル解像度 RGB へエッジスナップ再構成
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

    // MARK: - Stage 3B: CPU Joint Bilateral Upsampling Fallback

    private static func upsampleJointBilateralCPU(
        normDepthLow: [Float],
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
        let invTwoSigmaR2: Float = 1.0 / (2.0 * 20.0 * 20.0)
        let invTwoSigmaS2: Float = 1.0 / (2.0 * 1.2 * 1.2)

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
                        let w = exp(-(dsx * dsx + dsy * dsy) * invTwoSigmaS2 - colorDist2 * invTwoSigmaR2)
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

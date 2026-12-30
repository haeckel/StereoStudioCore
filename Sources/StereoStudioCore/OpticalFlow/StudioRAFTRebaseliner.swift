import Foundation
import Metal

// MARK: - RAFT Stereo Re-baselining Types

/// 実写ステレオ視差量調整（Re-baselining）のオプション
public struct StudioRAFTRebaselinerOptions: Sendable, Equatable {
    /// 処理を有効とする最小インライア率（下回る場合は安全に 1.0 バイパス、既定 10%）
    public var minInlierRatio: Double
    /// 内挿融合時に「手前優先」へ切り替える Z 段差閾値 [px]（既定 2.0 px）
    public var zDepthStepThresholdPx: Float
    /// FB 一貫性信頼度重み `exp(-fbErr / sigma)` のスケール [px]（既定 1.5 px）
    public var fbSigmaPx: Float
    /// Metal GPU 3 パスを使用するか（利用不可時は CPU フォールバック）
    public var useMetal: Bool
    /// 許容倍率の下限・上限（既定 0.50 ... 1.50）
    public var minScale: Double
    public var maxScale: Double

    public init(
        minInlierRatio: Double = 0.10,
        zDepthStepThresholdPx: Float = 2.0,
        fbSigmaPx: Float = 1.5,
        useMetal: Bool = true,
        minScale: Double = 0.50,
        maxScale: Double = 1.50
    ) {
        self.minInlierRatio = minInlierRatio
        self.zDepthStepThresholdPx = zDepthStepThresholdPx
        self.fbSigmaPx = fbSigmaPx
        self.useMetal = useMetal
        self.minScale = minScale
        self.maxScale = maxScale
    }
}

/// 出力解像度へ整形・`Δtx` オフセット適用済みの水平視差フィールド（スライダードラッグ時再利用用）
public struct StudioRAFTRebaselineField: Sendable {
    public let width: Int
    public let height: Int
    /// 出力解像度ピクセル単位の水平フロー `u_LR(x_L, y) = x_R - x_L`（物理左眼座標系）
    public let uLR: [Float]
    /// 出力解像度ピクセル単位の逆水平フロー `u_RL(x_R, y) = x_L - x_R`（物理右眼座標系）
    public let uRL: [Float]
    /// 出力解像度ピクセル単位の FB 一貫性誤差（物理左眼座標系）
    public let fbL: [Float]
    /// 出力解像度ピクセル単位の FB 一貫性誤差（物理右眼座標系）
    public let fbR: [Float]
    public let inlierRatio: Double
    public let isReliable: Bool
    public let isSwapped: Bool
    public let shiftDeltaX: Double
}

/// Re-baselining 合成結果
public struct StudioRAFTRebaselinerResult: Sendable {
    public let leftRGB: [UInt8]
    public let rightRGB: [UInt8]
    public let width: Int
    public let height: Int
    public let appliedScale: Double
    public let wasBypassed: Bool
    public let bypassReason: String?
    public let usedMetal: Bool
    public let elapsedMs: Double
}

/// 任意仮想視点（`t ∈ [0, 1]` 内挿または微小外挿）の 1 枚合成結果
public struct StudioRAFTNovelViewResult: Sendable {
    public let rgb: [UInt8]
    public let width: Int
    public let height: Int
    public let appliedT: Double
    public let wasBypassed: Bool
    public let bypassReason: String?
    public let usedMetal: Bool
    public let elapsedMs: Double
}

// MARK: - Clean-Room Metal 3-Pass Stereo Re-baseliner

/// 実写ステレオの双方向 RAFT フローを用いて、ステレオウィンドウ面（視差 `u = 0`）を 1 ピクセルも動かさずに
/// 視差量のみを `0.50x 〜 1.50x` で連続調整するクリーンルーム両眼視点合成エンジン。
///
/// - `scale == 1.0`（`|s - 1.0| < 1e-4`）: 完全バイパス（オリジナル画素とビット完全一致）
/// - `0.50 <= s < 1.00`（内挿）: 対称仮想視点 `t_L = 0.5 - 0.5s`, `t_R = 0.5 + 0.5s` に対し、
///   Pass 1（双方向前方スプラッティング + 原子 Z-Buffer）→ Pass 2（Z 優先・FB 信頼度融合）→ Pass 3（微小スリット補完）
/// - `1.00 < s <= 1.50`（外挿）: 左眼 `x' = x_L + t_L * u_LR`、右眼 `x' = x_R + (1 - t_R) * u_RL` の単眼 Z-Buffer 前方ワープ
///   ＋背景優先ディスオクルージョン補完
public enum StudioRAFTRebaseliner {

    private struct RebaselineUniforms {
        var width: Int32
        var height: Int32
        var shiftFactorL: Float     // 左眼ソースの移動係数（内挿: t, 外挿左: t_L）
        var shiftFactorR: Float     // 右眼ソースの移動係数（内挿: 1 - t, 外挿右: 1 - t_R）
        var depthSign: Float        // isSwapped ? +1.0 : -1.0 (z_L = depthSign * u_LR, z_R = -depthSign * u_RL)
        var tauZ: Float             // 手前優先閾値 [px]
        var fbSigma: Float          // FB 信頼度重みスケール
        var spanJumpThresh: Float   // 隣接画素間スパン展開を許容する最大視差段差 [px]
        var blendWeightR: Float     // 内挿時の右眼距離重み t（左眼は 1 - t）
        var mode: Int32             // 0 = 内挿（双方向融合）, 1 = 外挿左（L のみ）, 2 = 外挿右（R のみ）
        var maxInpaintRadius: Int32
    }

    private final class MetalPipeline: @unchecked Sendable {
        static let shared = MetalPipeline()
        let device: MTLDevice?
        let queue: MTLCommandQueue?
        let clearState: MTLComputePipelineState?
        let splatZState: MTLComputePipelineState?
        let splatColorState: MTLComputePipelineState?
        let fuseState: MTLComputePipelineState?
        let inpaintState: MTLComputePipelineState?
        let lock = NSLock()

        struct ScratchBuffers {
            let capacityPixels: Int
            let bufSrcL: MTLBuffer
            let bufSrcR: MTLBuffer
            let bufULR: MTLBuffer
            let bufURL: MTLBuffer
            let bufFBL: MTLBuffer
            let bufFBR: MTLBuffer
            let bufZL: MTLBuffer
            let bufZR: MTLBuffer
            let bufAccumL: MTLBuffer
            let bufAccumR: MTLBuffer
            let bufFusedRGBA: MTLBuffer
            let bufFusedZ: MTLBuffer
            let bufOutL: MTLBuffer
            let bufOutR: MTLBuffer
        }

        private var scratch: ScratchBuffers?

        var isAvailable: Bool {
            device != nil && queue != nil
                && clearState != nil && splatZState != nil && splatColorState != nil
                && fuseState != nil && inpaintState != nil
        }

        func obtainScratchLocked(pixelCount n: Int) -> ScratchBuffers? {
            if let existing = scratch, existing.capacityPixels >= n && existing.capacityPixels <= max(n * 4, 2_500_000) {
                return existing
            }
            guard let dev = device else { return nil }
            let byteRGB = n * 3
            let byteRGBA = n * 4
            let byteFloat = n * MemoryLayout<Float>.size
            let byteUInt = n * MemoryLayout<UInt32>.size
            let byteAccum = n * 4 * MemoryLayout<UInt32>.size
            guard let bufSrcL = dev.makeBuffer(length: byteRGB, options: .storageModeShared),
                  let bufSrcR = dev.makeBuffer(length: byteRGB, options: .storageModeShared),
                  let bufULR = dev.makeBuffer(length: byteFloat, options: .storageModeShared),
                  let bufURL = dev.makeBuffer(length: byteFloat, options: .storageModeShared),
                  let bufFBL = dev.makeBuffer(length: byteFloat, options: .storageModeShared),
                  let bufFBR = dev.makeBuffer(length: byteFloat, options: .storageModeShared),
                  let bufZL = dev.makeBuffer(length: byteUInt, options: .storageModePrivate),
                  let bufZR = dev.makeBuffer(length: byteUInt, options: .storageModePrivate),
                  let bufAccumL = dev.makeBuffer(length: byteAccum, options: .storageModePrivate),
                  let bufAccumR = dev.makeBuffer(length: byteAccum, options: .storageModePrivate),
                  let bufFusedRGBA = dev.makeBuffer(length: byteRGBA, options: .storageModePrivate),
                  let bufFusedZ = dev.makeBuffer(length: byteFloat, options: .storageModePrivate),
                  let bufOutL = dev.makeBuffer(length: byteRGB, options: .storageModeShared),
                  let bufOutR = dev.makeBuffer(length: byteRGB, options: .storageModeShared) else {
                return nil
            }
            let created = ScratchBuffers(
                capacityPixels: n,
                bufSrcL: bufSrcL, bufSrcR: bufSrcR,
                bufULR: bufULR, bufURL: bufURL,
                bufFBL: bufFBL, bufFBR: bufFBR,
                bufZL: bufZL, bufZR: bufZR,
                bufAccumL: bufAccumL, bufAccumR: bufAccumR,
                bufFusedRGBA: bufFusedRGBA, bufFusedZ: bufFusedZ,
                bufOutL: bufOutL, bufOutR: bufOutR
            )
            scratch = created
            return created
        }

        func releaseScratch() {
            lock.lock()
            scratch = nil
            lock.unlock()
        }

        private init() {
            guard let dev = MTLCreateSystemDefaultDevice(),
                  let q = dev.makeCommandQueue() else {
                device = nil; queue = nil
                clearState = nil; splatZState = nil; splatColorState = nil
                fuseState = nil; inpaintState = nil
                return
            }
            var pClear: MTLComputePipelineState?
            var pSplatZ: MTLComputePipelineState?
            var pSplatC: MTLComputePipelineState?
            var pFuse: MTLComputePipelineState?
            var pInpaint: MTLComputePipelineState?
            do {
                let lib = try dev.makeLibrary(source: StudioRAFTRebaseliner.metalSource, options: nil)
                if let f0 = lib.makeFunction(name: "rebaseline_clear"),
                   let f1 = lib.makeFunction(name: "rebaseline_splat_z"),
                   let f2 = lib.makeFunction(name: "rebaseline_splat_color"),
                   let f3 = lib.makeFunction(name: "rebaseline_fuse"),
                   let f4 = lib.makeFunction(name: "rebaseline_inpaint") {
                    pClear = try dev.makeComputePipelineState(function: f0)
                    pSplatZ = try dev.makeComputePipelineState(function: f1)
                    pSplatC = try dev.makeComputePipelineState(function: f2)
                    pFuse = try dev.makeComputePipelineState(function: f3)
                    pInpaint = try dev.makeComputePipelineState(function: f4)
                }
            } catch {
                NSLog("[StudioRAFTRebaseliner] Metal shader compile failed: %@", error.localizedDescription)
            }
            device = dev
            queue = q
            clearState = pClear
            splatZState = pSplatZ
            splatColorState = pSplatC
            fuseState = pFuse
            inpaintState = pInpaint
        }
    }

    /// 再利用中の Metal スクラッチバッファを同期解放する（メモリ 0 MB へ戻す）
    public static func releaseCachedBuffers() {
        MetalPipeline.shared.releaseScratch()
    }

    // MARK: - Prepare Horizontal Disparity Field (Cached Across Slider Drags)

    /// 双方向 RAFT フローから、指定解像度 `(width, height)` および `Δtx` オフセットに整合した
    /// 水平視差フィールド `(uLR, uRL, fbL, fbR)` を構築する。
    ///
    /// - `u_LR_cur(x_L, y) = u_LR_ref(x_L + 0.5 * Δtx, y) + Δtx`
    /// - `u_RL_cur(x_R, y) = u_RL_ref(x_R - 0.5 * Δtx, y) - Δtx`
    public static func prepareField(
        flow: StudioRAFTFlowResult,
        width: Int,
        height: Int,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        cardMask: [UInt8]? = nil,
        options: StudioRAFTRebaselinerOptions = .init()
    ) -> StudioRAFTRebaselineField {
        let fw = flow.flowWidth
        let fh = flow.flowHeight
        let srcW = max(1, flow.sourceWidth)
        let srcH = max(1, flow.sourceHeight)
        let nFlow = fw * fh
        let nOut = max(0, width * height)

        guard width >= 16, height >= 16, fw >= 8, fh >= 8,
              flow.forwardX.count == nFlow, flow.forwardY.count == nFlow else {
            return StudioRAFTRebaselineField(
                width: width, height: height,
                uLR: [Float](repeating: 0, count: nOut),
                uRL: [Float](repeating: 0, count: nOut),
                fbL: [Float](repeating: 100, count: nOut),
                fbR: [Float](repeating: 100, count: nOut),
                inlierRatio: 0, isReliable: false, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX
            )
        }

        // 1. 有効インライア率チェック（Step 1 と同一閾値基準）
        let tauFB = Float(max(1.5, 0.002 * Double(srcW)))
        let tauEpi = Float(max(2.0, 0.003 * Double(srcH)))
        let marginX = max(1, Int((Double(fw) * 0.02).rounded()))
        let marginY = max(1, Int((Double(fh) * 0.02).rounded()))
        let hasMask = (cardMask?.count == width * height)

        var domainCount = 0
        var validCount = 0
        var validLMask = [UInt8](repeating: 0, count: nFlow)
        let fbLFlow = flow.fbConsistencyError ?? [Float](repeating: 0.1, count: nFlow)

        for fy in marginY..<(fh - marginY) {
            let my = min(height - 1, max(0, Int(((Double(fy) + 0.5) / Double(fh) * Double(height)).rounded(.down))))
            let rowOff = fy * fw
            for fx in marginX..<(fw - marginX) {
                let idx = rowOff + fx
                if hasMask, let m = cardMask {
                    let mx = min(width - 1, max(0, Int(((Double(fx) + 0.5) / Double(fw) * Double(width)).rounded(.down))))
                    if m[my * width + mx] < 128 { continue }
                }
                domainCount += 1
                let u = flow.forwardX[idx]
                let v = flow.forwardY[idx]
                if u.isFinite && v.isFinite && abs(v) <= tauEpi && fbLFlow[idx] <= tauFB {
                    validCount += 1
                    validLMask[idx] = 255
                }
            }
        }

        let inlierRatio = Double(validCount) / Double(max(1, domainCount))
        let isReliable = (validCount >= 64 && inlierRatio >= options.minInlierRatio)
        guard isReliable else {
            return StudioRAFTRebaselineField(
                width: width, height: height,
                uLR: [Float](repeating: 0, count: nOut),
                uRL: [Float](repeating: 0, count: nOut),
                fbL: [Float](repeating: 100, count: nOut),
                fbR: [Float](repeating: 100, count: nOut),
                inlierRatio: inlierRatio, isReliable: false, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX
            )
        }

        // 2. 逆方向フロー (R→L) と右眼座標系 FB 誤差の準備
        let rawBRL: [Float]
        let fbRFlow: [Float]
        if let bX = flow.backwardX, let bY = flow.backwardY, bX.count == nFlow, bY.count == nFlow {
            rawBRL = bX
            fbRFlow = computeBackwardFBError(bX: bX, bY: bY, fX: flow.forwardX, fY: flow.forwardY, fw: fw, fh: fh, srcW: srcW, srcH: srcH)
        } else {
            rawBRL = flow.forwardX.map { -$0 }
            fbRFlow = fbLFlow
        }

        // 3. フロー解像度上の外れ値（極端な非有限・大エラー領域）を背景優先で軽くクリーン化
        let depthSign: Float = isSwapped ? 1.0 : -1.0
        let cleanULR = sanitizeHorizontalFlow(
            rawU: flow.forwardX, fbErr: fbLFlow, tauFB: tauFB * 1.5,
            width: fw, height: fh, preferLargerValue: (depthSign < 0) // 未スワップ時は大きい u が遠景
        )
        let cleanURL = sanitizeHorizontalFlow(
            rawU: rawBRL, fbErr: fbRFlow, tauFB: tauFB * 1.5,
            width: fw, height: fh, preferLargerValue: (depthSign > 0) // 未スワップ時は小さい u_RL が遠景
        )

        // 4. 目標解像度 (width x height) へバイリニアリサンプリング ＋ 出力解像度スケーリング ＋ Δtx 対称オフセット
        let scalePx = Float(width) / Float(srcW)
        let dtxOut = Float(shiftDeltaX) * scalePx
        let halfShiftFlowX = Float(0.5 * shiftDeltaX) * Float(fw) / Float(srcW)

        var outULR = [Float](repeating: 0, count: nOut)
        var outURL = [Float](repeating: 0, count: nOut)
        var outFBL = [Float](repeating: 0, count: nOut)
        var outFBR = [Float](repeating: 0, count: nOut)

        let stepX = Float(fw) / Float(width)
        let stepY = Float(fh) / Float(height)
        let maxFX = Float(fw - 1)
        let maxFY = Float(fh - 1)

        @inline(__always)
        func sampleBilinear(_ arr: [Float], _ fx: Float, _ fy: Float) -> Float {
            let cx = min(maxFX, max(0, fx))
            let cy = min(maxFY, max(0, fy))
            let x0 = Int(floor(cx))
            let y0 = Int(floor(cy))
            let x1 = min(fw - 1, x0 + 1)
            let y1 = min(fh - 1, y0 + 1)
            let wx = cx - Float(x0)
            let wy = cy - Float(y0)
            let r0 = y0 * fw
            let r1 = y1 * fw
            let v00 = arr[r0 + x0]
            let v10 = arr[r0 + x1]
            let v01 = arr[r1 + x0]
            let v11 = arr[r1 + x1]
            let top = v00 + (v10 - v00) * wx
            let bot = v01 + (v11 - v01) * wx
            return top + (bot - top) * wy
        }

        for y in 0..<height {
            let fy = (Float(y) + 0.5) * stepY - 0.5
            let row = y * width
            for x in 0..<width {
                let fxBase = (Float(x) + 0.5) * stepX - 0.5
                let fxL = fxBase + halfShiftFlowX
                let fxR = fxBase - halfShiftFlowX
                let idx = row + x
                outULR[idx] = sampleBilinear(cleanULR, fxL, fy) * scalePx + dtxOut
                outURL[idx] = sampleBilinear(cleanURL, fxR, fy) * scalePx - dtxOut
                outFBL[idx] = sampleBilinear(fbLFlow, fxL, fy) * scalePx
                outFBR[idx] = sampleBilinear(fbRFlow, fxR, fy) * scalePx
            }
        }

        return StudioRAFTRebaselineField(
            width: width,
            height: height,
            uLR: outULR,
            uRL: outURL,
            fbL: outFBL,
            fbR: outFBR,
            inlierRatio: inlierRatio,
            isReliable: true,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX
        )
    }

    /// WAFT-Stereo 2 パス LRC 推定結果から、指定解像度 `(width, height)` および `Δtx` オフセットに整合した
    /// 水平視差フィールド `(uLR, uRL, fbL, fbR)` を構築する。
    /// - Note: WAFT-Stereo 規約 `d = x_L - x_R` を `u_LR = -d_LR`, `u_RL = +d_RL` へ変換し、
    ///   LRC 一貫性誤差と MixLaplace 不確実性スケールを統合して信頼度マップ `fbL` / `fbR` を構成する。
    public static func prepareField(
        waftBidirectional waft: StudioWAFTStereoBidirectionalResult,
        width: Int,
        height: Int,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        cardMask: [UInt8]? = nil,
        options: StudioRAFTRebaselinerOptions = .init()
    ) -> StudioRAFTRebaselineField {
        let fw = waft.width
        let fh = waft.height
        let srcW = max(1, waft.sourceWidth)
        let nFlow = fw * fh
        let nOut = max(0, width * height)

        guard width >= 16, height >= 16, fw >= 8, fh >= 8,
              waft.isReliable,
              waft.left.disparitySourcePx.count == nFlow,
              waft.rightDisparitySourcePx.count == nFlow,
              waft.lrcInlierRatio >= options.minInlierRatio else {
            return StudioRAFTRebaselineField(
                width: width, height: height,
                uLR: [Float](repeating: 0, count: nOut),
                uRL: [Float](repeating: 0, count: nOut),
                fbL: [Float](repeating: 100, count: nOut),
                fbR: [Float](repeating: 100, count: nOut),
                inlierRatio: waft.lrcInlierRatio,
                isReliable: false,
                isSwapped: isSwapped,
                shiftDeltaX: shiftDeltaX
            )
        }

        // u_LR = x_R - x_L = -d_LR, u_RL = x_L - x_R = +d_RL
        var rawULR = [Float](repeating: 0, count: nFlow)
        var rawURL = [Float](repeating: 0, count: nFlow)
        var fbLFlow = [Float](repeating: 100, count: nFlow)
        var fbRFlow = [Float](repeating: 100, count: nFlow)

        let dispL = waft.left.disparitySourcePx
        let dispR = waft.rightDisparitySourcePx
        let uncL = waft.left.uncertaintySourcePx
        let uncR = waft.rightUncertaintySourcePx
        let lrcL = waft.lrcErrorLeftSourcePx
        let lrcR = waft.lrcErrorRightSourcePx

        for i in 0..<nFlow {
            let dL = dispL[i]
            let dR = dispR[i]
            rawULR[i] = dL.isFinite ? -dL : .nan
            rawURL[i] = dR.isFinite ? dR : .nan

            let eL = (i < lrcL.count && lrcL[i].isFinite) ? lrcL[i] : 100.0
            let uL = (i < uncL.count && uncL[i].isFinite) ? uncL[i] : 10.0
            fbLFlow[i] = min(100.0, hypot(eL, uL))

            let eR = (i < lrcR.count && lrcR[i].isFinite) ? lrcR[i] : 100.0
            let uR = (i < uncR.count && uncR[i].isFinite) ? uncR[i] : 10.0
            fbRFlow[i] = min(100.0, hypot(eR, uR))
        }

        let tauFB = Float(max(2.0, 0.004 * Double(srcW)))
        let depthSign: Float = isSwapped ? 1.0 : -1.0
        let cleanULR = sanitizeHorizontalFlow(
            rawU: rawULR, fbErr: fbLFlow, tauFB: tauFB * 1.5,
            width: fw, height: fh, preferLargerValue: (depthSign < 0)
        )
        let cleanURL = sanitizeHorizontalFlow(
            rawU: rawURL, fbErr: fbRFlow, tauFB: tauFB * 1.5,
            width: fw, height: fh, preferLargerValue: (depthSign > 0)
        )

        let scalePx = Float(width) / Float(srcW)
        let dtxOut = Float(shiftDeltaX) * scalePx
        let halfShiftFlowX = Float(0.5 * shiftDeltaX) * Float(fw) / Float(srcW)

        var outULR = [Float](repeating: 0, count: nOut)
        var outURL = [Float](repeating: 0, count: nOut)
        var outFBL = [Float](repeating: 0, count: nOut)
        var outFBR = [Float](repeating: 0, count: nOut)

        let stepX = Float(fw) / Float(width)
        let stepY = Float(fh) / Float(height)
        let maxFX = Float(fw - 1)
        let maxFY = Float(fh - 1)

        @inline(__always)
        func sampleBilinear(_ arr: [Float], _ fx: Float, _ fy: Float) -> Float {
            let cx = min(maxFX, max(0, fx))
            let cy = min(maxFY, max(0, fy))
            let x0 = Int(floor(cx))
            let y0 = Int(floor(cy))
            let x1 = min(fw - 1, x0 + 1)
            let y1 = min(fh - 1, y0 + 1)
            let wx = cx - Float(x0)
            let wy = cy - Float(y0)
            let r0 = y0 * fw
            let r1 = y1 * fw
            let v00 = arr[r0 + x0]
            let v10 = arr[r0 + x1]
            let v01 = arr[r1 + x0]
            let v11 = arr[r1 + x1]
            let top = v00 + (v10 - v00) * wx
            let bot = v01 + (v11 - v01) * wx
            return top + (bot - top) * wy
        }

        for y in 0..<height {
            let fy = (Float(y) + 0.5) * stepY - 0.5
            let row = y * width
            for x in 0..<width {
                let fxBase = (Float(x) + 0.5) * stepX - 0.5
                let fxL = fxBase + halfShiftFlowX
                let fxR = fxBase - halfShiftFlowX
                let idx = row + x
                outULR[idx] = sampleBilinear(cleanULR, fxL, fy) * scalePx + dtxOut
                outURL[idx] = sampleBilinear(cleanURL, fxR, fy) * scalePx - dtxOut
                outFBL[idx] = sampleBilinear(fbLFlow, fxL, fy) * scalePx
                outFBR[idx] = sampleBilinear(fbRFlow, fxR, fy) * scalePx
            }
        }

        return StudioRAFTRebaselineField(
            width: width,
            height: height,
            uLR: outULR,
            uRL: outURL,
            fbL: outFBL,
            fbR: outFBR,
            inlierRatio: waft.lrcInlierRatio,
            isReliable: true,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX
        )
    }

    // MARK: - Single-Call Convenience API

    /// 単発呼び出し用：フローから視差フィールド準備＋両眼 Re-baselining 合成まで一括実行する。
    public static func rebaseline(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        width: Int,
        height: Int,
        flow: StudioRAFTFlowResult,
        scale: Double,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        cardMask: [UInt8]? = nil,
        options: StudioRAFTRebaselinerOptions = .init()
    ) -> StudioRAFTRebaselinerResult {
        let clampedScale = min(options.maxScale, max(options.minScale, scale))
        if abs(clampedScale - 1.0) < 1e-4 {
            return StudioRAFTRebaselinerResult(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                width: width,
                height: height,
                appliedScale: 1.0,
                wasBypassed: true,
                bypassReason: "Identity scale (1.0)",
                usedMetal: false,
                elapsedMs: 0.0
            )
        }
        let field = prepareField(
            flow: flow,
            width: width,
            height: height,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX,
            cardMask: cardMask,
            options: options
        )
        return synthesize(
            leftRGB: leftRGB,
            rightRGB: rightRGB,
            field: field,
            scale: clampedScale,
            options: options
        )
    }

    // MARK: - Fast Synthesize API (Reuses Prepared Field for <15ms Interactive Drag)

    /// 事前構築済み `StudioRAFTRebaselineField` を用いて新両眼ペアを合成する。
    /// - `abs(scale - 1.0) < 1e-4`: 完全バイパス（オリジナル配列をそのまま返却・ビット完全一致）
    /// - `!field.isReliable`: 安全バイパス（インライア不足による幾何破綻を防止）
    public static func synthesize(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        scale: Double,
        options: StudioRAFTRebaselinerOptions = .init()
    ) -> StudioRAFTRebaselinerResult {
        let w = field.width
        let h = field.height
        let expectedBytes = w * h * 3
        let clampedScale = min(options.maxScale, max(options.minScale, scale))

        if abs(clampedScale - 1.0) < 1e-4 {
            return StudioRAFTRebaselinerResult(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                width: w,
                height: h,
                appliedScale: 1.0,
                wasBypassed: true,
                bypassReason: "Identity scale (1.0)",
                usedMetal: false,
                elapsedMs: 0.0
            )
        }

        guard w >= 16, h >= 16,
              leftRGB.count == expectedBytes,
              rightRGB.count == expectedBytes else {
            return StudioRAFTRebaselinerResult(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                width: w,
                height: h,
                appliedScale: 1.0,
                wasBypassed: true,
                bypassReason: "Invalid input buffer dimensions",
                usedMetal: false,
                elapsedMs: 0.0
            )
        }

        guard field.isReliable else {
            return StudioRAFTRebaselinerResult(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                width: w,
                height: h,
                appliedScale: 1.0,
                wasBypassed: true,
                bypassReason: String(format: "Insufficient RAFT inliers (%.1f%% < %.1f%%)", field.inlierRatio * 100.0, options.minInlierRatio * 100.0),
                usedMetal: false,
                elapsedMs: 0.0
            )
        }

        let start = CFAbsoluteTimeGetCurrent()
        if options.useMetal,
           let (outL, outR) = synthesizeWithMetal(
               leftRGB: leftRGB,
               rightRGB: rightRGB,
               field: field,
               scale: clampedScale,
               options: options
           ) {
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            return StudioRAFTRebaselinerResult(
                leftRGB: outL,
                rightRGB: outR,
                width: w,
                height: h,
                appliedScale: clampedScale,
                wasBypassed: false,
                bypassReason: nil,
                usedMetal: true,
                elapsedMs: ms
            )
        }

        let (cpuL, cpuR) = synthesizeWithCPU(
            leftRGB: leftRGB,
            rightRGB: rightRGB,
            field: field,
            scale: clampedScale,
            options: options
        )
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        return StudioRAFTRebaselinerResult(
            leftRGB: cpuL,
            rightRGB: cpuR,
            width: w,
            height: h,
            appliedScale: clampedScale,
            wasBypassed: false,
            bypassReason: nil,
            usedMetal: false,
            elapsedMs: ms
        )
    }

    // MARK: - Arbitrary Single Virtual View Synthesis (Smooth Wiggle / Quilt / Lenticular)

    /// 事前構築済み `StudioRAFTRebaselineField` を用いて、任意の仮想視点 `t` の 1 枚画像を合成する。
    /// - `t == 0.0`: 左眼画像をそのまま返却（完全バイパス）
    /// - `t == 1.0`: 右眼画像をそのまま返却（完全バイパス）
    /// - `0.0 < t < 1.0`: 双方向 Z-Buffer 前方スプラッティング＋信頼度融合（内挿）
    /// - `t < 0.0` / `t > 1.0`: 片眼 Z-Buffer 前方ワープ＋背景優先補完（微小外挿、最大 `[-0.35, 1.35]` にクランプ）
    public static func synthesizeView(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        t: Double,
        options: StudioRAFTRebaselinerOptions = .init()
    ) -> StudioRAFTNovelViewResult {
        let w = field.width
        let h = field.height
        let expectedBytes = w * h * 3
        let clampedT = min(1.35, max(-0.35, t))

        if abs(clampedT) < 1e-4 {
            return StudioRAFTNovelViewResult(
                rgb: leftRGB, width: w, height: h, appliedT: 0.0,
                wasBypassed: true, bypassReason: "Identity left view (t=0.0)",
                usedMetal: false, elapsedMs: 0.0
            )
        }
        if abs(clampedT - 1.0) < 1e-4 {
            return StudioRAFTNovelViewResult(
                rgb: rightRGB, width: w, height: h, appliedT: 1.0,
                wasBypassed: true, bypassReason: "Identity right view (t=1.0)",
                usedMetal: false, elapsedMs: 0.0
            )
        }

        guard w >= 16, h >= 16,
              leftRGB.count == expectedBytes,
              rightRGB.count == expectedBytes else {
            return StudioRAFTNovelViewResult(
                rgb: clampedT < 0.5 ? leftRGB : rightRGB,
                width: w, height: h, appliedT: clampedT < 0.5 ? 0.0 : 1.0,
                wasBypassed: true, bypassReason: "Invalid input buffer dimensions",
                usedMetal: false, elapsedMs: 0.0
            )
        }

        guard field.isReliable else {
            return StudioRAFTNovelViewResult(
                rgb: clampedT < 0.5 ? leftRGB : rightRGB,
                width: w, height: h, appliedT: clampedT < 0.5 ? 0.0 : 1.0,
                wasBypassed: true,
                bypassReason: String(format: "Unreliable disparity field (%.1f%%)", field.inlierRatio * 100.0),
                usedMetal: false, elapsedMs: 0.0
            )
        }

        let start = CFAbsoluteTimeGetCurrent()
        if options.useMetal,
           let outRGB = synthesizeSingleViewWithMetal(
               leftRGB: leftRGB,
               rightRGB: rightRGB,
               field: field,
               targetT: Float(clampedT),
               options: options
           ) {
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            return StudioRAFTNovelViewResult(
                rgb: outRGB, width: w, height: h, appliedT: clampedT,
                wasBypassed: false, bypassReason: nil,
                usedMetal: true, elapsedMs: ms
            )
        }

        let cpuRGB = synthesizeSingleViewWithCPU(
            leftRGB: leftRGB,
            rightRGB: rightRGB,
            field: field,
            targetT: Float(clampedT),
            options: options
        )
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        return StudioRAFTNovelViewResult(
            rgb: cpuRGB, width: w, height: h, appliedT: clampedT,
            wasBypassed: false, bypassReason: nil,
            usedMetal: false, elapsedMs: ms
        )
    }

    private static func synthesizeSingleViewWithMetal(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        targetT: Float,
        options: StudioRAFTRebaselinerOptions
    ) -> [UInt8]? {
        let pipe = MetalPipeline.shared
        guard pipe.isAvailable,
              let queue = pipe.queue,
              let clearState = pipe.clearState,
              let splatZState = pipe.splatZState,
              let splatColorState = pipe.splatColorState,
              let fuseState = pipe.fuseState,
              let inpaintState = pipe.inpaintState else {
            return nil
        }

        let w = field.width
        let h = field.height
        let n = w * h
        let isInterp = (targetT > 0.0 && targetT < 1.0)
        let depthSign: Float = field.isSwapped ? 1.0 : -1.0
        let spanJump = max(2.5, Float(w) * 0.005)

        let mode: Int32
        let shiftL: Float
        let shiftR: Float
        if isInterp {
            mode = 0
            shiftL = targetT
            shiftR = 1.0 - targetT
        } else if targetT < 0.0 {
            mode = 1
            shiftL = targetT
            shiftR = 0.0
        } else {
            mode = 2
            shiftL = 0.0
            shiftR = 1.0 - targetT
        }

        pipe.lock.lock()
        defer { pipe.lock.unlock() }

        return autoreleasepool {
            guard let sb = pipe.obtainScratchLocked(pixelCount: n),
                  let cmdBuf = queue.makeCommandBuffer() else {
                return nil
            }

            let byteRGB = n * 3
            let byteFloat = n * MemoryLayout<Float>.size
            leftRGB.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufSrcL.contents(), base, byteRGB) }
            }
            rightRGB.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufSrcR.contents(), base, byteRGB) }
            }
            field.uLR.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufULR.contents(), base, byteFloat) }
            }
            field.uRL.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufURL.contents(), base, byteFloat) }
            }
            field.fbL.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufFBL.contents(), base, byteFloat) }
            }
            field.fbR.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufFBR.contents(), base, byteFloat) }
            }

            var uniforms = RebaselineUniforms(
                width: Int32(w),
                height: Int32(h),
                shiftFactorL: shiftL,
                shiftFactorR: shiftR,
                depthSign: depthSign,
                tauZ: options.zDepthStepThresholdPx,
                fbSigma: max(0.25, options.fbSigmaPx),
                spanJumpThresh: spanJump,
                blendWeightR: min(1.0, max(0.0, targetT)),
                mode: mode,
                maxInpaintRadius: isInterp ? 32 : 96
            )

            let tg2D = MTLSize(width: 16, height: 16, depth: 1)
            let grid2D = MTLSize(width: w, height: h, depth: 1)

            if let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(clearState)
                enc.setBuffer(sb.bufZL, offset: 0, index: 0)
                enc.setBuffer(sb.bufZR, offset: 0, index: 1)
                enc.setBuffer(sb.bufAccumL, offset: 0, index: 2)
                enc.setBuffer(sb.bufAccumR, offset: 0, index: 3)
                enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 4)
                enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                enc.endEncoding()
            }
            if let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(splatZState)
                enc.setBuffer(sb.bufULR, offset: 0, index: 0)
                enc.setBuffer(sb.bufURL, offset: 0, index: 1)
                enc.setBuffer(sb.bufZL, offset: 0, index: 2)
                enc.setBuffer(sb.bufZR, offset: 0, index: 3)
                enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 4)
                enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                enc.endEncoding()
            }
            if let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(splatColorState)
                enc.setBuffer(sb.bufSrcL, offset: 0, index: 0)
                enc.setBuffer(sb.bufSrcR, offset: 0, index: 1)
                enc.setBuffer(sb.bufULR, offset: 0, index: 2)
                enc.setBuffer(sb.bufURL, offset: 0, index: 3)
                enc.setBuffer(sb.bufFBL, offset: 0, index: 4)
                enc.setBuffer(sb.bufFBR, offset: 0, index: 5)
                enc.setBuffer(sb.bufZL, offset: 0, index: 6)
                enc.setBuffer(sb.bufZR, offset: 0, index: 7)
                enc.setBuffer(sb.bufAccumL, offset: 0, index: 8)
                enc.setBuffer(sb.bufAccumR, offset: 0, index: 9)
                enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 10)
                enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                enc.endEncoding()
            }
            if let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(fuseState)
                enc.setBuffer(sb.bufZL, offset: 0, index: 0)
                enc.setBuffer(sb.bufZR, offset: 0, index: 1)
                enc.setBuffer(sb.bufAccumL, offset: 0, index: 2)
                enc.setBuffer(sb.bufAccumR, offset: 0, index: 3)
                enc.setBuffer(sb.bufFusedRGBA, offset: 0, index: 4)
                enc.setBuffer(sb.bufFusedZ, offset: 0, index: 5)
                enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 6)
                enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                enc.endEncoding()
            }
            if let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(inpaintState)
                enc.setBuffer(sb.bufFusedRGBA, offset: 0, index: 0)
                enc.setBuffer(sb.bufFusedZ, offset: 0, index: 1)
                enc.setBuffer(sb.bufOutL, offset: 0, index: 2)
                enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 3)
                enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                enc.endEncoding()
            }

            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            guard cmdBuf.status == .completed else { return nil }

            return [UInt8](unsafeUninitializedCapacity: byteRGB) { dst, count in
                if let base = dst.baseAddress {
                    memcpy(base, sb.bufOutL.contents(), byteRGB)
                }
                count = byteRGB
            }
        }
    }

    private static func synthesizeSingleViewWithCPU(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        targetT: Float,
        options: StudioRAFTRebaselinerOptions
    ) -> [UInt8] {
        // scale = 1 - 2 * targetT とすると tL = targetT になる（内挿・左外挿とも完全一致）
        if targetT <= 0.5 {
            let synthScale = 1.0 - 2.0 * Double(targetT)
            let (outL, _) = synthesizeWithCPU(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                field: field,
                scale: synthScale,
                options: options
            )
            return outL
        } else {
            let synthScale = 2.0 * Double(targetT) - 1.0
            let (_, outR) = synthesizeWithCPU(
                leftRGB: leftRGB,
                rightRGB: rightRGB,
                field: field,
                scale: synthScale,
                options: options
            )
            return outR
        }
    }

    // MARK: - Metal 3-Pass GPU Implementation

    private static func synthesizeWithMetal(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        scale: Double,
        options: StudioRAFTRebaselinerOptions
    ) -> ([UInt8], [UInt8])? {
        let pipe = MetalPipeline.shared
        guard pipe.isAvailable,
              let queue = pipe.queue,
              let clearState = pipe.clearState,
              let splatZState = pipe.splatZState,
              let splatColorState = pipe.splatColorState,
              let fuseState = pipe.fuseState,
              let inpaintState = pipe.inpaintState else {
            return nil
        }

        let w = field.width
        let h = field.height
        let n = w * h
        let tL = Float(0.5 - 0.5 * scale)
        let tR = Float(0.5 + 0.5 * scale)
        let isInterpolation = (scale < 1.0)
        let depthSign: Float = field.isSwapped ? 1.0 : -1.0
        let spanJump = max(2.5, Float(w) * 0.005)

        pipe.lock.lock()
        defer { pipe.lock.unlock() }

        return autoreleasepool {
            guard let sb = pipe.obtainScratchLocked(pixelCount: n),
                  let cmdBuf = queue.makeCommandBuffer() else {
                return nil
            }

            let byteRGB = n * 3
            let byteFloat = n * MemoryLayout<Float>.size
            leftRGB.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufSrcL.contents(), base, byteRGB) }
            }
            rightRGB.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufSrcR.contents(), base, byteRGB) }
            }
            field.uLR.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufULR.contents(), base, byteFloat) }
            }
            field.uRL.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufURL.contents(), base, byteFloat) }
            }
            field.fbL.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufFBL.contents(), base, byteFloat) }
            }
            field.fbR.withUnsafeBytes { raw in
                if let base = raw.baseAddress { memcpy(sb.bufFBR.contents(), base, byteFloat) }
            }

            let bufSrcL = sb.bufSrcL
            let bufSrcR = sb.bufSrcR
            let bufULR = sb.bufULR
            let bufURL = sb.bufURL
            let bufFBL = sb.bufFBL
            let bufFBR = sb.bufFBR
            let bufZL = sb.bufZL
            let bufZR = sb.bufZR
            let bufAccumL = sb.bufAccumL
            let bufAccumR = sb.bufAccumR
            let bufFusedRGBA = sb.bufFusedRGBA
            let bufFusedZ = sb.bufFusedZ
            let bufOutL = sb.bufOutL
            let bufOutR = sb.bufOutR

            let tg2D = MTLSize(width: 16, height: 16, depth: 1)
            let grid2D = MTLSize(width: w, height: h, depth: 1)

            func encodeEyeView(
                targetT: Float,
                isRightEyeOutput: Bool,
                outRGB: MTLBuffer
            ) {
                let mode: Int32
                let shiftL: Float
                let shiftR: Float
                if isInterpolation {
                    mode = 0
                    shiftL = targetT
                    shiftR = 1.0 - targetT
                } else if !isRightEyeOutput {
                    // 外挿左眼: 元左眼のみから x' = x_L + t_L * u_LR (t_L < 0)
                    mode = 1
                    shiftL = targetT
                    shiftR = 0.0
                } else {
                    // 外挿右眼: 元右眼のみから x' = x_R + (1 - t_R) * u_RL (1 - t_R < 0)
                    mode = 2
                    shiftL = 0.0
                    shiftR = 1.0 - targetT
                }

                var uniforms = RebaselineUniforms(
                    width: Int32(w),
                    height: Int32(h),
                    shiftFactorL: shiftL,
                    shiftFactorR: shiftR,
                    depthSign: depthSign,
                    tauZ: options.zDepthStepThresholdPx,
                    fbSigma: max(0.25, options.fbSigmaPx),
                    spanJumpThresh: spanJump,
                    blendWeightR: min(1.0, max(0.0, targetT)),
                    mode: mode,
                    maxInpaintRadius: isInterpolation ? 32 : 96
                )

                // Pass 0: Clear atomic Z & accum buffers
                if let enc = cmdBuf.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(clearState)
                    enc.setBuffer(bufZL, offset: 0, index: 0)
                    enc.setBuffer(bufZR, offset: 0, index: 1)
                    enc.setBuffer(bufAccumL, offset: 0, index: 2)
                    enc.setBuffer(bufAccumR, offset: 0, index: 3)
                    enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 4)
                    enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                    enc.endEncoding()
                }

                // Pass 1A: Forward Z-buffer prepass (atomic_max)
                if let enc = cmdBuf.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(splatZState)
                    enc.setBuffer(bufULR, offset: 0, index: 0)
                    enc.setBuffer(bufURL, offset: 0, index: 1)
                    enc.setBuffer(bufZL, offset: 0, index: 2)
                    enc.setBuffer(bufZR, offset: 0, index: 3)
                    enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 4)
                    enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                    enc.endEncoding()
                }

                // Pass 1B: Forward color + FB-confidence weight accumulation (depth-tested against Z-buffer)
                if let enc = cmdBuf.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(splatColorState)
                    enc.setBuffer(bufSrcL, offset: 0, index: 0)
                    enc.setBuffer(bufSrcR, offset: 0, index: 1)
                    enc.setBuffer(bufULR, offset: 0, index: 2)
                    enc.setBuffer(bufURL, offset: 0, index: 3)
                    enc.setBuffer(bufFBL, offset: 0, index: 4)
                    enc.setBuffer(bufFBR, offset: 0, index: 5)
                    enc.setBuffer(bufZL, offset: 0, index: 6)
                    enc.setBuffer(bufZR, offset: 0, index: 7)
                    enc.setBuffer(bufAccumL, offset: 0, index: 8)
                    enc.setBuffer(bufAccumR, offset: 0, index: 9)
                    enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 10)
                    enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                    enc.endEncoding()
                }

                // Pass 2: Z-priority bidirectional fusion
                if let enc = cmdBuf.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(fuseState)
                    enc.setBuffer(bufZL, offset: 0, index: 0)
                    enc.setBuffer(bufZR, offset: 0, index: 1)
                    enc.setBuffer(bufAccumL, offset: 0, index: 2)
                    enc.setBuffer(bufAccumR, offset: 0, index: 3)
                    enc.setBuffer(bufFusedRGBA, offset: 0, index: 4)
                    enc.setBuffer(bufFusedZ, offset: 0, index: 5)
                    enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 6)
                    enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                    enc.endEncoding()
                }

                // Pass 3: Background-priority slit/disocclusion inpainting & border safe clamp
                if let enc = cmdBuf.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(inpaintState)
                    enc.setBuffer(bufFusedRGBA, offset: 0, index: 0)
                    enc.setBuffer(bufFusedZ, offset: 0, index: 1)
                    enc.setBuffer(outRGB, offset: 0, index: 2)
                    enc.setBytes(&uniforms, length: MemoryLayout<RebaselineUniforms>.size, index: 3)
                    enc.dispatchThreads(grid2D, threadsPerThreadgroup: tg2D)
                    enc.endEncoding()
                }
            }

            encodeEyeView(targetT: tL, isRightEyeOutput: false, outRGB: bufOutL)
            encodeEyeView(targetT: tR, isRightEyeOutput: true, outRGB: bufOutR)

            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            guard cmdBuf.status == .completed else { return nil }

            let outRGBL = [UInt8](unsafeUninitializedCapacity: byteRGB) { dst, count in
                if let base = dst.baseAddress {
                    memcpy(base, bufOutL.contents(), byteRGB)
                }
                count = byteRGB
            }
            let outRGBR = [UInt8](unsafeUninitializedCapacity: byteRGB) { dst, count in
                if let base = dst.baseAddress {
                    memcpy(base, bufOutR.contents(), byteRGB)
                }
                count = byteRGB
            }
            return (outRGBL, outRGBR)
        }
    }

    // MARK: - CPU Reference Fallback (Exact Mathematical Parity with Metal 3-Pass)

    private static func synthesizeWithCPU(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        field: StudioRAFTRebaselineField,
        scale: Double,
        options: StudioRAFTRebaselinerOptions
    ) -> ([UInt8], [UInt8]) {
        let w = field.width
        let h = field.height
        let tL = Float(0.5 - 0.5 * scale)
        let tR = Float(0.5 + 0.5 * scale)
        let isInterp = (scale < 1.0)
        let depthSign: Float = field.isSwapped ? 1.0 : -1.0
        let spanJump = max(2.5, Float(w) * 0.005)
        let fbSigma = max(0.25, options.fbSigmaPx)

        func renderEye(targetT: Float, isRightEyeOutput: Bool) -> [UInt8] {
            let n = w * h
            var zL = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
            var zR = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
            var sumRL = [Float](repeating: 0, count: n)
            var sumGL = [Float](repeating: 0, count: n)
            var sumBL = [Float](repeating: 0, count: n)
            var sumWL = [Float](repeating: 0, count: n)
            var sumRR = [Float](repeating: 0, count: n)
            var sumGR = [Float](repeating: 0, count: n)
            var sumBR = [Float](repeating: 0, count: n)
            var sumWR = [Float](repeating: 0, count: n)

            let useL = isInterp || !isRightEyeOutput
            let useR = isInterp || isRightEyeOutput
            let shiftL = targetT
            let shiftR = 1.0 - targetT

            func splatSource(
                srcRGB: [UInt8],
                uArr: [Float],
                fbArr: [Float],
                shiftFactor: Float,
                zSign: Float,
                zBuf: inout [Float],
                accR: inout [Float],
                accG: inout [Float],
                accB: inout [Float],
                accW: inout [Float]
            ) {
                // Pass 1A: Z prepass
                for y in 0..<h {
                    let row = y * w
                    for x in 0..<w {
                        let idx = row + x
                        let u0 = uArr[idx]
                        let z0 = zSign * u0
                        let x0 = Float(x) + shiftFactor * u0
                        let ix0 = Int(x0.rounded())
                        if ix0 >= 0 && ix0 < w {
                            if z0 > zBuf[row + ix0] { zBuf[row + ix0] = z0 }
                        }
                        if x + 1 < w {
                            let u1 = uArr[idx + 1]
                            if abs(u1 - u0) <= spanJump {
                                let x1 = Float(x + 1) + shiftFactor * u1
                                let lo = max(0, Int(ceil(min(x0, x1))))
                                let hi = min(w - 1, Int(floor(max(x0, x1))))
                                if lo <= hi && (hi - lo) <= 6 {
                                    let z1 = zSign * u1
                                    let dxSpan = max(1e-4, abs(x1 - x0))
                                    for ix in lo...hi {
                                        let frac = min(1.0, max(0.0, abs(Float(ix) - x0) / dxSpan))
                                        let z = z0 + (z1 - z0) * frac
                                        if z > zBuf[row + ix] { zBuf[row + ix] = z }
                                    }
                                }
                            }
                        }
                    }
                }
                // Pass 1B: Color accumulate
                for y in 0..<h {
                    let row = y * w
                    for x in 0..<w {
                        let idx = row + x
                        let u0 = uArr[idx]
                        let z0 = zSign * u0
                        let x0 = Float(x) + shiftFactor * u0
                        let conf0 = max(0.02, exp(-max(0, fbArr[idx]) / fbSigma))
                        let r0 = Float(srcRGB[idx * 3])
                        let g0 = Float(srcRGB[idx * 3 + 1])
                        let b0 = Float(srcRGB[idx * 3 + 2])
                        let ix0 = Int(x0.rounded())
                        if ix0 >= 0 && ix0 < w && z0 + 1.0 >= zBuf[row + ix0] {
                            let d = row + ix0
                            accR[d] += r0 * conf0; accG[d] += g0 * conf0; accB[d] += b0 * conf0; accW[d] += conf0
                        }
                        if x + 1 < w {
                            let u1 = uArr[idx + 1]
                            if abs(u1 - u0) <= spanJump {
                                let x1 = Float(x + 1) + shiftFactor * u1
                                let lo = max(0, Int(ceil(min(x0, x1))))
                                let hi = min(w - 1, Int(floor(max(x0, x1))))
                                if lo <= hi && (hi - lo) <= 6 {
                                    let z1 = zSign * u1
                                    let conf1 = max(0.02, exp(-max(0, fbArr[idx + 1]) / fbSigma))
                                    let r1 = Float(srcRGB[(idx + 1) * 3])
                                    let g1 = Float(srcRGB[(idx + 1) * 3 + 1])
                                    let b1 = Float(srcRGB[(idx + 1) * 3 + 2])
                                    let dxSpan = max(1e-4, abs(x1 - x0))
                                    for ix in lo...hi {
                                        let frac = min(1.0, max(0.0, abs(Float(ix) - x0) / dxSpan))
                                        let z = z0 + (z1 - z0) * frac
                                        let d = row + ix
                                        if z + 1.0 >= zBuf[d] {
                                            let wC = (conf0 + (conf1 - conf0) * frac) * 0.5
                                            accR[d] += (r0 + (r1 - r0) * frac) * wC
                                            accG[d] += (g0 + (g1 - g0) * frac) * wC
                                            accB[d] += (b0 + (b1 - b0) * frac) * wC
                                            accW[d] += wC
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if useL {
                splatSource(srcRGB: leftRGB, uArr: field.uLR, fbArr: field.fbL, shiftFactor: shiftL, zSign: depthSign,
                            zBuf: &zL, accR: &sumRL, accG: &sumGL, accB: &sumBL, accW: &sumWL)
            }
            if useR {
                splatSource(srcRGB: rightRGB, uArr: field.uRL, fbArr: field.fbR, shiftFactor: shiftR, zSign: -depthSign,
                            zBuf: &zR, accR: &sumRR, accG: &sumGR, accB: &sumBR, accW: &sumWR)
            }

            // Pass 2: Z-priority fusion
            var fusedRGB = [UInt8](repeating: 0, count: n * 3)
            var fusedValid = [UInt8](repeating: 0, count: n)
            var fusedZ = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
            let wDistR = min(1.0, max(0.0, targetT))
            let wDistL = 1.0 - wDistR
            let tauZ = options.zDepthStepThresholdPx

            for i in 0..<n {
                let hasL = useL && sumWL[i] > 1e-5
                let hasR = useR && sumWR[i] > 1e-5
                if !hasL && !hasR { continue }
                let r: Float, g: Float, b: Float, z: Float
                if hasL && !hasR {
                    r = sumRL[i] / sumWL[i]; g = sumGL[i] / sumWL[i]; b = sumBL[i] / sumWL[i]; z = zL[i]
                } else if !hasL && hasR {
                    r = sumRR[i] / sumWR[i]; g = sumGR[i] / sumWR[i]; b = sumBR[i] / sumWR[i]; z = zR[i]
                } else if zL[i] - zR[i] > tauZ {
                    r = sumRL[i] / sumWL[i]; g = sumGL[i] / sumWL[i]; b = sumBL[i] / sumWL[i]; z = zL[i]
                } else if zR[i] - zL[i] > tauZ {
                    r = sumRR[i] / sumWR[i]; g = sumGR[i] / sumWR[i]; b = sumBR[i] / sumWR[i]; z = zR[i]
                } else {
                    let wl = wDistL * sumWL[i]
                    let wr = wDistR * sumWR[i]
                    let inv = 1.0 / max(1e-6, wl + wr)
                    r = (wDistL * sumRL[i] + wDistR * sumRR[i]) * inv
                    g = (wDistL * sumGL[i] + wDistR * sumGR[i]) * inv
                    b = (wDistL * sumBL[i] + wDistR * sumBR[i]) * inv
                    z = (wl * zL[i] + wr * zR[i]) * inv
                }
                fusedRGB[i * 3] = UInt8(min(255, max(0, Int(r.rounded()))))
                fusedRGB[i * 3 + 1] = UInt8(min(255, max(0, Int(g.rounded()))))
                fusedRGB[i * 3 + 2] = UInt8(min(255, max(0, Int(b.rounded()))))
                fusedValid[i] = 255
                fusedZ[i] = z
            }

            // Pass 3: Background-priority horizontal slit/disocclusion inpainting
            var outRGB = fusedRGB
            let maxRad = isInterp ? 32 : 96
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    let idx = row + x
                    if fusedValid[idx] != 0 { continue }
                    var leftX = -1
                    var rightX = -1
                    for d in 1...maxRad {
                        if leftX < 0 && x - d >= 0 && fusedValid[row + x - d] != 0 { leftX = x - d }
                        if rightX < 0 && x + d < w && fusedValid[row + x + d] != 0 { rightX = x + d }
                        if leftX >= 0 && rightX >= 0 { break }
                    }
                    if leftX >= 0 && rightX >= 0 {
                        let li = row + leftX
                        let ri = row + rightX
                        let zl = fusedZ[li]
                        let zr = fusedZ[ri]
                        if zl + 1.5 < zr {
                            outRGB[idx * 3] = fusedRGB[li * 3]
                            outRGB[idx * 3 + 1] = fusedRGB[li * 3 + 1]
                            outRGB[idx * 3 + 2] = fusedRGB[li * 3 + 2]
                        } else if zr + 1.5 < zl {
                            outRGB[idx * 3] = fusedRGB[ri * 3]
                            outRGB[idx * 3 + 1] = fusedRGB[ri * 3 + 1]
                            outRGB[idx * 3 + 2] = fusedRGB[ri * 3 + 2]
                        } else {
                            let dl = Float(x - leftX)
                            let dr = Float(rightX - x)
                            let wl = dr / (dl + dr)
                            let wr = dl / (dl + dr)
                            outRGB[idx * 3] = UInt8(min(255, max(0, Int((wl * Float(fusedRGB[li * 3]) + wr * Float(fusedRGB[ri * 3])).rounded()))))
                            outRGB[idx * 3 + 1] = UInt8(min(255, max(0, Int((wl * Float(fusedRGB[li * 3 + 1]) + wr * Float(fusedRGB[ri * 3 + 1])).rounded()))))
                            outRGB[idx * 3 + 2] = UInt8(min(255, max(0, Int((wl * Float(fusedRGB[li * 3 + 2]) + wr * Float(fusedRGB[ri * 3 + 2])).rounded()))))
                        }
                    } else if leftX >= 0 {
                        let li = row + leftX
                        outRGB[idx * 3] = fusedRGB[li * 3]; outRGB[idx * 3 + 1] = fusedRGB[li * 3 + 1]; outRGB[idx * 3 + 2] = fusedRGB[li * 3 + 2]
                    } else if rightX >= 0 {
                        let ri = row + rightX
                        outRGB[idx * 3] = fusedRGB[ri * 3]; outRGB[idx * 3 + 1] = fusedRGB[ri * 3 + 1]; outRGB[idx * 3 + 2] = fusedRGB[ri * 3 + 2]
                    } else {
                        // 上下フォールバック
                        var found = -1
                        for d in 1...min(32, h) {
                            if y - d >= 0 && fusedValid[(y - d) * w + x] != 0 { found = (y - d) * w + x; break }
                            if y + d < h && fusedValid[(y + d) * w + x] != 0 { found = (y + d) * w + x; break }
                        }
                        if found >= 0 {
                            outRGB[idx * 3] = fusedRGB[found * 3]; outRGB[idx * 3 + 1] = fusedRGB[found * 3 + 1]; outRGB[idx * 3 + 2] = fusedRGB[found * 3 + 2]
                        }
                    }
                }
            }
            return outRGB
        }

        let outL = renderEye(targetT: tL, isRightEyeOutput: false)
        let outR = renderEye(targetT: tR, isRightEyeOutput: true)
        return (outL, outR)
    }

    // MARK: - Helpers

    private static func sanitizeHorizontalFlow(
        rawU: [Float],
        fbErr: [Float],
        tauFB: Float,
        width w: Int,
        height h: Int,
        preferLargerValue: Bool
    ) -> [Float] {
        var out = rawU
        var leftVal = [Float](repeating: .nan, count: w)
        var rightVal = [Float](repeating: .nan, count: w)
        for y in 0..<h {
            let row = y * w
            var lastL: Float = .nan
            for x in 0..<w {
                let idx = row + x
                if rawU[idx].isFinite && fbErr[idx] <= tauFB {
                    lastL = rawU[idx]
                }
                leftVal[x] = lastL
            }
            var lastR: Float = .nan
            for x in stride(from: w - 1, through: 0, by: -1) {
                let idx = row + x
                if rawU[idx].isFinite && fbErr[idx] <= tauFB {
                    lastR = rawU[idx]
                }
                rightVal[x] = lastR
            }
            for x in 0..<w {
                let idx = row + x
                if rawU[idx].isFinite && fbErr[idx] <= tauFB { continue }
                let l = leftVal[x]
                let r = rightVal[x]
                if l.isFinite && r.isFinite {
                    out[idx] = preferLargerValue ? max(l, r) : min(l, r)
                } else if l.isFinite {
                    out[idx] = l
                } else if r.isFinite {
                    out[idx] = r
                } else if !rawU[idx].isFinite {
                    out[idx] = 0.0
                }
            }
        }
        return out
    }

    private static func computeBackwardFBError(
        bX: [Float], bY: [Float],
        fX: [Float], fY: [Float],
        fw: Int, fh: Int,
        srcW: Int, srcH: Int
    ) -> [Float] {
        let n = fw * fh
        var err = [Float](repeating: 1e4, count: n)
        let sx = Float(fw) / Float(max(1, srcW))
        let sy = Float(fh) / Float(max(1, srcH))
        let maxX = Float(fw - 1)
        let maxY = Float(fh - 1)
        for y in 0..<fh {
            let row = y * fw
            for x in 0..<fw {
                let idx = row + x
                let u = bX[idx]
                let v = bY[idx]
                let tx = Float(x) + u * sx
                let ty = Float(y) + v * sy
                if tx < 0 || tx > maxX || ty < 0 || ty > maxY { continue }
                let x0 = Int(floor(tx)), y0 = Int(floor(ty))
                let x1 = min(fw - 1, x0 + 1), y1 = min(fh - 1, y0 + 1)
                let wx = tx - Float(x0), wy = ty - Float(y0)
                let r0 = y0 * fw, r1 = y1 * fw
                let fu = (1 - wy) * ((1 - wx) * fX[r0 + x0] + wx * fX[r0 + x1]) + wy * ((1 - wx) * fX[r1 + x0] + wx * fX[r1 + x1])
                let fv = (1 - wy) * ((1 - wx) * fY[r0 + x0] + wx * fY[r0 + x1]) + wy * ((1 - wx) * fY[r1 + x0] + wx * fY[r1 + x1])
                err[idx] = hypot(u + fu, v + fv)
            }
        }
        return err
    }

    // MARK: - Embedded Metal Shading Language Source

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct RebaselineUniforms {
        int width;
        int height;
        float shiftFactorL;
        float shiftFactorR;
        float depthSign;
        float tauZ;
        float fbSigma;
        float spanJumpThresh;
        float blendWeightR;
        int mode; // 0 = interp (L+R), 1 = extrap left (L only), 2 = extrap right (R only)
        int maxInpaintRadius;
    };

    inline uint encodeZKey(float z) {
        float shifted = clamp((z + 1024.0f) * 4096.0f, 1.0f, 4294967000.0f);
        return (uint)shifted;
    }

    inline float decodeZKey(uint key) {
        return ((float)key / 4096.0f) - 1024.0f;
    }

    kernel void rebaseline_clear(
        device atomic_uint* zL [[buffer(0)]],
        device atomic_uint* zR [[buffer(1)]],
        device atomic_uint* accumL [[buffer(2)]],
        device atomic_uint* accumR [[buffer(3)]],
        constant RebaselineUniforms& u [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if ((int)gid.x >= u.width || (int)gid.y >= u.height) return;
        int idx = (int)gid.y * u.width + (int)gid.x;
        atomic_store_explicit(&zL[idx], 0u, memory_order_relaxed);
        atomic_store_explicit(&zR[idx], 0u, memory_order_relaxed);
        int base = idx * 4;
        for (int k = 0; k < 4; ++k) {
            atomic_store_explicit(&accumL[base + k], 0u, memory_order_relaxed);
            atomic_store_explicit(&accumR[base + k], 0u, memory_order_relaxed);
        }
    }

    inline void splatZSpan(
        int x, int y, int width,
        device const float* uArr,
        float shiftFactor, float zSign, float spanJumpThresh,
        device atomic_uint* zBuf
    ) {
        int row = y * width;
        int idx = row + x;
        float u0 = uArr[idx];
        float z0 = zSign * u0;
        float x0 = (float)x + shiftFactor * u0;
        int ix0 = (int)rint(x0);
        if (ix0 >= 0 && ix0 < width) {
            atomic_fetch_max_explicit(&zBuf[row + ix0], encodeZKey(z0), memory_order_relaxed);
        }
        if (x + 1 < width) {
            float u1 = uArr[idx + 1];
            if (fabs(u1 - u0) <= spanJumpThresh) {
                float x1 = (float)(x + 1) + shiftFactor * u1;
                int lo = max(0, (int)ceil(min(x0, x1)));
                int hi = min(width - 1, (int)floor(max(x0, x1)));
                if (lo <= hi && (hi - lo) <= 6) {
                    float z1 = zSign * u1;
                    float dxSpan = max(1e-4f, fabs(x1 - x0));
                    for (int ix = lo; ix <= hi; ++ix) {
                        float frac = clamp(fabs((float)ix - x0) / dxSpan, 0.0f, 1.0f);
                        float z = mix(z0, z1, frac);
                        atomic_fetch_max_explicit(&zBuf[row + ix], encodeZKey(z), memory_order_relaxed);
                    }
                }
            }
        }
    }

    kernel void rebaseline_splat_z(
        device const float* uLR [[buffer(0)]],
        device const float* uRL [[buffer(1)]],
        device atomic_uint* zL [[buffer(2)]],
        device atomic_uint* zR [[buffer(3)]],
        constant RebaselineUniforms& u [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = (int)gid.x;
        int y = (int)gid.y;
        if (x >= u.width || y >= u.height) return;

        if (u.mode == 0 || u.mode == 1) {
            splatZSpan(x, y, u.width, uLR, u.shiftFactorL, u.depthSign, u.spanJumpThresh, zL);
        }
        if (u.mode == 0 || u.mode == 2) {
            splatZSpan(x, y, u.width, uRL, u.shiftFactorR, -u.depthSign, u.spanJumpThresh, zR);
        }
    }

    inline float3 readRGB(device const uchar* srcRGB, int idx) {
        int s = idx * 3;
        return float3((float)srcRGB[s], (float)srcRGB[s + 1], (float)srcRGB[s + 2]);
    }

    inline void writeRGB(device uchar* outRGB, int idx, uchar3 rgb) {
        int d = idx * 3;
        outRGB[d] = rgb.r;
        outRGB[d + 1] = rgb.g;
        outRGB[d + 2] = rgb.b;
    }

    inline void splatColorSpan(
        int x, int y, int width,
        device const uchar* srcRGB,
        device const float* uArr,
        device const float* fbArr,
        float shiftFactor, float zSign, float spanJumpThresh, float fbSigma,
        device const atomic_uint* zBuf,
        device atomic_uint* accumBuf
    ) {
        int row = y * width;
        int idx = row + x;
        float u0 = uArr[idx];
        float z0 = zSign * u0;
        float x0 = (float)x + shiftFactor * u0;
        float conf0 = max(0.02f, exp(-max(0.0f, fbArr[idx]) / fbSigma));
        float3 c0 = readRGB(srcRGB, idx);
        const uint zTolKey = 4096u; // 1.0 px depth tolerance

        int ix0 = (int)rint(x0);
        if (ix0 >= 0 && ix0 < width) {
            uint bestZ = atomic_load_explicit(&zBuf[row + ix0], memory_order_relaxed);
            uint k0 = encodeZKey(z0);
            if (bestZ > 0u && k0 + zTolKey >= bestZ) {
                uint iw = max(1u, (uint)rint(conf0 * 256.0f));
                int base = (row + ix0) * 4;
                atomic_fetch_add_explicit(&accumBuf[base + 0], (uint)rint(c0.r * (float)iw), memory_order_relaxed);
                atomic_fetch_add_explicit(&accumBuf[base + 1], (uint)rint(c0.g * (float)iw), memory_order_relaxed);
                atomic_fetch_add_explicit(&accumBuf[base + 2], (uint)rint(c0.b * (float)iw), memory_order_relaxed);
                atomic_fetch_add_explicit(&accumBuf[base + 3], iw, memory_order_relaxed);
            }
        }
        if (x + 1 < width) {
            float u1 = uArr[idx + 1];
            if (fabs(u1 - u0) <= spanJumpThresh) {
                float x1 = (float)(x + 1) + shiftFactor * u1;
                int lo = max(0, (int)ceil(min(x0, x1)));
                int hi = min(width - 1, (int)floor(max(x0, x1)));
                if (lo <= hi && (hi - lo) <= 6) {
                    float z1 = zSign * u1;
                    float conf1 = max(0.02f, exp(-max(0.0f, fbArr[idx + 1]) / fbSigma));
                    float3 c1 = readRGB(srcRGB, idx + 1);
                    float dxSpan = max(1e-4f, fabs(x1 - x0));
                    for (int ix = lo; ix <= hi; ++ix) {
                        float frac = clamp(fabs((float)ix - x0) / dxSpan, 0.0f, 1.0f);
                        float z = mix(z0, z1, frac);
                        uint bestZ = atomic_load_explicit(&zBuf[row + ix], memory_order_relaxed);
                        uint kz = encodeZKey(z);
                        if (bestZ > 0u && kz + zTolKey >= bestZ) {
                            float conf = mix(conf0, conf1, frac) * 0.5f;
                            uint iw = max(1u, (uint)rint(conf * 256.0f));
                            float3 c = mix(c0, c1, frac);
                            int base = (row + ix) * 4;
                            atomic_fetch_add_explicit(&accumBuf[base + 0], (uint)rint(c.r * (float)iw), memory_order_relaxed);
                            atomic_fetch_add_explicit(&accumBuf[base + 1], (uint)rint(c.g * (float)iw), memory_order_relaxed);
                            atomic_fetch_add_explicit(&accumBuf[base + 2], (uint)rint(c.b * (float)iw), memory_order_relaxed);
                            atomic_fetch_add_explicit(&accumBuf[base + 3], iw, memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    kernel void rebaseline_splat_color(
        device const uchar* srcL [[buffer(0)]],
        device const uchar* srcR [[buffer(1)]],
        device const float* uLR [[buffer(2)]],
        device const float* uRL [[buffer(3)]],
        device const float* fbL [[buffer(4)]],
        device const float* fbR [[buffer(5)]],
        device const atomic_uint* zL [[buffer(6)]],
        device const atomic_uint* zR [[buffer(7)]],
        device atomic_uint* accumL [[buffer(8)]],
        device atomic_uint* accumR [[buffer(9)]],
        constant RebaselineUniforms& u [[buffer(10)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = (int)gid.x;
        int y = (int)gid.y;
        if (x >= u.width || y >= u.height) return;

        if (u.mode == 0 || u.mode == 1) {
            splatColorSpan(x, y, u.width, srcL, uLR, fbL, u.shiftFactorL, u.depthSign, u.spanJumpThresh, u.fbSigma, zL, accumL);
        }
        if (u.mode == 0 || u.mode == 2) {
            splatColorSpan(x, y, u.width, srcR, uRL, fbR, u.shiftFactorR, -u.depthSign, u.spanJumpThresh, u.fbSigma, zR, accumR);
        }
    }

    kernel void rebaseline_fuse(
        device const uint* zLBuf [[buffer(0)]],
        device const uint* zRBuf [[buffer(1)]],
        device const uint* accumL [[buffer(2)]],
        device const uint* accumR [[buffer(3)]],
        device uchar4* fusedRGBA [[buffer(4)]],
        device float* fusedZ [[buffer(5)]],
        constant RebaselineUniforms& u [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = (int)gid.x;
        int y = (int)gid.y;
        if (x >= u.width || y >= u.height) return;
        int idx = y * u.width + x;
        int base = idx * 4;

        uint wLu = (u.mode == 0 || u.mode == 1) ? accumL[base + 3] : 0u;
        uint wRu = (u.mode == 0 || u.mode == 2) ? accumR[base + 3] : 0u;
        bool hasL = (wLu > 0u && zLBuf[idx] > 0u);
        bool hasR = (wRu > 0u && zRBuf[idx] > 0u);

        if (!hasL && !hasR) {
            fusedRGBA[idx] = uchar4(0, 0, 0, 0);
            fusedZ[idx] = -1e9f;
            return;
        }

        float3 colL = hasL ? (float3((float)accumL[base + 0], (float)accumL[base + 1], (float)accumL[base + 2]) / (float)wLu) : float3(0.0f);
        float3 colR = hasR ? (float3((float)accumR[base + 0], (float)accumR[base + 1], (float)accumR[base + 2]) / (float)wRu) : float3(0.0f);
        float zL = hasL ? decodeZKey(zLBuf[idx]) : -1e9f;
        float zR = hasR ? decodeZKey(zRBuf[idx]) : -1e9f;

        float3 outCol;
        float outZ;
        if (hasL && !hasR) {
            outCol = colL; outZ = zL;
        } else if (!hasL && hasR) {
            outCol = colR; outZ = zR;
        } else if (zL - zR > u.tauZ) {
            outCol = colL; outZ = zL;
        } else if (zR - zL > u.tauZ) {
            outCol = colR; outZ = zR;
        } else {
            float wl = (1.0f - u.blendWeightR) * (float)wLu;
            float wr = u.blendWeightR * (float)wRu;
            float inv = 1.0f / max(1e-5f, wl + wr);
            outCol = (wl * colL + wr * colR) * inv;
            outZ = (wl * zL + wr * zR) * inv;
        }

        uchar3 rgb = uchar3(clamp(rint(outCol), 0.0f, 255.0f));
        fusedRGBA[idx] = uchar4(rgb, 255u);
        fusedZ[idx] = outZ;
    }

    kernel void rebaseline_inpaint(
        device const uchar4* fusedRGBA [[buffer(0)]],
        device const float* fusedZ [[buffer(1)]],
        device uchar* outRGB [[buffer(2)]],
        constant RebaselineUniforms& u [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = (int)gid.x;
        int y = (int)gid.y;
        if (x >= u.width || y >= u.height) return;
        int row = y * u.width;
        int idx = row + x;

        uchar4 cur = fusedRGBA[idx];
        if (cur.a > 0u) {
            writeRGB(outRGB, idx, cur.rgb);
            return;
        }

        int leftX = -1;
        int rightX = -1;
        for (int d = 1; d <= u.maxInpaintRadius; ++d) {
            if (leftX < 0 && x - d >= 0 && fusedRGBA[row + x - d].a > 0u) leftX = x - d;
            if (rightX < 0 && x + d < u.width && fusedRGBA[row + x + d].a > 0u) rightX = x + d;
            if (leftX >= 0 && rightX >= 0) break;
        }

        if (leftX >= 0 && rightX >= 0) {
            int li = row + leftX;
            int ri = row + rightX;
            float zl = fusedZ[li];
            float zr = fusedZ[ri];
            // 背景優先（Z が小さい方 = より遠景側を優先し前景の引き伸ばしを防止）
            if (zl + 1.5f < zr) {
                writeRGB(outRGB, idx, fusedRGBA[li].rgb);
            } else if (zr + 1.5f < zl) {
                writeRGB(outRGB, idx, fusedRGBA[ri].rgb);
            } else {
                float dl = (float)(x - leftX);
                float dr = (float)(rightX - x);
                float wl = dr / (dl + dr);
                float wr = dl / (dl + dr);
                float3 col = wl * float3(fusedRGBA[li].rgb) + wr * float3(fusedRGBA[ri].rgb);
                writeRGB(outRGB, idx, uchar3(clamp(rint(col), 0.0f, 255.0f)));
            }
            return;
        }
        if (leftX >= 0) {
            writeRGB(outRGB, idx, fusedRGBA[row + leftX].rgb);
            return;
        }
        if (rightX >= 0) {
            writeRGB(outRGB, idx, fusedRGBA[row + rightX].rgb);
            return;
        }

        // 上下安全フォールバック（端クランプで黒帯ゼロを保証）
        int maxV = min(32, u.height);
        for (int d = 1; d <= maxV; ++d) {
            if (y - d >= 0 && fusedRGBA[(y - d) * u.width + x].a > 0u) {
                writeRGB(outRGB, idx, fusedRGBA[(y - d) * u.width + x].rgb);
                return;
            }
            if (y + d < u.height && fusedRGBA[(y + d) * u.width + x].a > 0u) {
                writeRGB(outRGB, idx, fusedRGBA[(y + d) * u.width + x].rgb);
                return;
            }
        }
        writeRGB(outRGB, idx, uchar3(0, 0, 0));
    }
    """
}

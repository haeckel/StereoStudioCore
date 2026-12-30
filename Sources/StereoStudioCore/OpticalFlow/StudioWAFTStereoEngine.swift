import CoreML
import Foundation

// MARK: - WAFT-Stereo Types & Resampling Geometry

/// WAFT-Stereo コンピュートユニット選択ポリシー
public enum StudioWAFTStereoComputeMode: String, Sendable, Equatable, Codable {
    /// 既定：ANE プリウォーム済みキャッシュが現在の OS と一致すれば `.all`（~0.52s・GPU 非占有）、
    /// 未最適化時や OS 更新直後は 25 秒ブロックを避けて `.cpuAndGPU`（~2.9s）で即実行し裏で最適化。
    case autoHybrid = "auto_hybrid"
    /// 常に `.all`（ANE 優先）
    case preferANE = "prefer_ane"
    /// 常に `.cpuAndGPU`
    case cpuAndGPU = "cpu_and_gpu"
}

/// 固定 Core ML バケット `(bucketWidth × bucketHeight)` 上での
/// 「低解像度縦拡大防止（r_y <= 1.0）＋ゼロパディング無欠損水平シフト」幾何マッピング規約。
///
/// - 左画像: 左端に `shiftBucket` px、右端に `padRightExtra` px のゼロパディング（有効領域 `[shiftBucket ..< shiftBucket + validWidth)`）
/// - 右画像: 左端 `0`、右端に `shiftBucket + padRightExtra` px のゼロパディング（有効領域 `[0 ..< validWidth)`）
/// - 上下余白: `padTop`, `padBottom` にゼロパディング（`constant=0` は WAFT-Stereo 本来の Padder と同一規約）
/// - 視差関係: `d'_B = r_x * (x_L - x_R) + shiftBucket` → 復元時 `d_orig = (d'_B - shiftBucket) / r_x`
public struct StudioWAFTStereoResamplingGeometry: Sendable, Equatable {
    public static let defaultAspectStretchThreshold: Double = 1.6

    public let sourceWidth: Int
    public let sourceHeight: Int
    public let bucketWidth: Int
    public let bucketHeight: Int
    public let shiftBucket: Int
    public let validWidth: Int
    public let validHeight: Int
    public let padTop: Int
    public let padBottom: Int
    public let padRightExtra: Int
    public let usedZeroPadLetterbox: Bool

    /// 水平スケール比 `r_x = validWidth / sourceWidth`
    public var scaleX: Float { Float(validWidth) / Float(max(1, sourceWidth)) }
    /// 垂直スケール比 `r_y = validHeight / sourceHeight`（低解像度時は `<= 1.0` 保証）
    public var scaleY: Float { Float(validHeight) / Float(max(1, sourceHeight)) }
    /// 許容できる最大負視差（元画像 px 絶対値）
    public var maxNegativeDisparitySourcePx: Float { Float(shiftBucket) / max(1e-6, scaleX) }

    public init(
        sourceWidth: Int,
        sourceHeight: Int,
        bucketWidth: Int = 640,
        bucketHeight: Int = 640,
        shiftBucket: Int = 52,
        aspectStretchThreshold: Double = StudioWAFTStereoResamplingGeometry.defaultAspectStretchThreshold
    ) {
        self.sourceWidth = max(16, sourceWidth)
        self.sourceHeight = max(16, sourceHeight)
        self.bucketWidth = max(64, bucketWidth)
        self.bucketHeight = max(64, bucketHeight)

        let clampedShift = max(0, min(self.bucketWidth - 64, shiftBucket))
        self.shiftBucket = clampedShift
        let maxValidW = self.bucketWidth - clampedShift
        let maxValidH = self.bucketHeight

        let srcAspect = Double(self.sourceWidth) / Double(self.sourceHeight)
        let boxAspect = Double(maxValidW) / Double(maxValidH)
        let distortion = max(srcAspect / boxAspect, boxAspect / srcAspect)

        // 高解像度かつ通常比率（歪み <= 1.6）は有効領域全活用、
        // 低解像度（高さ < bucketHeight）または極端な非正方形は等方縮小上限 1.0 で |dy_bucket| 増幅を防止する。
        if self.sourceHeight >= maxValidH && self.sourceWidth >= maxValidW && distortion <= aspectStretchThreshold {
            self.validWidth = maxValidW
            self.validHeight = maxValidH
            self.padTop = 0
            self.padBottom = 0
            self.padRightExtra = 0
            self.usedZeroPadLetterbox = false
        } else {
            let fitScale = min(1.0, Double(maxValidW) / Double(self.sourceWidth), Double(maxValidH) / Double(self.sourceHeight))
            let vw = min(maxValidW, max(16, Int(floor(Double(self.sourceWidth) * fitScale))))
            let vh = min(maxValidH, max(16, Int(floor(Double(self.sourceHeight) * fitScale))))
            self.validWidth = vw
            self.validHeight = vh
            let remY = maxValidH - vh
            self.padTop = remY / 2
            self.padBottom = remY - self.padTop
            self.padRightExtra = maxValidW - vw
            self.usedZeroPadLetterbox = true
        }
    }

    /// RGB8 (`sourceWidth * sourceHeight * 3`) をバイリニアリサイズし、ゼロパディング無欠損シフト済みの
    /// NCHW Float32 (`3 * bucketHeight * bucketWidth`, 値域 `[0, 255]`) を生成する。
    public func makeZeroPaddedNCHW(rgb: [UInt8], isLeft: Bool) -> [Float] {
        let vw = validWidth
        let vh = validHeight
        let bw = bucketWidth
        let bh = bucketHeight
        let leftPad = isLeft ? shiftBucket : 0

        var resized = [Float](repeating: 0, count: vw * vh * 3)
        let sx = Double(sourceWidth) / Double(vw)
        let sy = Double(sourceHeight) / Double(vh)
        let maxX = Double(sourceWidth - 1)
        let maxY = Double(sourceHeight - 1)

        for y in 0..<vh {
            let fy = min(maxY, max(0.0, (Double(y) + 0.5) * sy - 0.5))
            let y0 = Int(floor(fy))
            let y1 = min(sourceHeight - 1, y0 + 1)
            let wy = Float(fy - Double(y0))
            let row0 = y0 * sourceWidth
            let row1 = y1 * sourceWidth
            let dstRow = y * vw
            for x in 0..<vw {
                let fx = min(maxX, max(0.0, (Double(x) + 0.5) * sx - 0.5))
                let x0 = Int(floor(fx))
                let x1 = min(sourceWidth - 1, x0 + 1)
                let wx = Float(fx - Double(x0))
                let w00 = (1 - wx) * (1 - wy)
                let w10 = wx * (1 - wy)
                let w01 = (1 - wx) * wy
                let w11 = wx * wy
                let i00 = (row0 + x0) * 3
                let i10 = (row0 + x1) * 3
                let i01 = (row1 + x0) * 3
                let i11 = (row1 + x1) * 3
                let d = (dstRow + x) * 3
                resized[d] = w00 * Float(rgb[i00]) + w10 * Float(rgb[i10]) + w01 * Float(rgb[i01]) + w11 * Float(rgb[i11])
                resized[d + 1] = w00 * Float(rgb[i00 + 1]) + w10 * Float(rgb[i10 + 1]) + w01 * Float(rgb[i01 + 1]) + w11 * Float(rgb[i11 + 1])
                resized[d + 2] = w00 * Float(rgb[i00 + 2]) + w10 * Float(rgb[i10 + 2]) + w01 * Float(rgb[i01 + 2]) + w11 * Float(rgb[i11 + 2])
            }
        }

        let plane = bh * bw
        var nchw = [Float](repeating: 0, count: 3 * plane)
        for y in 0..<vh {
            let srcRow = y * vw
            let dstRow = (y + padTop) * bw + leftPad
            for x in 0..<vw {
                let s = (srcRow + x) * 3
                let d = dstRow + x
                nchw[d] = resized[s]
                nchw[plane + d] = resized[s + 1]
                nchw[2 * plane + d] = resized[s + 2]
            }
        }
        return nchw
    }

    /// モデル出力 `disp` (`bucketH * bucketW`) および `delta_info` (`4 * bucketH * bucketW`) から
    /// 有効領域 `(validWidth × validHeight)` をクロップし、シフト減算・元画像スケール換算および
    /// MixLaplace スケール不確実性マップを算出する。
    public func extractValidOutputs(
        bucketDisp: [Float],
        bucketDeltaInfo: [Float]
    ) -> (
        shiftedBucketDisp: [Float],
        disparitySourcePx: [Float],
        uncertaintyBucketPx: [Float],
        uncertaintySourcePx: [Float]
    ) {
        let bw = bucketWidth
        let bh = bucketHeight
        let plane = bw * bh
        let vw = validWidth
        let vh = validHeight
        let count = vw * vh
        let invScaleX = 1.0 / max(1e-6, scaleX)
        let shiftF = Float(shiftBucket)

        var shifted = [Float](repeating: 0, count: count)
        var dispSrc = [Float](repeating: 0, count: count)
        var uncBucket = [Float](repeating: 1.0, count: count)
        var uncSrc = [Float](repeating: invScaleX, count: count)

        let hasInfo = bucketDeltaInfo.count >= 3 * plane

        for y in 0..<vh {
            let srcRow = (y + padTop) * bw + shiftBucket
            let dstRow = y * vw
            for x in 0..<vw {
                let sIdx = srcRow + x
                let dIdx = dstRow + x
                let rawD = sIdx < bucketDisp.count ? bucketDisp[sIdx] : Float.nan
                shifted[dIdx] = rawD
                dispSrc[dIdx] = (rawD - shiftF) * invScaleX

                if hasInfo {
                    let l0 = bucketDeltaInfo[sIdx]
                    let l1 = bucketDeltaInfo[plane + sIdx]
                    let logBRaw = bucketDeltaInfo[2 * plane + sIdx]
                    if l0.isFinite && l1.isFinite && logBRaw.isFinite {
                        let m = max(l0, l1)
                        let e0 = exp(l0 - m)
                        let e1 = exp(l1 - m)
                        let w0 = e0 / (e0 + e1)
                        let w1 = e1 / (e0 + e1)
                        let logB = min(10.0, max(0.0, logBRaw))
                        let scaleB = w0 * exp(logB) + w1
                        uncBucket[dIdx] = scaleB
                        uncSrc[dIdx] = scaleB * invScaleX
                    } else {
                        uncBucket[dIdx] = Float.nan
                        uncSrc[dIdx] = Float.nan
                    }
                }
            }
        }
        return (shifted, dispSrc, uncBucket, uncSrc)
    }
}

// MARK: - Options, Diagnostics, Result & Reliability Gate

public struct StudioWAFTStereoOptions: Sendable {
    /// 初回試行の水平シフト幅 [バケット px]（既定 52 px ≈ 最大負視差 -8.8%）
    public var initialShiftBucket: Int
    /// 境界飽和時のリトライ水平シフト幅 [バケット px]（既定 96 px ≈ 最大負視差 -17.6%）
    public var retryShiftBucket: Int
    /// コンピュートユニット運用モード（既定 `.autoHybrid`）
    public var computeMode: StudioWAFTStereoComputeMode
    /// `true` で推論直後にオンメモリ Core ML モデル参照を解放
    public var releaseAfterInference: Bool
    /// Gate 1 事前チェック用の既存 RAFT 双方向フロー（未計算時は `nil`）
    public var existingRAFTFlowForDYGuard: StudioRAFTFlowResult?
    /// 任意の実輪郭マスク（元画像または低解像度、`>= 128` が有効）
    public var cardMask: [UInt8]?
    public var cardMaskWidth: Int
    public var cardMaskHeight: Int

    // 3 段異常検知閾値
    public var maxPrecheckBucketDYP50: Double
    public var maxPrecheckBucketDYP90: Double
    public var maxZeroClippedRatio: Double
    public var maxNonFiniteRatio: Double
    public var maxMixLapMedianBucketPx: Double
    public var mixLapHighUncThresholdPx: Double
    public var maxMixLapHighUncRatio: Double
    public var minDisparitySpanPx: Double
    /// 1 回目シフトで `retryShiftBucket` へ昇格させる境界近傍バケット視差閾値 [バケット px]（既定 2.0 px）
    public var retryNearZeroThresholdPx: Float
    /// 1 回目シフトで `retryShiftBucket` へ昇格させる境界近傍画素率（有効マスク内母数、既定 2.5%）
    public var retryNearZeroRatio: Double
    /// Gate 3 統計から除外する暗部・無テクスチャ領域の輝度上限 `[0, 255]`（既定 80.0）
    public var gate3DarkTexturelessMaxLuma: Float
    /// Gate 3 統計から除外する暗部・無テクスチャ領域の 4 近傍勾配上限 `[0, 255]`（既定 4.0）
    public var gate3DarkTexturelessMaxGrad: Float

    public init(
        initialShiftBucket: Int = 52,
        retryShiftBucket: Int = 96,
        computeMode: StudioWAFTStereoComputeMode = .autoHybrid,
        releaseAfterInference: Bool = false,
        existingRAFTFlowForDYGuard: StudioRAFTFlowResult? = nil,
        cardMask: [UInt8]? = nil,
        cardMaskWidth: Int = 0,
        cardMaskHeight: Int = 0,
        maxPrecheckBucketDYP50: Double = 1.8,
        maxPrecheckBucketDYP90: Double = 2.4,
        maxZeroClippedRatio: Double = 0.10,
        maxNonFiniteRatio: Double = 0.01,
        maxMixLapMedianBucketPx: Double = 4.0,
        mixLapHighUncThresholdPx: Double = 6.0,
        maxMixLapHighUncRatio: Double = 0.40,
        minDisparitySpanPx: Double = 0.5,
        retryNearZeroThresholdPx: Float = 2.0,
        retryNearZeroRatio: Double = 0.025,
        gate3DarkTexturelessMaxLuma: Float = 80.0,
        gate3DarkTexturelessMaxGrad: Float = 4.0
    ) {
        self.initialShiftBucket = initialShiftBucket
        self.retryShiftBucket = retryShiftBucket
        self.computeMode = computeMode
        self.releaseAfterInference = releaseAfterInference
        self.existingRAFTFlowForDYGuard = existingRAFTFlowForDYGuard
        self.cardMask = cardMask
        self.cardMaskWidth = cardMaskWidth
        self.cardMaskHeight = cardMaskHeight
        self.maxPrecheckBucketDYP50 = maxPrecheckBucketDYP50
        self.maxPrecheckBucketDYP90 = maxPrecheckBucketDYP90
        self.maxZeroClippedRatio = maxZeroClippedRatio
        self.maxNonFiniteRatio = maxNonFiniteRatio
        self.maxMixLapMedianBucketPx = maxMixLapMedianBucketPx
        self.mixLapHighUncThresholdPx = mixLapHighUncThresholdPx
        self.maxMixLapHighUncRatio = maxMixLapHighUncRatio
        self.minDisparitySpanPx = minDisparitySpanPx
        self.retryNearZeroThresholdPx = retryNearZeroThresholdPx
        self.retryNearZeroRatio = retryNearZeroRatio
        self.gate3DarkTexturelessMaxLuma = gate3DarkTexturelessMaxLuma
        self.gate3DarkTexturelessMaxGrad = gate3DarkTexturelessMaxGrad
    }
}

public struct StudioWAFTStereoDiagnostics: Sendable, Equatable {
    public let usedComputeUnitsLabel: String
    public let usedRetryShift: Bool
    public let appliedShiftBucket: Int
    public let zeroClippedRatio: Double
    public let nonFiniteRatio: Double
    public let mixLapMedianBucketPx: Double
    public let mixLapHighUncRatio: Double
    public let disparitySpanSourcePx: Double
    public let precheckRAFTBucketDYP50: Double?
    public let precheckRAFTBucketDYP90: Double?
    public let unreliableReason: String?

    public init(
        usedComputeUnitsLabel: String,
        usedRetryShift: Bool,
        appliedShiftBucket: Int,
        zeroClippedRatio: Double,
        nonFiniteRatio: Double,
        mixLapMedianBucketPx: Double,
        mixLapHighUncRatio: Double,
        disparitySpanSourcePx: Double,
        precheckRAFTBucketDYP50: Double?,
        precheckRAFTBucketDYP90: Double?,
        unreliableReason: String?
    ) {
        self.usedComputeUnitsLabel = usedComputeUnitsLabel
        self.usedRetryShift = usedRetryShift
        self.appliedShiftBucket = appliedShiftBucket
        self.zeroClippedRatio = zeroClippedRatio
        self.nonFiniteRatio = nonFiniteRatio
        self.mixLapMedianBucketPx = mixLapMedianBucketPx
        self.mixLapHighUncRatio = mixLapHighUncRatio
        self.disparitySpanSourcePx = disparitySpanSourcePx
        self.precheckRAFTBucketDYP50 = precheckRAFTBucketDYP50
        self.precheckRAFTBucketDYP90 = precheckRAFTBucketDYP90
        self.unreliableReason = unreliableReason
    }
}

public struct StudioWAFTStereoResult: Sendable {
    public let width: Int
    public let height: Int
    public let sourceWidth: Int
    public let sourceHeight: Int
    public let geometry: StudioWAFTStereoResamplingGeometry
    /// 元画像ピクセル単位の視差マップ（`d = x_L - x_R`、大きいほど手前、`width * height`）
    public let disparitySourcePx: [Float]
    /// バケットピクセル単位の MixLaplace 不確実性スケール（`width * height`）
    public let uncertaintyBucketPx: [Float]
    /// 元画像ピクセル単位の MixLaplace 不確実性スケール（`width * height`）
    public let uncertaintySourcePx: [Float]
    public let isReliable: Bool
    public let diagnostics: StudioWAFTStereoDiagnostics
    public let elapsedMs: Double

    public init(
        width: Int,
        height: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        geometry: StudioWAFTStereoResamplingGeometry,
        disparitySourcePx: [Float],
        uncertaintyBucketPx: [Float],
        uncertaintySourcePx: [Float],
        isReliable: Bool,
        diagnostics: StudioWAFTStereoDiagnostics,
        elapsedMs: Double
    ) {
        self.width = width
        self.height = height
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.geometry = geometry
        self.disparitySourcePx = disparitySourcePx
        self.uncertaintyBucketPx = uncertaintyBucketPx
        self.uncertaintySourcePx = uncertaintySourcePx
        self.isReliable = isReliable
        self.diagnostics = diagnostics
        self.elapsedMs = elapsedMs
    }
}

/// WAFT-Stereo 左右反転 2 パス LRC 推定結果（Re-baselining / 多視点合成 / 密視差解析の共通基盤）
public struct StudioWAFTStereoBidirectionalResult: Sendable {
    public let width: Int
    public let height: Int
    public let sourceWidth: Int
    public let sourceHeight: Int
    /// Pass 1（左眼基準 `L→R`）の結果
    public let left: StudioWAFTStereoResult
    /// Pass 2（右眼基準 `R→L`、反転復元済み）の視差マップ（`d_RL(x_R, y) = x_L - x_R`、大きいほど手前）
    public let rightDisparitySourcePx: [Float]
    /// Pass 2（右眼基準、反転復元済み）の MixLaplace 不確実性（バケット px）
    public let rightUncertaintyBucketPx: [Float]
    /// Pass 2（右眼基準、反転復元済み）の MixLaplace 不確実性（元画像 px）
    public let rightUncertaintySourcePx: [Float]
    /// 左眼座標系の LRC 一貫性誤差（元画像 px、画面外は `1e4`）
    public let lrcErrorLeftSourcePx: [Float]
    /// 右眼座標系の LRC 一貫性誤差（元画像 px、画面外は `1e4`）
    public let lrcErrorRightSourcePx: [Float]
    /// 左眼・右眼ともに信頼性ゲートを通過したか
    public let isReliable: Bool
    /// LRC 誤差が許容範囲内の画素比率
    public let lrcInlierRatio: Double
    public let elapsedMs: Double

    public init(
        width: Int,
        height: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        left: StudioWAFTStereoResult,
        rightDisparitySourcePx: [Float],
        rightUncertaintyBucketPx: [Float],
        rightUncertaintySourcePx: [Float],
        lrcErrorLeftSourcePx: [Float],
        lrcErrorRightSourcePx: [Float],
        isReliable: Bool,
        lrcInlierRatio: Double,
        elapsedMs: Double
    ) {
        self.width = width
        self.height = height
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.left = left
        self.rightDisparitySourcePx = rightDisparitySourcePx
        self.rightUncertaintyBucketPx = rightUncertaintyBucketPx
        self.rightUncertaintySourcePx = rightUncertaintySourcePx
        self.lrcErrorLeftSourcePx = lrcErrorLeftSourcePx
        self.lrcErrorRightSourcePx = lrcErrorRightSourcePx
        self.isReliable = isReliable
        self.lrcInlierRatio = lrcInlierRatio
        self.elapsedMs = elapsedMs
    }
}

/// WAFT-Stereo 2 パス LRC 用の決定論的幾何ヘルパー
public enum StudioWAFTStereoLRC {
    /// RGB8 バッファ (`width * height * 3`) を水平反転する
    public static func flipHorizontalRGB(_ rgb: [UInt8], width: Int, height: Int) -> [UInt8] {
        guard width > 0, height > 0, rgb.count == width * height * 3 else { return rgb }
        var out = [UInt8](repeating: 0, count: rgb.count)
        for y in 0..<height {
            let rowOff = y * width * 3
            for x in 0..<width {
                let src = rowOff + (width - 1 - x) * 3
                let dst = rowOff + x * 3
                out[dst] = rgb[src]
                out[dst + 1] = rgb[src + 1]
                out[dst + 2] = rgb[src + 2]
            }
        }
        return out
    }

    /// 1 チャンネル Float バッファ (`width * height`) を水平反転する
    public static func flipHorizontalFloat(_ values: [Float], width: Int, height: Int) -> [Float] {
        guard width > 0, height > 0, values.count == width * height else { return values }
        var out = [Float](repeating: 0, count: values.count)
        for y in 0..<height {
            let rowOff = y * width
            for x in 0..<width {
                out[rowOff + x] = values[rowOff + (width - 1 - x)]
            }
        }
        return out
    }

    /// 1 チャンネル UInt8 マスク (`width * height`) を水平反転する
    public static func flipHorizontalMask(_ mask: [UInt8], width: Int, height: Int) -> [UInt8] {
        guard width > 0, height > 0, mask.count == width * height else { return mask }
        var out = [UInt8](repeating: 0, count: mask.count)
        for y in 0..<height {
            let rowOff = y * width
            for x in 0..<width {
                out[rowOff + x] = mask[rowOff + (width - 1 - x)]
            }
        }
        return out
    }

    /// 左眼視差 `d_LR = x_L - x_R` と右眼視差 `d_RL = x_L - x_R` から
    /// 双方向 LRC 一貫性誤差（元画像 px）とインライア率を算出する。
    public static func computeConsistencyErrors(
        dispL: [Float],
        dispR: [Float],
        width: Int,
        height: Int,
        sourceWidth: Int
    ) -> (errorL: [Float], errorR: [Float], inlierRatio: Double) {
        let n = width * height
        guard width >= 2, height >= 2, dispL.count == n, dispR.count == n else {
            return ([Float](repeating: 1e4, count: max(0, n)),
                    [Float](repeating: 1e4, count: max(0, n)),
                    0.0)
        }

        let scaleX = Float(width) / Float(max(1, sourceWidth))
        let maxX = Float(width - 1)
        let tauLRC = Float(max(2.0, 0.004 * Double(sourceWidth)))

        var errL = [Float](repeating: 1e4, count: n)
        var errR = [Float](repeating: 1e4, count: n)
        var inlierCount = 0

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x

                // Left -> Right: x_R = x_L - d_LR * scaleX
                let dL = dispL[idx]
                if dL.isFinite {
                    let xr = Float(x) - dL * scaleX
                    if xr >= 0 && xr <= maxX {
                        let x0 = Int(floor(xr))
                        let x1 = min(width - 1, x0 + 1)
                        let frac = xr - Float(x0)
                        let dr0 = dispR[row + x0]
                        let dr1 = dispR[row + x1]
                        if dr0.isFinite && dr1.isFinite {
                            let drSample = dr0 + (dr1 - dr0) * frac
                            let e = abs(dL - drSample)
                            errL[idx] = e
                            if e <= tauLRC {
                                inlierCount += 1
                            }
                        }
                    }
                }

                // Right -> Left: x_L = x_R + d_RL * scaleX
                let dR = dispR[idx]
                if dR.isFinite {
                    let xl = Float(x) + dR * scaleX
                    if xl >= 0 && xl <= maxX {
                        let x0 = Int(floor(xl))
                        let x1 = min(width - 1, x0 + 1)
                        let frac = xl - Float(x0)
                        let dl0 = dispL[row + x0]
                        let dl1 = dispL[row + x1]
                        if dl0.isFinite && dl1.isFinite {
                            let dlSample = dl0 + (dl1 - dl0) * frac
                            errR[idx] = abs(dR - dlSample)
                        }
                    }
                }
            }
        }

        let ratio = Double(inlierCount) / Double(max(1, n))
        return (errL, errR, ratio)
    }
}

public enum StudioWAFTStereoError: Error, LocalizedError, Equatable, Sendable {
    case invalidInputDimensions(width: Int, height: Int)
    case invalidRGBBufferSize(expected: Int, actual: Int)
    case modelNotInstalled(String)
    case modelCompilationFailed(String)
    case modelLoadFailed(String)
    case predictionFailed(String)
    case invalidOutputTensor(String)

    public var errorDescription: String? {
        switch self {
        case .invalidInputDimensions(let w, let h):
            return "Invalid WAFT-Stereo input dimensions: \(w)x\(h)"
        case .invalidRGBBufferSize(let expected, let actual):
            return "Invalid RGB buffer size: expected \(expected) bytes, got \(actual)"
        case .modelNotInstalled(let id):
            return "WAFT-Stereo model is not installed: \(id)"
        case .modelCompilationFailed(let detail):
            return "Failed to compile WAFT-Stereo Core ML package: \(detail)"
        case .modelLoadFailed(let detail):
            return "Failed to load WAFT-Stereo Core ML model: \(detail)"
        case .predictionFailed(let detail):
            return "WAFT-Stereo inference failed: \(detail)"
        case .invalidOutputTensor(let detail):
            return "Unexpected WAFT-Stereo output tensor: \(detail)"
        }
    }
}

// MARK: - Deterministic 3-Stage Reliability Gate

public enum StudioWAFTStereoReliabilityGate {

    public struct PrecheckDYResult: Equatable, Sendable {
        public let passed: Bool
        public let bucketDYP50: Double
        public let bucketDYP90: Double
        public let reason: String?
    }

    public struct OutputEvaluation: Equatable, Sendable {
        public let isReliable: Bool
        public let needsShiftRetry: Bool
        public let zeroClippedRatio: Double
        public let nonFiniteRatio: Double
        public let mixLapMedianBucketPx: Double
        public let mixLapHighUncRatio: Double
        public let disparitySpanSourcePx: Double
        public let unreliableReason: String?
    }

    /// Gate 1: 既存の RAFT 双方向フローがある場合、バケット換算 |dy| が崩壊崖（>=2.5px）に近いか事前検査する。
    public static func evaluatePrecheckRAFTDY(
        flow: StudioRAFTFlowResult,
        geometry: StudioWAFTStereoResamplingGeometry,
        options: StudioWAFTStereoOptions
    ) -> PrecheckDYResult {
        let fw = flow.flowWidth
        let fh = flow.flowHeight
        let count = fw * fh
        guard count > 0, flow.forwardY.count == count else {
            return PrecheckDYResult(passed: true, bucketDYP50: 0, bucketDYP90: 0, reason: nil)
        }

        let fb = flow.fbConsistencyError
        let scaleY = Double(geometry.scaleY)
        let hasMask = (options.cardMask?.count == options.cardMaskWidth * options.cardMaskHeight)
            && options.cardMaskWidth > 0 && options.cardMaskHeight > 0

        var samples: [Double] = []
        samples.reserveCapacity(count / 4)

        for y in stride(from: 0, to: fh, by: 2) {
            let my = hasMask ? min(options.cardMaskHeight - 1, (y * options.cardMaskHeight) / max(1, fh)) : 0
            let rowOff = y * fw
            for x in stride(from: 0, to: fw, by: 2) {
                let idx = rowOff + x
                if hasMask, let mask = options.cardMask {
                    let mx = min(options.cardMaskWidth - 1, (x * options.cardMaskWidth) / max(1, fw))
                    if mask[my * options.cardMaskWidth + mx] < 128 { continue }
                }
                // 無テクスチャ誤対応（FB 誤差大）を除外して純粋な幾何学的垂直ズレを測る
                if let fbArr = fb, idx < fbArr.count, (!fbArr[idx].isFinite || fbArr[idx] > 4.0) {
                    continue
                }
                let dySrc = abs(Double(flow.forwardY[idx]))
                if dySrc.isFinite {
                    samples.append(dySrc * scaleY)
                }
            }
        }

        guard samples.count >= 64 else {
            return PrecheckDYResult(passed: true, bucketDYP50: 0, bucketDYP90: 0, reason: nil)
        }
        samples.sort()
        let p50 = samples[Int(Double(samples.count - 1) * 0.50)]
        let p90 = samples[Int(Double(samples.count - 1) * 0.90)]

        if p50 > options.maxPrecheckBucketDYP50 || p90 > options.maxPrecheckBucketDYP90 {
            let reason = String(format: "High vertical residual |dy| (bucket p50=%.2fpx, p90=%.2fpx)", p50, p90)
            return PrecheckDYResult(passed: false, bucketDYP50: p50, bucketDYP90: p90, reason: reason)
        }
        return PrecheckDYResult(passed: true, bucketDYP50: p50, bucketDYP90: p90, reason: nil)
    }

    /// Gate 2 (境界飽和・大負視差リトライ) & Gate 3 (MixLaplace 異常高不確実性・スパン不足) を評価する。
    /// - Parameter validBucketLuma: 任意の有効バケット輝度配列（`width * height`, 値域 `[0, 255]`）。
    ///   指定時は暗部・無テクスチャ背景（漆黒宇宙等）を Gate 3 の母数から除外し誤フォールバックを防ぐ
    ///   （残存有テクスチャ画素が有効マスクの 10% 未満の場合は全画素評価へフォールバックして全黒異常を検知）。
    public static func evaluateOutputs(
        shiftedBucketDisp: [Float],
        disparitySourcePx: [Float],
        uncertaintyBucketPx: [Float],
        width: Int,
        height: Int,
        options: StudioWAFTStereoOptions,
        canRetryWithLargerShift: Bool,
        validBucketLuma: [Float]? = nil
    ) -> OutputEvaluation {
        let count = width * height
        guard count > 0,
              shiftedBucketDisp.count == count,
              disparitySourcePx.count == count,
              uncertaintyBucketPx.count == count else {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: 1.0,
                nonFiniteRatio: 1.0,
                mixLapMedianBucketPx: .infinity,
                mixLapHighUncRatio: 1.0,
                disparitySpanSourcePx: 0.0,
                unreliableReason: "Output buffer count mismatch"
            )
        }

        let hasMask = (options.cardMask?.count == options.cardMaskWidth * options.cardMaskHeight)
            && options.cardMaskWidth > 0 && options.cardMaskHeight > 0
        let hasLuma = (validBucketLuma?.count == count)
        let darkMaxLuma = options.gate3DarkTexturelessMaxLuma
        let darkMaxGrad = options.gate3DarkTexturelessMaxGrad
        let retryNearZeroThr = options.retryNearZeroThresholdPx

        var totalChecked = 0
        var zeroClipped = 0
        var nearZeroCount = 0
        var nonFinite = 0
        var allHighUnc = 0
        var gate3Checked = 0
        var gate3HighUnc = 0
        var finiteDispSrc: [Float] = []
        var allUncB: [Float] = []
        var gate3UncB: [Float] = []
        finiteDispSrc.reserveCapacity(count / 4)
        allUncB.reserveCapacity(count / 4)
        gate3UncB.reserveCapacity(count / 4)

        for y in 0..<height {
            let my = hasMask ? min(options.cardMaskHeight - 1, (y * options.cardMaskHeight) / max(1, height)) : 0
            let row = y * width
            let rowUp = max(0, y - 1) * width
            let rowDn = min(height - 1, y + 1) * width
            for x in 0..<width {
                if hasMask, let mask = options.cardMask {
                    let mx = min(options.cardMaskWidth - 1, (x * options.cardMaskWidth) / max(1, width))
                    if mask[my * options.cardMaskWidth + mx] < 128 { continue }
                }
                let idx = row + x
                totalChecked += 1
                let dB = shiftedBucketDisp[idx]
                let dS = disparitySourcePx[idx]
                let uB = uncertaintyBucketPx[idx]

                if !dB.isFinite || !dS.isFinite || !uB.isFinite {
                    nonFinite += 1
                    continue
                }
                if dB <= 0.5 || dB >= 750.0 {
                    zeroClipped += 1
                }
                if dB <= retryNearZeroThr || dB >= 750.0 {
                    nearZeroCount += 1
                }

                let isHighUnc = Double(uB) > options.mixLapHighUncThresholdPx
                if isHighUnc {
                    allHighUnc += 1
                }

                var includeInGate3 = true
                if hasLuma, let lumaArr = validBucketLuma {
                    let cL = lumaArr[idx]
                    if cL < darkMaxLuma {
                        let xm1 = max(0, x - 1)
                        let xp1 = min(width - 1, x + 1)
                        let gMax = max(
                            max(abs(cL - lumaArr[row + xm1]), abs(cL - lumaArr[row + xp1])),
                            max(abs(cL - lumaArr[rowUp + x]), abs(cL - lumaArr[rowDn + x]))
                        )
                        if gMax < darkMaxGrad {
                            includeInGate3 = false
                        }
                    }
                }
                if includeInGate3 {
                    gate3Checked += 1
                    if isHighUnc {
                        gate3HighUnc += 1
                    }
                }

                // 2x2 疎サンプリングでパーセンタイル計算を高速化
                if (x & 1) == 0 && (y & 1) == 0 {
                    finiteDispSrc.append(dS)
                    allUncB.append(uB)
                    if includeInGate3 {
                        gate3UncB.append(uB)
                    }
                }
            }
        }

        guard totalChecked >= 64, finiteDispSrc.count >= 16, allUncB.count >= 16 else {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: 1.0,
                nonFiniteRatio: 1.0,
                mixLapMedianBucketPx: .infinity,
                mixLapHighUncRatio: 1.0,
                disparitySpanSourcePx: 0.0,
                unreliableReason: "Insufficient valid pixels inside mask"
            )
        }

        let denom = Double(totalChecked)
        let nfRatio = Double(nonFinite) / denom
        let zcRatio = Double(zeroClipped) / denom
        let nearZeroRatio = Double(nearZeroCount) / denom

        // 有テクスチャ・非暗部領域が有効画素の 10% 以上（かつ 64px 以上）残る場合のみ Gate 3 をその母数で評価（全黒異常は素通りさせない）
        let useFilteredGate3 = hasLuma && gate3Checked >= max(64, totalChecked / 10) && gate3UncB.count >= 16
        let huRatio: Double
        var uncSamplesForMedian: [Float]
        if useFilteredGate3 {
            huRatio = Double(gate3HighUnc) / Double(gate3Checked)
            uncSamplesForMedian = gate3UncB
        } else {
            huRatio = Double(allHighUnc) / denom
            uncSamplesForMedian = allUncB
        }

        finiteDispSrc.sort()
        uncSamplesForMedian.sort()
        let p2 = Double(finiteDispSrc[Int(Double(finiteDispSrc.count - 1) * 0.02)])
        let p98 = Double(finiteDispSrc[Int(Double(finiteDispSrc.count - 1) * 0.98)])
        let span = max(0.0, p98 - p2)
        let uncMed = Double(uncSamplesForMedian[uncSamplesForMedian.count / 2])

        if nfRatio >= options.maxNonFiniteRatio {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: zcRatio,
                nonFiniteRatio: nfRatio,
                mixLapMedianBucketPx: uncMed,
                mixLapHighUncRatio: huRatio,
                disparitySpanSourcePx: span,
                unreliableReason: String(format: "Non-finite output ratio %.2f%%", nfRatio * 100.0)
            )
        }

        // Gate 2:
        // - 1 回目（canRetry == true）は境界近傍 (<= 2.0px) が 2.5% 以上で敏感に retryShiftBucket へ昇格
        // - 最終回（canRetry == false）は重度クリップ (<= 0.5px) が maxZeroClippedRatio (10%) 以上で安全フォールバック
        if canRetryWithLargerShift && (nearZeroRatio >= options.retryNearZeroRatio || zcRatio >= options.maxZeroClippedRatio) {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: true,
                zeroClippedRatio: max(zcRatio, nearZeroRatio),
                nonFiniteRatio: nfRatio,
                mixLapMedianBucketPx: uncMed,
                mixLapHighUncRatio: huRatio,
                disparitySpanSourcePx: span,
                unreliableReason: String(
                    format: "Negative-disparity boundary saturation (<=%.1fpx: %.1f%%, <=0.5px: %.1f%%)",
                    retryNearZeroThr, nearZeroRatio * 100.0, zcRatio * 100.0
                )
            )
        }

        if zcRatio >= options.maxZeroClippedRatio {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: zcRatio,
                nonFiniteRatio: nfRatio,
                mixLapMedianBucketPx: uncMed,
                mixLapHighUncRatio: huRatio,
                disparitySpanSourcePx: span,
                unreliableReason: String(format: "Negative-disparity shift saturation %.1f%%", zcRatio * 100.0)
            )
        }

        if uncMed > options.maxMixLapMedianBucketPx && huRatio >= options.maxMixLapHighUncRatio {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: zcRatio,
                nonFiniteRatio: nfRatio,
                mixLapMedianBucketPx: uncMed,
                mixLapHighUncRatio: huRatio,
                disparitySpanSourcePx: span,
                unreliableReason: String(format: "MixLaplace collapse detected (median=%.2fpx, highUnc=%.1f%%)", uncMed, huRatio * 100.0)
            )
        }

        if span < options.minDisparitySpanPx {
            return OutputEvaluation(
                isReliable: false,
                needsShiftRetry: false,
                zeroClippedRatio: zcRatio,
                nonFiniteRatio: nfRatio,
                mixLapMedianBucketPx: uncMed,
                mixLapHighUncRatio: huRatio,
                disparitySpanSourcePx: span,
                unreliableReason: String(format: "Degenerate disparity span %.3fpx", span)
            )
        }

        return OutputEvaluation(
            isReliable: true,
            needsShiftRetry: false,
            zeroClippedRatio: zcRatio,
            nonFiniteRatio: nfRatio,
            mixLapMedianBucketPx: uncMed,
            mixLapHighUncRatio: huRatio,
            disparitySpanSourcePx: span,
            unreliableReason: nil
        )
    }
}

// MARK: - StudioWAFTStereoEngine

/// Apple Silicon 向け WAFT-Stereo (`DAv2S-4 640×640 FP16`) オンデマンド実写ステレオ深度推定エンジン。
public final class StudioWAFTStereoEngine: @unchecked Sendable {
    public static let shared = StudioWAFTStereoEngine()

    private struct LoadedModel {
        let modelId: String
        let compiledURL: URL
        let computeUnits: MLComputeUnits
        let mlModel: MLModel
    }

    private let inferenceLock = NSLock()
    private var cached: LoadedModel? = nil
    private var activeBackgroundPrewarmModelIDs: Set<String> = []

    private init() {}

    public var hasCachedModels: Bool {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        return cached != nil
    }

    /// キャッシュ中の Core ML モデル参照を同期解放する（常駐メモリ 0 MB へリセット）
    public func releaseCachedModels() {
        inferenceLock.lock()
        cached = nil
        inferenceLock.unlock()
    }

    /// `.mlpackage` から `Cache/CoreML/<name>.mlmodelc` へのコンパイル済みキャッシュを保証する
    public func ensureCompiledModelURL(
        model: StudioStereoDepthModel = .waftStereoDAv2S640FP16,
        packageURL: URL,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> URL {
        // 既に `.mlmodelc` が直接配置されている場合はそのまま返す
        if packageURL.pathExtension.lowercased() == "mlmodelc" {
            return packageURL
        }
        let cachedURL = model.compiledModelCacheURL(
            createParentIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if fileManager.fileExists(atPath: cachedURL.path) {
            return cachedURL
        }
        do {
            let compiledTemp = try MLModel.compileModel(at: packageURL)
            let parent = cachedURL.deletingLastPathComponent()
            let staging = parent.appendingPathComponent(".\(model.compiledCacheName).staging_\(UUID().uuidString)", isDirectory: true)
            if fileManager.fileExists(atPath: staging.path) {
                try? fileManager.removeItem(at: staging)
            }
            try fileManager.moveItem(at: compiledTemp, to: staging)
            if fileManager.fileExists(atPath: cachedURL.path) {
                try? fileManager.removeItem(at: cachedURL)
            }
            try fileManager.moveItem(at: staging, to: cachedURL)
            return cachedURL
        } catch {
            throw StudioWAFTStereoError.modelCompilationFailed(error.localizedDescription)
        }
    }

    /// バックグラウンドで `.all` (ANE) ロードを 1 回完了させ、OS E5RT キャッシュを有効化してマーカーを書き込む
    public func prewarmANECache(
        model: StudioStereoDepthModel = .waftStereoDAv2S640FP16,
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil
    ) async throws {
        guard let located = model.locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        ) else {
            throw StudioWAFTStereoError.modelNotInstalled(model.id)
        }
        let compiledURL = try ensureCompiledModelURL(
            model: model,
            packageURL: located.url,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )
        try Task.checkCancellation()

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        // プリウォームは推論ロック外で実行して UI や GPU 書き出しをブロックしない
        _ = try MLModel(contentsOf: compiledURL, configuration: cfg)

        try Task.checkCancellation()
        let marker = StudioStereoDepthModel.CacheMarker(
            modelId: model.id,
            modelSHA256: model.expectedSHA256,
            osVersionString: StudioStereoDepthModel.currentOSBuildIdentifier(),
            anePrewarmed: true
        )
        try model.writeCacheMarker(marker, overrideAppSupportBaseURL: overrideAppSupportBaseURL)
    }

    /// 整準済み左右 RGB8 ペアから密視差マップと 1 パス MixLaplace 不確実性マップを推定する。
    /// - Note: `isSwapped == true`（擬立体スワップ済み）の場合は、呼び出し側で表示左眼＝`leftRGB`・表示右眼＝`rightRGB` として渡すこと。
    public func estimateDisparity(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        width: Int,
        height: Int,
        model: StudioStereoDepthModel = .waftStereoDAv2S640FP16,
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        overrideModelBundleURL: URL? = nil,
        options: StudioWAFTStereoOptions = .init()
    ) throws -> StudioWAFTStereoResult {
        guard width >= 16, height >= 16 else {
            throw StudioWAFTStereoError.invalidInputDimensions(width: width, height: height)
        }
        let expectedBytes = width * height * 3
        guard leftRGB.count == expectedBytes else {
            throw StudioWAFTStereoError.invalidRGBBufferSize(expected: expectedBytes, actual: leftRGB.count)
        }
        guard rightRGB.count == expectedBytes else {
            throw StudioWAFTStereoError.invalidRGBBufferSize(expected: expectedBytes, actual: rightRGB.count)
        }

        let tStart = CFAbsoluteTimeGetCurrent()
        let initialGeom = StudioWAFTStereoResamplingGeometry(
            sourceWidth: width,
            sourceHeight: height,
            bucketWidth: model.bucketWidth,
            bucketHeight: model.bucketHeight,
            shiftBucket: options.initialShiftBucket
        )

        // Gate 1: 既存の RAFT フローがある場合は事前 |dy| 検査
        var preP50: Double? = nil
        var preP90: Double? = nil
        if let raftFlow = options.existingRAFTFlowForDYGuard {
            let pre = StudioWAFTStereoReliabilityGate.evaluatePrecheckRAFTDY(
                flow: raftFlow,
                geometry: initialGeom,
                options: options
            )
            preP50 = pre.bucketDYP50
            preP90 = pre.bucketDYP90
            if !pre.passed {
                let diag = StudioWAFTStereoDiagnostics(
                    usedComputeUnitsLabel: "bypassed_precheck",
                    usedRetryShift: false,
                    appliedShiftBucket: initialGeom.shiftBucket,
                    zeroClippedRatio: 0,
                    nonFiniteRatio: 0,
                    mixLapMedianBucketPx: 0,
                    mixLapHighUncRatio: 0,
                    disparitySpanSourcePx: 0,
                    precheckRAFTBucketDYP50: preP50,
                    precheckRAFTBucketDYP90: preP90,
                    unreliableReason: pre.reason
                )
                return StudioWAFTStereoResult(
                    width: initialGeom.validWidth,
                    height: initialGeom.validHeight,
                    sourceWidth: width,
                    sourceHeight: height,
                    geometry: initialGeom,
                    disparitySourcePx: [],
                    uncertaintyBucketPx: [],
                    uncertaintySourcePx: [],
                    isReliable: false,
                    diagnostics: diag,
                    elapsedMs: (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
                )
            }
        }

        // モデル場所解決
        let packageURL: URL
        if let explicit = overrideModelBundleURL {
            packageURL = explicit
        } else if let located = model.locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        ) {
            packageURL = located.url
        } else {
            throw StudioWAFTStereoError.modelNotInstalled(model.id)
        }

        let compiledURL = try ensureCompiledModelURL(
            model: model,
            packageURL: packageURL,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )

        // ハイブリッドコンピュートユニット決定
        let (computeUnits, unitsLabel, triggerAsyncPrewarm) = resolveComputeUnits(
            mode: options.computeMode,
            model: model,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )

        if triggerAsyncPrewarm && overrideModelBundleURL == nil {
            scheduleBackgroundPrewarmIfNeeded(
                model: model,
                preferredAppFolder: preferredAppFolder,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )
        }

        inferenceLock.lock()
        defer {
            if options.releaseAfterInference {
                cached = nil
            }
            inferenceLock.unlock()
        }

        let mlModel = try loadModelLocked(modelId: model.id, compiledURL: compiledURL, computeUnits: computeUnits)

        // 1 回目推論
        var currentGeom = initialGeom
        var usedRetry = false
        var outputs = try runOnce(mlModel: mlModel, leftRGB: leftRGB, rightRGB: rightRGB, geometry: currentGeom)
        var eval = StudioWAFTStereoReliabilityGate.evaluateOutputs(
            shiftedBucketDisp: outputs.shiftedBucketDisp,
            disparitySourcePx: outputs.disparitySourcePx,
            uncertaintyBucketPx: outputs.uncertaintyBucketPx,
            width: currentGeom.validWidth,
            height: currentGeom.validHeight,
            options: options,
            canRetryWithLargerShift: options.retryShiftBucket > options.initialShiftBucket,
            validBucketLuma: outputs.validLeftLuma
        )

        // Gate 2: 境界飽和時はより広いシフト幅 S_B で 1 回のみ自動リトライ
        if eval.needsShiftRetry {
            usedRetry = true
            currentGeom = StudioWAFTStereoResamplingGeometry(
                sourceWidth: width,
                sourceHeight: height,
                bucketWidth: model.bucketWidth,
                bucketHeight: model.bucketHeight,
                shiftBucket: options.retryShiftBucket
            )
            outputs = try runOnce(mlModel: mlModel, leftRGB: leftRGB, rightRGB: rightRGB, geometry: currentGeom)
            eval = StudioWAFTStereoReliabilityGate.evaluateOutputs(
                shiftedBucketDisp: outputs.shiftedBucketDisp,
                disparitySourcePx: outputs.disparitySourcePx,
                uncertaintyBucketPx: outputs.uncertaintyBucketPx,
                width: currentGeom.validWidth,
                height: currentGeom.validHeight,
                options: options,
                canRetryWithLargerShift: false,
                validBucketLuma: outputs.validLeftLuma
            )
        }

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
        let diag = StudioWAFTStereoDiagnostics(
            usedComputeUnitsLabel: unitsLabel,
            usedRetryShift: usedRetry,
            appliedShiftBucket: currentGeom.shiftBucket,
            zeroClippedRatio: eval.zeroClippedRatio,
            nonFiniteRatio: eval.nonFiniteRatio,
            mixLapMedianBucketPx: eval.mixLapMedianBucketPx,
            mixLapHighUncRatio: eval.mixLapHighUncRatio,
            disparitySpanSourcePx: eval.disparitySpanSourcePx,
            precheckRAFTBucketDYP50: preP50,
            precheckRAFTBucketDYP90: preP90,
            unreliableReason: eval.unreliableReason
        )

        return StudioWAFTStereoResult(
            width: currentGeom.validWidth,
            height: currentGeom.validHeight,
            sourceWidth: width,
            sourceHeight: height,
            geometry: currentGeom,
            disparitySourcePx: outputs.disparitySourcePx,
            uncertaintyBucketPx: outputs.uncertaintyBucketPx,
            uncertaintySourcePx: outputs.uncertaintySourcePx,
            isReliable: eval.isReliable,
            diagnostics: diag,
            elapsedMs: elapsedMs
        )
    }

    /// 整準済み左右 RGB8 ペアから左右反転 2 パス LRC 視差マップと不確実性マップを推定する。
    /// - Note: `isSwapped == true`（擬立体スワップ済み）の場合は、呼び出し側で表示左眼＝`leftRGB`・表示右眼＝`rightRGB` として渡すこと。
    public func estimateBidirectionalDisparity(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        width: Int,
        height: Int,
        model: StudioStereoDepthModel = .waftStereoDAv2S640FP16,
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        overrideModelBundleURL: URL? = nil,
        options: StudioWAFTStereoOptions = .init()
    ) throws -> StudioWAFTStereoBidirectionalResult {
        let tStart = CFAbsoluteTimeGetCurrent()

        // Pass 1 (L -> R): Pass 2 でモデルを再利用するため一旦解放を遅延
        var pass1Options = options
        pass1Options.releaseAfterInference = false
        let leftRes = try estimateDisparity(
            leftRGB: leftRGB,
            rightRGB: rightRGB,
            width: width,
            height: height,
            model: model,
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            overrideModelBundleURL: overrideModelBundleURL,
            options: pass1Options
        )

        defer {
            if options.releaseAfterInference {
                releaseCachedModels()
            }
        }

        guard leftRes.isReliable, !leftRes.disparitySourcePx.isEmpty else {
            let n = leftRes.width * leftRes.height
            return StudioWAFTStereoBidirectionalResult(
                width: leftRes.width,
                height: leftRes.height,
                sourceWidth: width,
                sourceHeight: height,
                left: leftRes,
                rightDisparitySourcePx: [Float](repeating: 0, count: n),
                rightUncertaintyBucketPx: [Float](repeating: 100, count: n),
                rightUncertaintySourcePx: [Float](repeating: 100, count: n),
                lrcErrorLeftSourcePx: [Float](repeating: 1e4, count: n),
                lrcErrorRightSourcePx: [Float](repeating: 1e4, count: n),
                isReliable: false,
                lrcInlierRatio: 0.0,
                elapsedMs: (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
            )
        }

        // Pass 2 (R -> L via horizontal flip + swap): Pass 1 と同一シフト幅で解像度を厳密一致させる
        let flippedR = StudioWAFTStereoLRC.flipHorizontalRGB(rightRGB, width: width, height: height)
        let flippedL = StudioWAFTStereoLRC.flipHorizontalRGB(leftRGB, width: width, height: height)
        var pass2Options = options
        pass2Options.releaseAfterInference = false
        pass2Options.initialShiftBucket = leftRes.geometry.shiftBucket
        pass2Options.retryShiftBucket = leftRes.geometry.shiftBucket
        pass2Options.existingRAFTFlowForDYGuard = nil
        if let mask = options.cardMask, options.cardMaskWidth > 0, options.cardMaskHeight > 0 {
            pass2Options.cardMask = StudioWAFTStereoLRC.flipHorizontalMask(
                mask,
                width: options.cardMaskWidth,
                height: options.cardMaskHeight
            )
        }

        let rightFlippedRes = try estimateDisparity(
            leftRGB: flippedR,
            rightRGB: flippedL,
            width: width,
            height: height,
            model: model,
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            overrideModelBundleURL: overrideModelBundleURL,
            options: pass2Options
        )

        let w = leftRes.width
        let h = leftRes.height
        guard rightFlippedRes.width == w,
              rightFlippedRes.height == h,
              rightFlippedRes.disparitySourcePx.count == w * h else {
            let n = w * h
            return StudioWAFTStereoBidirectionalResult(
                width: w,
                height: h,
                sourceWidth: width,
                sourceHeight: height,
                left: leftRes,
                rightDisparitySourcePx: [Float](repeating: 0, count: n),
                rightUncertaintyBucketPx: [Float](repeating: 100, count: n),
                rightUncertaintySourcePx: [Float](repeating: 100, count: n),
                lrcErrorLeftSourcePx: [Float](repeating: 1e4, count: n),
                lrcErrorRightSourcePx: [Float](repeating: 1e4, count: n),
                isReliable: false,
                lrcInlierRatio: 0.0,
                elapsedMs: (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
            )
        }

        let rightDisp = StudioWAFTStereoLRC.flipHorizontalFloat(rightFlippedRes.disparitySourcePx, width: w, height: h)
        let rightUncBucket = StudioWAFTStereoLRC.flipHorizontalFloat(rightFlippedRes.uncertaintyBucketPx, width: w, height: h)
        let rightUncSource = StudioWAFTStereoLRC.flipHorizontalFloat(rightFlippedRes.uncertaintySourcePx, width: w, height: h)

        let lrc = StudioWAFTStereoLRC.computeConsistencyErrors(
            dispL: leftRes.disparitySourcePx,
            dispR: rightDisp,
            width: w,
            height: h,
            sourceWidth: width
        )

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
        let bothReliable = leftRes.isReliable && rightFlippedRes.isReliable && lrc.inlierRatio >= 0.10

        return StudioWAFTStereoBidirectionalResult(
            width: w,
            height: h,
            sourceWidth: width,
            sourceHeight: height,
            left: leftRes,
            rightDisparitySourcePx: rightDisp,
            rightUncertaintyBucketPx: rightUncBucket,
            rightUncertaintySourcePx: rightUncSource,
            lrcErrorLeftSourcePx: lrc.errorL,
            lrcErrorRightSourcePx: lrc.errorR,
            isReliable: bothReliable,
            lrcInlierRatio: lrc.inlierRatio,
            elapsedMs: elapsedMs
        )
    }

    // MARK: - Private Core ML Helpers

    private func resolveComputeUnits(
        mode: StudioWAFTStereoComputeMode,
        model: StudioStereoDepthModel,
        overrideAppSupportBaseURL: URL?
    ) -> (MLComputeUnits, String, Bool) {
        switch mode {
        case .preferANE:
            return (.all, "all", false)
        case .cpuAndGPU:
            return (.cpuAndGPU, "cpuAndGPU", false)
        case .autoHybrid:
            if model.isANEPrewarmCacheValid(overrideAppSupportBaseURL: overrideAppSupportBaseURL) {
                return (.all, "all(cached_ane)", false)
            } else {
                return (.cpuAndGPU, "cpuAndGPU(prewarm_bypass)", true)
            }
        }
    }

    private func clearBackgroundPrewarmID(_ modelId: String) {
        inferenceLock.lock()
        activeBackgroundPrewarmModelIDs.remove(modelId)
        inferenceLock.unlock()
    }

    private func scheduleBackgroundPrewarmIfNeeded(
        model: StudioStereoDepthModel,
        preferredAppFolder: String,
        overrideAppSupportBaseURL: URL?
    ) {
        inferenceLock.lock()
        let alreadyRunning = activeBackgroundPrewarmModelIDs.contains(model.id)
        if !alreadyRunning {
            activeBackgroundPrewarmModelIDs.insert(model.id)
        }
        inferenceLock.unlock()
        guard !alreadyRunning else { return }

        Task.detached(priority: .utility) { [weak self] in
            defer {
                self?.clearBackgroundPrewarmID(model.id)
            }
            try? await self?.prewarmANECache(
                model: model,
                preferredAppFolder: preferredAppFolder,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )
        }
    }

    private func loadModelLocked(
        modelId: String,
        compiledURL: URL,
        computeUnits: MLComputeUnits
    ) throws -> MLModel {
        if let c = cached,
           c.modelId == modelId,
           c.compiledURL == compiledURL,
           c.computeUnits == computeUnits {
            return c.mlModel
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        do {
            let loaded = try MLModel(contentsOf: compiledURL, configuration: cfg)
            cached = LoadedModel(modelId: modelId, compiledURL: compiledURL, computeUnits: computeUnits, mlModel: loaded)
            return loaded
        } catch {
            throw StudioWAFTStereoError.modelLoadFailed(error.localizedDescription)
        }
    }

    private func runOnce(
        mlModel: MLModel,
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        geometry: StudioWAFTStereoResamplingGeometry
    ) throws -> (
        shiftedBucketDisp: [Float],
        disparitySourcePx: [Float],
        uncertaintyBucketPx: [Float],
        uncertaintySourcePx: [Float],
        validLeftLuma: [Float]
    ) {
        let lNCHW = geometry.makeZeroPaddedNCHW(rgb: leftRGB, isLeft: true)
        let rNCHW = geometry.makeZeroPaddedNCHW(rgb: rightRGB, isLeft: false)
        let shape: [NSNumber] = [1, 3, NSNumber(value: geometry.bucketHeight), NSNumber(value: geometry.bucketWidth)]
        let ml1 = try makeMultiArray(from: lNCHW, shape: shape)
        let ml2 = try makeMultiArray(from: rNCHW, shape: shape)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "img1": MLFeatureValue(multiArray: ml1),
            "img2": MLFeatureValue(multiArray: ml2)
        ])

        let out: MLFeatureProvider
        do {
            out = try mlModel.prediction(from: provider)
        } catch {
            throw StudioWAFTStereoError.predictionFailed(error.localizedDescription)
        }

        guard let dispArr = out.featureValue(for: "disp")?.multiArrayValue else {
            throw StudioWAFTStereoError.invalidOutputTensor("Missing 'disp' output tensor")
        }
        guard let infoArr = out.featureValue(for: "delta_info")?.multiArrayValue else {
            throw StudioWAFTStereoError.invalidOutputTensor("Missing 'delta_info' output tensor")
        }

        let bucketDisp = extractFloats(from: dispArr)
        let bucketInfo = extractFloats(from: infoArr)
        let extracted = geometry.extractValidOutputs(bucketDisp: bucketDisp, bucketDeltaInfo: bucketInfo)

        // 有効領域 (validWidth × validHeight) の輝度 (0...255) を抽出し Gate 3 暗部無テクスチャ除外に利用
        let bw = geometry.bucketWidth
        let plane = bw * geometry.bucketHeight
        let vw = geometry.validWidth
        let vh = geometry.validHeight
        var validLuma = [Float](repeating: 0, count: vw * vh)
        for y in 0..<vh {
            let srcRow = (y + geometry.padTop) * bw + geometry.shiftBucket
            let dstRow = y * vw
            for x in 0..<vw {
                let s = srcRow + x
                validLuma[dstRow + x] = 0.299 * lNCHW[s] + 0.587 * lNCHW[plane + s] + 0.114 * lNCHW[2 * plane + s]
            }
        }

        return (
            extracted.shiftedBucketDisp,
            extracted.disparitySourcePx,
            extracted.uncertaintyBucketPx,
            extracted.uncertaintySourcePx,
            validLuma
        )
    }

    private func makeMultiArray(from values: [Float], shape: [NSNumber]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape, dataType: .float32)
        let dst = arr.dataPointer.assumingMemoryBound(to: Float.self)
        values.withUnsafeBufferPointer { buf in
            if let base = buf.baseAddress {
                dst.update(from: base, count: values.count)
            }
        }
        return arr
    }

    private func extractFloats(from arr: MLMultiArray) -> [Float] {
        let n = arr.count
        var out = [Float](repeating: 0, count: n)
        if arr.dataType == .float32 {
            let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
            out.withUnsafeMutableBufferPointer { dst in
                if let base = dst.baseAddress {
                    base.update(from: src, count: n)
                }
            }
        } else if arr.dataType == .float16 {
            let src = arr.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<n {
                out[i] = Float(src[i])
            }
        } else {
            for i in 0..<n {
                out[i] = arr[i].floatValue
            }
        }
        return out
    }
}

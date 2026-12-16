import CoreGraphics
import CoreML
import Foundation

/// 動画専用 Stateful 深度推論セッション（Stereo Studio シリーズ共通）
/// - Apple Depth Pro 2 の `MLState` をクリップ内で継続し、時間的フリッカーを抑制
/// - シーンカット（輝度 MAD / ヒストグラム急変）検出時に `MLState` と EMA 統計を即時リセット
/// - EMA（指数移動平均）による `(pLow, pHigh)` および `focusRatio` 平滑化で Depth Pumping を防止
public final class StudioVideoDepthSession: @unchecked Sendable {
    private let synth = StudioVideoDepthSynthesizer.shared
    private let preferredAppFolder: String

    private var prepared: (model: MLModel, engine: StudioDepthEngine, isFallback: Bool)?
    private var mlState: AnyObject?

    private var prevLuma64x36: [UInt8]?
    private var prevHist16: [Float]?
    private var framesSinceLastCut: Int = 100
    private let minCutCooldownFrames: Int = 10
    private var wasInBlackout: Bool = false

    private var emaPLow: Float?
    private var emaPHigh: Float?
    private var lockedRange: (pLow: Float, pHigh: Float)?
    private var emaFocusRatio: Double?

    public private(set) var activeEngineName: String = StudioVideoDepthSynthesizer.DepthEngineType.visionNative.rawValue

    public init(preferredAppFolder: String = "ViewStereo") {
        self.preferredAppFolder = preferredAppFolder
    }

    /// 動画セッションを開始し、優先モデルをロード・初期 `MLState` を構築する
    public func startSession(preferredEngine: StudioDepthEngine) {
        endSession(releaseModel: false)
        prepared = synth.prepareVideoEngine(preferredEngine: preferredEngine, preferredAppFolder: preferredAppFolder)
        if let prep = prepared {
            mlState = synth.makeVideoInferenceState(for: prep.model, engine: prep.engine)
            activeEngineName = prep.isFallback ? "\(prep.engine.shortLabel) [Fallback]" : prep.engine.shortLabel
        } else {
            mlState = nil
            activeEngineName = StudioVideoDepthSynthesizer.DepthEngineType.visionNative.rawValue
        }
    }

    /// シーク時やシーンカット検出時に時間的状態（MLState・EMA・カット比較バッファ）をリセットする
    public func resetTemporalState() {
        if let prep = prepared {
            mlState = synth.makeVideoInferenceState(for: prep.model, engine: prep.engine)
        } else {
            mlState = nil
        }
        prevLuma64x36 = nil
        prevHist16 = nil
        framesSinceLastCut = 0
        wasInBlackout = false
        emaPLow = nil
        emaPHigh = nil
        emaFocusRatio = nil
    }

    /// 固定レンジキャッシュをクリアする
    public func clearLockedRange() {
        lockedRange = nil
    }

    /// 書き出し開始時に先頭フレームで MLState の過渡状態を解消する（EMA 統計は汚染せず、本番フレーム0で定常値から初期化させる）
    public func warmupMLState(cgImage: CGImage, iterations: Int = 3) {
        guard let prep = prepared, prep.engine.isDepthPro2Engine else { return }
        let count = max(1, iterations)
        for _ in 0..<count {
            _ = synth.estimateRawVideoDepth(
                cgImage: cgImage,
                prepared: prep,
                externalState: mlState
            )
        }
    }

    /// 1 フレーム分の深度推論・カット検出・時間的正規化・ウィンドウダンピングを実行する
    public func processFrame(
        cgImage: CGImage,
        rgb24: [UInt8],
        width: Int,
        height: Int,
        targetDisparityPercent: Double,
        depthGamma: Double,
        temporalSmoothing: Double,
        lockDepthRange: Bool,
        autoCutDetection: Bool,
        resetMLStateOnFastMotion: Bool = false,
        fixedFocusRatio: Double? = nil
    ) -> (disparityMap: [Float], depthW: Int, depthH: Int, focusRatio: Double, cutDetected: Bool, engineName: String) {
        let (currLuma, currHist, meanLuma) = Self.extractTinyLumaAndHist(rgb24: rgb24, width: width, height: height)
        var cutDetected = false
        let isBlackoutNow = meanLuma < 0.04
        if autoCutDetection {
            if isBlackoutNow {
                wasInBlackout = true
            } else if wasInBlackout {
                cutDetected = true
                resetTemporalState()
            } else if framesSinceLastCut >= minCutCooldownFrames,
                      let pLuma = prevLuma64x36,
                      let pHist = prevHist16 {
                let mad = Self.meanAbsoluteLumaDiff(pLuma, currLuma)
                let histL1 = Self.l1HistDistance(pHist, currHist)
                if mad > 0.28 || histL1 > 0.45 {
                    cutDetected = true
                    resetTemporalState()
                }
            }
        } else if resetMLStateOnFastMotion,
                  let pLuma = prevLuma64x36 {
            // パノラマの高速回転・ズーム時は MLState の残像による深度破綻を防ぐため MLState のみリセットし、EMA 統計は維持する
            let mad = Self.meanAbsoluteLumaDiff(pLuma, currLuma)
            if mad > 0.12, let prep = prepared {
                mlState = synth.makeVideoInferenceState(for: prep.model, engine: prep.engine)
            }
        }
        framesSinceLastCut = cutDetected ? 0 : (framesSinceLastCut + 1)
        prevLuma64x36 = currLuma
        prevHist16 = currHist

        let roi = Self.detectActiveROI(rgb24: rgb24, width: width, height: height)

        let raw = synth.estimateRawVideoDepth(
            cgImage: cgImage,
            prepared: prepared,
            externalState: mlState
        )
        activeEngineName = raw.engineName

        let (frameLow, frameHigh) = Self.computeROIPercentiles(
            raw: raw.rawDisparity,
            width: raw.width,
            height: raw.height,
            roi: roi,
            validMask: raw.validMask,
            rgb24: rgb24,
            rgbW: width,
            rgbH: height,
            fallbackLow: raw.pLow,
            fallbackHigh: raw.pHigh
        )

        let effLow: Float
        let effHigh: Float
        if lockDepthRange {
            if let locked = lockedRange {
                effLow = locked.pLow
                effHigh = locked.pHigh
            } else {
                lockedRange = (frameLow, frameHigh)
                effLow = frameLow
                effHigh = frameHigh
            }
        } else {
            lockedRange = nil
            let smoothClamped = max(0.0, min(1.0, temporalSmoothing))
            let alpha: Float = (emaPLow == nil || cutDetected) ? 1.0 : Float(max(0.02, 1.0 - smoothClamped * 0.94))
            let nextLow = (emaPLow == nil) ? frameLow : (alpha * frameLow + (1.0 - alpha) * emaPLow!)
            let nextHigh = (emaPHigh == nil) ? frameHigh : (alpha * frameHigh + (1.0 - alpha) * emaPHigh!)
            emaPLow = nextLow
            emaPHigh = max(nextLow + 1e-6, nextHigh)
            effLow = emaPLow!
            effHigh = emaPHigh!
        }

        let span = max(1e-6, effHigh - effLow)
        var normalized = [Float](repeating: 0.0, count: raw.rawDisparity.count)
        if let mask = raw.validMask, mask.count == raw.rawDisparity.count {
            for i in 0..<raw.rawDisparity.count {
                if mask[i] {
                    let c = min(max(raw.rawDisparity[i], effLow), effHigh)
                    normalized[i] = min(1.0, max(0.0, (c - effLow) / span))
                } else {
                    normalized[i] = 0.0
                }
            }
        } else {
            for i in 0..<raw.rawDisparity.count {
                let v = raw.rawDisparity[i]
                let c = min(max(v.isFinite ? v : effLow, effLow), effHigh)
                normalized[i] = min(1.0, max(0.0, (c - effLow) / span))
            }
        }

        let smoothedFocus: Double
        if let fixed = fixedFocusRatio {
            smoothedFocus = max(0.0, min(1.0, fixed))
            emaFocusRatio = smoothedFocus
        } else {
            let rawFocus = Self.estimateSafeEdgeFocusRatio(
                disparityMap: normalized,
                depthW: raw.width,
                depthH: raw.height,
                depthGamma: depthGamma,
                roi: roi,
                rgb24: rgb24,
                rgbW: width,
                rgbH: height
            )
            let alphaW: Double = (emaFocusRatio == nil || cutDetected) ? 1.0 : max(0.02, 1.0 - max(0.0, min(1.0, temporalSmoothing)) * 0.95)
            if let prevFocus = emaFocusRatio, !cutDetected {
                let candidate = alphaW * rawFocus + (1.0 - alphaW) * prevFocus
                // 1フレームあたりのステレオウィンドウ急変を抑制（最大 ±0.008 / フレーム）
                let maxStep = max(0.004, 0.02 * (1.0 - max(0.0, min(1.0, temporalSmoothing)) * 0.7))
                let delta = max(-maxStep, min(maxStep, candidate - prevFocus))
                smoothedFocus = prevFocus + delta
            } else {
                smoothedFocus = rawFocus
            }
            emaFocusRatio = smoothedFocus
        }

        return (normalized, raw.width, raw.height, smoothedFocus, cutDetected, raw.engineName)
    }

    /// セッション終了。必要に応じてモデルキャッシュを解放する
    public func endSession(releaseModel: Bool) {
        mlState = nil
        prepared = nil
        prevLuma64x36 = nil
        prevHist16 = nil
        emaPLow = nil
        emaPHigh = nil
        lockedRange = nil
        emaFocusRatio = nil
        if releaseModel {
            synth.releaseCachedModels()
        }
    }

    // MARK: - Scene Cut, ROI & Focus Helpers

    private struct ActiveROI {
        let uMin: Float
        let uMax: Float
        let vMin: Float
        let vMax: Float
    }

    private static func detectActiveROI(rgb24: [UInt8], width: Int, height: Int) -> ActiveROI {
        let full = ActiveROI(uMin: 0, uMax: 1, vMin: 0, vMax: 1)
        guard width >= 32, height >= 32, rgb24.count >= width * height * 3 else { return full }
        let threshold: Int = 10
        let sampleCols = 32
        let sampleRows = 24

        func rowIsBlack(_ y: Int) -> Bool {
            var sum = 0
            for i in 0..<sampleCols {
                let x = (i * (width - 1)) / max(1, sampleCols - 1)
                let idx = (y * width + x) * 3
                sum += (77 * Int(rgb24[idx]) + 150 * Int(rgb24[idx + 1]) + 29 * Int(rgb24[idx + 2])) >> 8
            }
            return (sum / sampleCols) < threshold
        }

        func colIsBlack(_ x: Int) -> Bool {
            var sum = 0
            for i in 0..<sampleRows {
                let y = (i * (height - 1)) / max(1, sampleRows - 1)
                let idx = (y * width + x) * 3
                sum += (77 * Int(rgb24[idx]) + 150 * Int(rgb24[idx + 1]) + 29 * Int(rgb24[idx + 2])) >> 8
            }
            return (sum / sampleRows) < threshold
        }

        let maxCropY = height / 4
        let maxCropX = width / 4
        var top = 0
        while top < maxCropY && rowIsBlack(top) { top += 2 }
        var bot = height - 1
        while bot > height - 1 - maxCropY && rowIsBlack(bot) { bot -= 2 }
        var left = 0
        while left < maxCropX && colIsBlack(left) { left += 2 }
        var right = width - 1
        while right > width - 1 - maxCropX && colIsBlack(right) { right -= 2 }

        guard right - left >= width / 2, bot - top >= height / 2 else { return full }
        return ActiveROI(
            uMin: Float(left) / Float(width),
            uMax: Float(right + 1) / Float(width),
            vMin: Float(top) / Float(height),
            vMax: Float(bot + 1) / Float(height)
        )
    }

    private static func isNonBlackPixel(rgb24: [UInt8], width: Int, height: Int, u: Float, v: Float) -> Bool {
        guard width > 0, height > 0, rgb24.count >= width * height * 3 else { return true }
        let x = max(0, min(width - 1, Int(u * Float(width - 1))))
        let y = max(0, min(height - 1, Int(v * Float(height - 1))))
        let idx = (y * width + x) * 3
        let luma = (77 * Int(rgb24[idx]) + 150 * Int(rgb24[idx + 1]) + 29 * Int(rgb24[idx + 2])) >> 8
        return luma >= 10
    }

    private static func computeROIPercentiles(
        raw: [Float],
        width: Int,
        height: Int,
        roi: ActiveROI,
        validMask: [Bool]?,
        rgb24: [UInt8],
        rgbW: Int,
        rgbH: Int,
        fallbackLow: Float,
        fallbackHigh: Float
    ) -> (Float, Float) {
        guard width > 0, height > 0, raw.count >= width * height else { return (fallbackLow, fallbackHigh) }
        let x0 = max(0, Int(roi.uMin * Float(width)))
        let x1 = min(width, Int(roi.uMax * Float(width)))
        let y0 = max(0, Int(roi.vMin * Float(height)))
        let y1 = min(height, Int(roi.vMax * Float(height)))
        let stepX = max(1, (x1 - x0) / 128)
        let stepY = max(1, (y1 - y0) / 128)

        var samples = [Float]()
        samples.reserveCapacity(16384)
        for y in stride(from: y0, to: y1, by: stepY) {
            let row = y * width
            let vCoord = Float(y) / Float(max(1, height - 1))
            for x in stride(from: x0, to: x1, by: stepX) {
                let uCoord = Float(x) / Float(max(1, width - 1))
                if !isNonBlackPixel(rgb24: rgb24, width: rgbW, height: rgbH, u: uCoord, v: vCoord) { continue }
                let idx = row + x
                if let mask = validMask, !mask[idx] { continue }
                let v = raw[idx]
                if v.isFinite { samples.append(v) }
            }
        }
        guard samples.count >= 64 else { return (fallbackLow, fallbackHigh) }
        samples.sort()
        let pLow = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.02)))]
        let pHigh = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.98)))]
        return (pLow, max(pLow + 1e-6, pHigh))
    }

    private static func estimateSafeEdgeFocusRatio(
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        depthGamma: Double,
        roi: ActiveROI,
        rgb24: [UInt8],
        rgbW: Int,
        rgbH: Int
    ) -> Double {
        guard depthW > 0, depthH > 0, disparityMap.count >= depthW * depthH else { return 0.72 }
        var edgeMax: Float = 0.0
        var centerWeightedSum: Double = 0.0
        var weightSum: Double = 0.0

        let uSpan = max(0.1, roi.uMax - roi.uMin)
        let vSpan = max(0.1, roi.vMax - roi.vMin)

        for gy in 0..<12 {
            let lv = 0.02 + 0.96 * Float(gy) / 11.0
            let v = roi.vMin + lv * vSpan
            for gx in 0..<16 {
                let lu = 0.02 + 0.96 * Float(gx) / 15.0
                let u = roi.uMin + lu * uSpan
                if !isNonBlackPixel(rgb24: rgb24, width: rgbW, height: rgbH, u: u, v: v) { continue }
                let d = StudioVideoDepthSynthesizer.sampleNormalizedDisparity(
                    disparityMap: disparityMap,
                    depthW: depthW,
                    depthH: depthH,
                    u: u,
                    v: v,
                    depthGamma: depthGamma
                )
                let isEdge = (lu <= 0.08 || lu >= 0.92 || lv <= 0.08 || lv >= 0.92)
                if isEdge {
                    if d > edgeMax { edgeMax = d }
                } else {
                    let dx = Double(lu - 0.5)
                    let dy = Double(lv - 0.5)
                    let w = max(0.1, 1.0 - (dx * dx + dy * dy) * 2.0)
                    centerWeightedSum += Double(d) * w
                    weightSum += w
                }
            }
        }
        let centerAvg = weightSum > 0 ? (centerWeightedSum / weightSum) : 0.55
        return min(0.95, max(0.35, max(Double(edgeMax) * 0.96, centerAvg * 1.15)))
    }

    private static func extractTinyLumaAndHist(rgb24: [UInt8], width: Int, height: Int) -> ([UInt8], [Float], Float) {
        let tw = 64
        let th = 36
        var luma = [UInt8](repeating: 0, count: tw * th)
        var hist = [Float](repeating: 0, count: 16)
        guard width > 0, height > 0, rgb24.count >= width * height * 3 else {
            return (luma, hist, 0.5)
        }
        let invTotal = 1.0 / Float(tw * th)
        var lumaSum: Int = 0
        for ty in 0..<th {
            let sy = min(height - 1, (ty * height) / th)
            for tx in 0..<tw {
                let sx = min(width - 1, (tx * width) / tw)
                let idx = (sy * width + sx) * 3
                let yVal = (77 * Int(rgb24[idx]) + 150 * Int(rgb24[idx + 1]) + 29 * Int(rgb24[idx + 2])) >> 8
                let u8 = UInt8(clamping: yVal)
                luma[ty * tw + tx] = u8
                lumaSum += Int(u8)
                let bin = min(15, Int(u8) >> 4)
                hist[bin] += invTotal
            }
        }
        let meanLuma = Float(lumaSum) / (Float(tw * th) * 255.0)
        return (luma, hist, meanLuma)
    }

    private static func meanAbsoluteLumaDiff(_ a: [UInt8], _ b: [UInt8]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var sum: Int = 0
        for i in 0..<a.count {
            sum += abs(Int(a[i]) - Int(b[i]))
        }
        return Float(sum) / (Float(a.count) * 255.0)
    }

    private static func l1HistDistance(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return 0 }
        var sum: Float = 0
        for i in 0..<a.count {
            sum += abs(a[i] - b[i])
        }
        return sum * 0.5
    }
}

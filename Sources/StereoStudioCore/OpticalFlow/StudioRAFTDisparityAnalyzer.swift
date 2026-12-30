import Foundation
import simd

// MARK: - RAFT Dense Disparity Range Analysis Types

/// RAFT 密視差レンジ解析のオプション
public struct StudioRAFTDisparityOptions: Sendable, Equatable {
    /// 外周除外マージン比率（既定 2%）
    public var marginRatio: Double
    /// ウィンドウバイオレーション評価用の外縁帯域比率（既定 8%、StereoCore と統一）
    public var edgeBandRatio: Double
    /// 解析を有効とみなす最小インライア率（既定 10%）
    public var minInlierRatio: Double
    /// 微小孤立島を除去する連結成分面積比の下限（有効画素総数に対する比率、既定 0.15%）
    public var minComponentAreaRatio: Double
    /// 微小孤立島を除去する連結成分の最小画素数（既定 24 px）
    public var minComponentPixels: Int
    /// 連結成分の隣接視差ジャンプ閾値比率（画像幅に対する比率、既定 0.4%、下限 2.0 px）
    public var jumpStepWidthRatio: Double
    /// 中央値からの物理妥当レンジ上限比率（画像幅に対する比率、既定 20%）
    public var maxDeviationFromMedianRatio: Double
    /// 7-DoF 整準済み前提のエピポーラ垂直制約を厳格適用するか
    public var isRectified: Bool
    /// `DisparitySample` 連携用の空間均等サンプリング列数・行数
    public var gridSampleCols: Int
    public var gridSampleRows: Int

    public init(
        marginRatio: Double = 0.02,
        edgeBandRatio: Double = 0.08,
        minInlierRatio: Double = 0.10,
        minComponentAreaRatio: Double = 0.0015,
        minComponentPixels: Int = 24,
        jumpStepWidthRatio: Double = 0.004,
        maxDeviationFromMedianRatio: Double = 0.20,
        isRectified: Bool = true,
        gridSampleCols: Int = 32,
        gridSampleRows: Int = 32
    ) {
        self.marginRatio = marginRatio
        self.edgeBandRatio = edgeBandRatio
        self.minInlierRatio = minInlierRatio
        self.minComponentAreaRatio = minComponentAreaRatio
        self.minComponentPixels = minComponentPixels
        self.jumpStepWidthRatio = jumpStepWidthRatio
        self.maxDeviationFromMedianRatio = maxDeviationFromMedianRatio
        self.isRectified = isRectified
        self.gridSampleCols = gridSampleCols
        self.gridSampleRows = gridSampleRows
    }
}

/// 密視差マップから抽出された代表サンプル点（既存 `StereoWindowOptimizer` 連携用）
public struct StudioRAFTDisparitySamplePoint: Sendable, Equatable {
    public let x: Double
    public let y: Double
    /// 実効水平パララックス（ViewStereo 規約：近景 < 0、遠景 > 0、ウィンドウ面 = 0）
    public let parallax: Double
    public let isEdge: Bool

    public init(x: Double, y: Double, parallax: Double, isEdge: Bool) {
        self.x = x
        self.y = y
        self.parallax = parallax
        self.isEdge = isEdge
    }
}

/// RAFT 双方向フローに対する密視差レンジ解析結果
public struct StudioRAFTDisparityAnalysis: Sendable, Equatable {
    public let flowWidth: Int
    public let flowHeight: Int
    public let sourceWidth: Int
    public let sourceHeight: Int
    public let isSwapped: Bool
    /// 基準フロー推定時の `windowShiftX` からの水平シフト差分 `Δtx`
    public let shiftDeltaX: Double

    public let inlierCount: Int
    public let inlierRatio: Double
    public let isReliable: Bool
    public let removedIslandPixelCount: Int

    /// ロバスト最前面パララックス（P0.5、通常負値または 0 付近）
    public let nearParallaxPx: Double
    /// ロバスト最背景パララックス（P99.5、通常正値）
    public let farParallaxPx: Double
    public let medianParallaxPx: Double

    public let nearPercent: Double
    public let farPercent: Double
    public let totalRangePercent: Double

    /// 最前面・最背景の代表座標（元画像ピクセル座標系）
    public let nearPoint: SIMD2<Double>
    public let farPoint: SIMD2<Double>

    /// 外縁 8% 帯域のウィンドウバイオレーション検出結果
    public let hasWindowViolationRisk: Bool
    public let worstEdgeParallaxPx: Double

    /// 孤立島除去後の実効パララックスマップ（`flowWidth × flowHeight`、無効画素は `Float.nan`、近景 < 0 / 遠景 > 0）
    public let effectiveParallaxMap: [Float]
    /// 孤立島除去後の有効マスク（`flowWidth × flowHeight`、有効 = 255 / 無効 = 0）
    public let validMask: [UInt8]
    /// 空間均等サンプル点群（`StereoWindowOptimizer` 連携用）
    public let sampledPoints: [StudioRAFTDisparitySamplePoint]
}

// MARK: - Clean-Room RAFT Dense Disparity Range Analyzer

/// 整準済み双方向 RAFT フローからクリーンな密視差マップと頑健な視差レンジを算出するクリーンルーム解析器。
///
/// 符号規約（`StereoCore.DisparitySample` / `StereoDepthBudgetMeterView` と完全統一）：
/// - 未スワップ時（主視点＝物理左眼）：`p_eff(x_L, y_L) = +u_LR(x_L, y_L) + Δtx`（近景 < 0、遠景 > 0）
/// - スワップ時（主視点＝物理右眼）：`p_eff(x_R, y_R) = +u_RL(x_R, y_R) - Δtx`（近景 < 0、遠景 > 0）
///   ※スワップ時に物理右眼起点の逆フロー `R→L` を用いることで、主視点 RGB（物理右眼）との 1px 座標一致と符号反転を同時に保証。
public enum StudioRAFTDisparityAnalyzer {

    /// WAFT-Stereo 1 パス推定結果＋MixLaplace 不確実性マスクから密視差レンジ解析を実行する。
    /// - Note: WAFT 規約 `d_LR = x_L - x_R` を `u_LR = -d_LR` へ変換し、MixLaplace 不確実性スケールが
    ///   大きい無テクスチャ領域（空等）を信頼度マスクで自動除外する。
    public static func analyze(
        waft: StudioWAFTStereoResult,
        cardMask: [UInt8]? = nil,
        cardMaskWidth: Int? = nil,
        cardMaskHeight: Int? = nil,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        maxUncertaintyBucketPx: Float = 4.0,
        options: StudioRAFTDisparityOptions = .init()
    ) -> StudioRAFTDisparityAnalysis {
        let fw = waft.width
        let fh = waft.height
        let srcW = max(1, waft.sourceWidth)
        let srcH = max(1, waft.sourceHeight)
        let n = fw * fh
        guard waft.isReliable, fw >= 8, fh >= 8,
              waft.disparitySourcePx.count == n,
              waft.uncertaintyBucketPx.count == n else {
            return makeEmpty(fw: fw, fh: fh, srcW: srcW, srcH: srcH, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX)
        }

        let tauFB = Float(max(1.5, 0.002 * Double(srcW)))
        var forwardX = [Float](repeating: .nan, count: n)
        let forwardY = [Float](repeating: 0, count: n)
        var fbErr = [Float](repeating: 1e4, count: n)

        for i in 0..<n {
            let d = waft.disparitySourcePx[i]
            let uB = waft.uncertaintyBucketPx[i]
            if d.isFinite && uB.isFinite {
                forwardX[i] = -d
                // バケット不確実性が maxUncertaintyBucketPx を超える画素は tauFB 超の誤差を付与して除外
                fbErr[i] = (uB <= maxUncertaintyBucketPx) ? (uB / max(1e-3, maxUncertaintyBucketPx)) * tauFB * 0.9 : (tauFB * 4.0 + uB)
            }
        }

        let syntheticFlow = StudioRAFTFlowResult(
            flowWidth: fw,
            flowHeight: fh,
            sourceWidth: srcW,
            sourceHeight: srcH,
            geometry: StudioRAFTResamplingGeometry(sourceWidth: srcW, sourceHeight: srcH, bucketWidth: fw, bucketHeight: fh),
            forwardX: forwardX,
            forwardY: forwardY,
            backwardX: nil,
            backwardY: nil,
            fbConsistencyError: fbErr,
            usedMetalCorrelation: false,
            elapsedMs: waft.elapsedMs
        )

        return analyze(
            flow: syntheticFlow,
            cardMask: cardMask,
            cardMaskWidth: cardMaskWidth,
            cardMaskHeight: cardMaskHeight,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX,
            options: options
        )
    }

    /// WAFT-Stereo 2 パス LRC 推定結果＋MixLaplace 不確実性マスクから密視差レンジ解析を実行する。
    /// - Note: スワップ時も物理右眼起点 `d_RL` を主フローとして厳密に評価できる。
    public static func analyze(
        waftBidirectional waft: StudioWAFTStereoBidirectionalResult,
        cardMask: [UInt8]? = nil,
        cardMaskWidth: Int? = nil,
        cardMaskHeight: Int? = nil,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        maxUncertaintyBucketPx: Float = 4.0,
        options: StudioRAFTDisparityOptions = .init()
    ) -> StudioRAFTDisparityAnalysis {
        let fw = waft.width
        let fh = waft.height
        let srcW = max(1, waft.sourceWidth)
        let srcH = max(1, waft.sourceHeight)
        let n = fw * fh
        guard waft.isReliable, fw >= 8, fh >= 8,
              waft.left.disparitySourcePx.count == n,
              waft.rightDisparitySourcePx.count == n,
              waft.left.uncertaintyBucketPx.count == n,
              waft.lrcErrorLeftSourcePx.count == n else {
            return makeEmpty(fw: fw, fh: fh, srcW: srcW, srcH: srcH, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX)
        }

        let tauFB = Float(max(1.5, 0.002 * Double(srcW)))
        var forwardX = [Float](repeating: .nan, count: n)
        let forwardY = [Float](repeating: 0, count: n)
        var backwardX = [Float](repeating: .nan, count: n)
        let backwardY = [Float](repeating: 0, count: n)
        var fbErr = [Float](repeating: 1e4, count: n)

        for i in 0..<n {
            let dL = waft.left.disparitySourcePx[i]
            let dR = waft.rightDisparitySourcePx[i]
            let uB = waft.left.uncertaintyBucketPx[i]
            let lrc = waft.lrcErrorLeftSourcePx[i]
            if dL.isFinite { forwardX[i] = -dL }
            if dR.isFinite { backwardX[i] = dR }
            if dL.isFinite && uB.isFinite && lrc.isFinite {
                let uncPenalty = (uB <= maxUncertaintyBucketPx) ? 0.0 : (tauFB * 4.0 + uB)
                fbErr[i] = max(lrc, uncPenalty)
            }
        }

        let syntheticFlow = StudioRAFTFlowResult(
            flowWidth: fw,
            flowHeight: fh,
            sourceWidth: srcW,
            sourceHeight: srcH,
            geometry: StudioRAFTResamplingGeometry(sourceWidth: srcW, sourceHeight: srcH, bucketWidth: fw, bucketHeight: fh),
            forwardX: forwardX,
            forwardY: forwardY,
            backwardX: backwardX,
            backwardY: backwardY,
            fbConsistencyError: fbErr,
            usedMetalCorrelation: false,
            elapsedMs: waft.elapsedMs
        )

        return analyze(
            flow: syntheticFlow,
            cardMask: cardMask,
            cardMaskWidth: cardMaskWidth,
            cardMaskHeight: cardMaskHeight,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX,
            options: options
        )
    }

    public static func analyze(
        flow: StudioRAFTFlowResult,
        cardMask: [UInt8]? = nil,
        cardMaskWidth: Int? = nil,
        cardMaskHeight: Int? = nil,
        isSwapped: Bool = false,
        shiftDeltaX: Double = 0.0,
        options: StudioRAFTDisparityOptions = .init()
    ) -> StudioRAFTDisparityAnalysis {
        let fw = flow.flowWidth
        let fh = flow.flowHeight
        let srcW = max(1, flow.sourceWidth)
        let srcH = max(1, flow.sourceHeight)
        let n = fw * fh

        guard fw >= 8, fh >= 8,
              flow.forwardX.count == n,
              flow.forwardY.count == n else {
            return makeEmpty(fw: fw, fh: fh, srcW: srcW, srcH: srcH, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX)
        }

        let maskW = cardMaskWidth ?? srcW
        let maskH = cardMaskHeight ?? srcH
        let hasMask = (cardMask?.count == maskW * maskH && maskW > 0 && maskH > 0)

        let useBackwardPrimary = isSwapped && flow.backwardX != nil && flow.backwardY != nil
        let primaryU: [Float]
        let primaryV: [Float]
        let signMultiplier: Float
        let shiftSigned: Float

        if useBackwardPrimary, let bX = flow.backwardX, let bY = flow.backwardY {
            // スワップ時: 表示左眼 = 物理 R、表示右眼 = 物理 L。
            // 物理 R 上の点から物理 L への変位 u_RL がそのまま表示パララックス (x_dispR - x_dispL) となる。
            // 物理 windowShiftX が +Δtx 動くと、p_phys = x_R - x_L が +Δtx 増えるため p_view = -p_phys は -Δtx 変化する。
            primaryU = bX
            primaryV = bY
            signMultiplier = 1.0
            shiftSigned = Float(-shiftDeltaX)
        } else if isSwapped {
            // 片方向フローフォールバック時（backward 無し）
            primaryU = flow.forwardX
            primaryV = flow.forwardY
            signMultiplier = -1.0
            shiftSigned = Float(-shiftDeltaX)
        } else {
            primaryU = flow.forwardX
            primaryV = flow.forwardY
            signMultiplier = 1.0
            shiftSigned = Float(shiftDeltaX)
        }

        // 1. 5 重有効マスク生成
        let tauFB = Float(max(1.5, 0.002 * Double(srcW)))
        let tauEpi = Float(options.isRectified ? max(2.0, 0.003 * Double(srcH)) : max(12.0, 0.02 * Double(srcH)))
        let marginX = max(1, Int((Double(fw) * options.marginRatio).rounded()))
        let marginY = max(1, Int((Double(fh) * options.marginRatio).rounded()))
        let scaleX = Double(srcW) / Double(fw)
        let scaleY = Double(srcH) / Double(fh)
        let maskScaleX = Double(maskW) / Double(srcW)
        let maskScaleY = Double(maskH) / Double(srcH)
        let srcMarginX = max(1.0, Double(srcW) * 0.01)
        let srcMarginY = max(1.0, Double(srcH) * 0.01)

        // スワップ時に backward を主フローとした場合、物理 R 座標系で厳密な FB 一貫性誤差を評価する
        let fbErrMap: [Float]?
        if useBackwardPrimary, let bX = flow.backwardX, let bY = flow.backwardY {
            fbErrMap = computeBackwardFBConsistencyError(
                bX: bX, bY: bY,
                fX: flow.forwardX, fY: flow.forwardY,
                fw: fw, fh: fh,
                srcW: srcW, srcH: srcH
            )
        } else {
            fbErrMap = flow.fbConsistencyError
        }

        var parallaxMap = [Float](repeating: .nan, count: n)
        var validMask = [UInt8](repeating: 0, count: n)
        var initialValues: [Float] = []
        initialValues.reserveCapacity(n / 2)
        var domainPixelCount = 0

        let xShiftOffsetPx = isSwapped ? (0.5 * shiftDeltaX) : (-0.5 * shiftDeltaX)

        for fy in marginY..<(fh - marginY) {
            let ySrc = (Double(fy) + 0.5) * scaleY - 0.5
            let iyMask = min(maskH - 1, max(0, Int((ySrc * maskScaleY).rounded())))
            let rowOff = fy * fw
            for fx in marginX..<(fw - marginX) {
                let idx = rowOff + fx
                let xSrc = (Double(fx) + 0.5) * scaleX - 0.5
                let xCur = xSrc + xShiftOffsetPx
                if xCur < srcMarginX || xCur > Double(srcW - 1) - srcMarginX { continue }

                if hasMask, let m = cardMask {
                    let ixMask = min(maskW - 1, max(0, Int((xSrc * maskScaleX).rounded())))
                    if m[iyMask * maskW + ixMask] < 128 { continue }
                }
                domainPixelCount += 1

                if let fb = fbErrMap, fb[idx] > tauFB { continue }

                let rawU = primaryU[idx]
                let rawV = primaryV[idx]
                if !rawU.isFinite || !rawV.isFinite { continue }
                if abs(rawV) > tauEpi { continue }

                // 対応先座標の枠内・マスク内チェック
                let xTarget = xSrc + Double(rawU)
                let yTarget = ySrc + Double(rawV)
                if xTarget < srcMarginX || xTarget > Double(srcW - 1) - srcMarginX { continue }
                if yTarget < srcMarginY || yTarget > Double(srcH - 1) - srcMarginY { continue }

                if hasMask, let m = cardMask {
                    let txMask = min(maskW - 1, max(0, Int((xTarget * maskScaleX).rounded())))
                    let tyMask = min(maskH - 1, max(0, Int((yTarget * maskScaleY).rounded())))
                    if m[tyMask * maskW + txMask] < 128 { continue }
                }

                let pEff = rawU * signMultiplier + shiftSigned
                parallaxMap[idx] = pEff
                validMask[idx] = 255
                initialValues.append(pEff)
            }
        }

        guard initialValues.count >= 64 else {
            return makeEmpty(fw: fw, fh: fh, srcW: srcW, srcH: srcH, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX)
        }

        // 2. 物理妥当レンジ制約（中央値 ± 20% W を超える極端スパイクを除外）
        initialValues.sort()
        let coarseMedian = initialValues[initialValues.count / 2]
        let maxDev = Float(Double(srcW) * options.maxDeviationFromMedianRatio)
        var afterRangeCount = 0
        for i in 0..<n where validMask[i] != 0 {
            if abs(parallaxMap[i] - coarseMedian) > maxDev {
                validMask[i] = 0
                parallaxMap[i] = .nan
            } else {
                afterRangeCount += 1
            }
        }

        guard afterRangeCount >= 64 else {
            return makeEmpty(fw: fw, fh: fh, srcW: srcW, srcH: srcH, isSwapped: isSwapped, shiftDeltaX: shiftDeltaX)
        }

        // 3. 4 近傍連結成分ラベリングによる微小孤立島除去（ゴミ・フラッシュ反射・偽マッチ島の棄却）
        let tauJump = Float(max(2.0, Double(srcW) * options.jumpStepWidthRatio))
        let minIslandPixels = max(
            options.minComponentPixels,
            Int((Double(afterRangeCount) * options.minComponentAreaRatio).rounded(.up))
        )

        var visited = [UInt8](repeating: 0, count: n)
        var queue = [Int](repeating: 0, count: n)
        var componentIndices: [Int] = []
        componentIndices.reserveCapacity(4096)
        var removedIslands = 0

        for startIdx in 0..<n {
            if validMask[startIdx] == 0 || visited[startIdx] != 0 { continue }

            visited[startIdx] = 1
            var head = 0
            var tail = 0
            queue[tail] = startIdx
            tail += 1
            componentIndices.removeAll(keepingCapacity: true)

            while head < tail {
                let cur = queue[head]
                head += 1
                componentIndices.append(cur)
                let curP = parallaxMap[cur]
                let cx = cur % fw
                let cy = cur / fw

                if cx > 0 {
                    let nb = cur - 1
                    if validMask[nb] != 0 && visited[nb] == 0 && abs(parallaxMap[nb] - curP) <= tauJump {
                        visited[nb] = 1
                        queue[tail] = nb
                        tail += 1
                    }
                }
                if cx + 1 < fw {
                    let nb = cur + 1
                    if validMask[nb] != 0 && visited[nb] == 0 && abs(parallaxMap[nb] - curP) <= tauJump {
                        visited[nb] = 1
                        queue[tail] = nb
                        tail += 1
                    }
                }
                if cy > 0 {
                    let nb = cur - fw
                    if validMask[nb] != 0 && visited[nb] == 0 && abs(parallaxMap[nb] - curP) <= tauJump {
                        visited[nb] = 1
                        queue[tail] = nb
                        tail += 1
                    }
                }
                if cy + 1 < fh {
                    let nb = cur + fw
                    if validMask[nb] != 0 && visited[nb] == 0 && abs(parallaxMap[nb] - curP) <= tauJump {
                        visited[nb] = 1
                        queue[tail] = nb
                        tail += 1
                    }
                }
            }

            if componentIndices.count < minIslandPixels {
                removedIslands += componentIndices.count
                for idx in componentIndices {
                    validMask[idx] = 0
                    parallaxMap[idx] = .nan
                }
            }
        }

        // 4. クリーン視差マップからロバスト極値 (P0.5 / P99.5)・代表座標・外縁 8% バイオレーション評価
        var cleanVals: [Float] = []
        cleanVals.reserveCapacity(afterRangeCount)
        var edgeVals: [Float] = []
        edgeVals.reserveCapacity(afterRangeCount / 4)

        let leftEdgeX = Double(srcW) * options.edgeBandRatio
        let rightEdgeX = Double(srcW) * (1.0 - options.edgeBandRatio)
        let topEdgeY = Double(srcH) * options.edgeBandRatio
        let bottomEdgeY = Double(srcH) * (1.0 - options.edgeBandRatio)

        for fy in marginY..<(fh - marginY) {
            let ySrc = (Double(fy) + 0.5) * scaleY - 0.5
            let isYEdge = (ySrc <= topEdgeY || ySrc >= bottomEdgeY)
            let rowOff = fy * fw
            for fx in marginX..<(fw - marginX) {
                let idx = rowOff + fx
                guard validMask[idx] != 0 else { continue }
                let p = parallaxMap[idx]
                cleanVals.append(p)
                let xCur = (Double(fx) + 0.5) * scaleX - 0.5 + xShiftOffsetPx
                if isYEdge || xCur <= leftEdgeX || xCur >= rightEdgeX {
                    edgeVals.append(p)
                }
            }
        }

        let inlierCount = cleanVals.count
        let inlierRatio = Double(inlierCount) / Double(max(1, domainPixelCount))
        let isReliable = (inlierCount >= 64 && inlierRatio >= options.minInlierRatio)
        guard inlierCount >= 64 else {
            return StudioRAFTDisparityAnalysis(
                flowWidth: fw, flowHeight: fh, sourceWidth: srcW, sourceHeight: srcH,
                isSwapped: isSwapped, shiftDeltaX: shiftDeltaX,
                inlierCount: inlierCount, inlierRatio: inlierRatio, isReliable: false,
                removedIslandPixelCount: removedIslands,
                nearParallaxPx: 0, farParallaxPx: 0, medianParallaxPx: 0,
                nearPercent: 0, farPercent: 0, totalRangePercent: 0,
                nearPoint: .zero, farPoint: .zero,
                hasWindowViolationRisk: false, worstEdgeParallaxPx: 0,
                effectiveParallaxMap: parallaxMap, validMask: validMask, sampledPoints: []
            )
        }

        cleanVals.sort()
        let nearIdx = min(cleanVals.count - 1, max(0, Int((Double(cleanVals.count - 1) * 0.005).rounded())))
        let farIdx = min(cleanVals.count - 1, max(0, Int((Double(cleanVals.count - 1) * 0.995).rounded())))
        let nearP = Double(cleanVals[nearIdx])
        let farP = Double(cleanVals[farIdx])
        let medP = Double(cleanVals[cleanVals.count / 2])

        // 代表座標（P0.5 / P99.5 に最も近い有効画素の重心座標）
        var nearSumX = 0.0, nearSumY = 0.0, nearCnt = 0.0
        var farSumX = 0.0, farSumY = 0.0, farCnt = 0.0
        let tolNear = max(0.5, (farP - nearP) * 0.015)
        for fy in marginY..<(fh - marginY) {
            let ySrc = (Double(fy) + 0.5) * scaleY - 0.5
            let rowOff = fy * fw
            for fx in marginX..<(fw - marginX) {
                let idx = rowOff + fx
                guard validMask[idx] != 0 else { continue }
                let p = Double(parallaxMap[idx])
                if abs(p - nearP) <= tolNear {
                    let xCur = min(Double(srcW - 1), max(0.0, (Double(fx) + 0.5) * scaleX - 0.5 + xShiftOffsetPx))
                    nearSumX += xCur; nearSumY += ySrc; nearCnt += 1.0
                }
                if abs(p - farP) <= tolNear {
                    let xCur = min(Double(srcW - 1), max(0.0, (Double(fx) + 0.5) * scaleX - 0.5 + xShiftOffsetPx))
                    farSumX += xCur; farSumY += ySrc; farCnt += 1.0
                }
            }
        }
        let nearPt = nearCnt > 0 ? SIMD2(nearSumX / nearCnt, nearSumY / nearCnt) : SIMD2(Double(srcW) * 0.5, Double(srcH) * 0.5)
        let farPt = farCnt > 0 ? SIMD2(farSumX / farCnt, farSumY / farCnt) : SIMD2(Double(srcW) * 0.5, Double(srcH) * 0.5)

        // 外縁 8% 帯域のウィンドウバイオレーション厳密判定
        var hasWV = false
        var worstEdgeP = 0.0
        if !edgeVals.isEmpty {
            edgeVals.sort()
            let negEdgeCount = edgeVals.prefix(while: { $0 < -0.5 }).count
            let minNegEdgePixels = max(8, Int((Double(edgeVals.count) * 0.003).rounded(.up)))
            let edgeP01 = Double(edgeVals[min(edgeVals.count - 1, max(0, Int(Double(edgeVals.count - 1) * 0.01)))])
            worstEdgeP = edgeP01
            if negEdgeCount >= minNegEdgePixels && edgeP01 < -0.5 {
                hasWV = true
            }
        }

        // 5. 既存 StereoWindowOptimizer 連携用の空間均等サンプル点抽出
        let cols = max(4, options.gridSampleCols)
        let rows = max(4, options.gridSampleRows)
        var samples: [StudioRAFTDisparitySamplePoint] = []
        samples.reserveCapacity(cols * rows + 2)
        let cellW = Double(fw - 2 * marginX) / Double(cols)
        let cellH = Double(fh - 2 * marginY) / Double(rows)
        for gy in 0..<rows {
            let cy0 = marginY + Int((Double(gy) * cellH).rounded(.down))
            let cy1 = min(fh - marginY, max(cy0 + 1, marginY + Int((Double(gy + 1) * cellH).rounded(.down))))
            for gx in 0..<cols {
                let cx0 = marginX + Int((Double(gx) * cellW).rounded(.down))
                let cx1 = min(fw - marginX, max(cx0 + 1, marginX + Int((Double(gx + 1) * cellW).rounded(.down))))
                var cellP: [Float] = []
                cellP.reserveCapacity(16)
                let stepY = max(1, (cy1 - cy0) / 4)
                let stepX = max(1, (cx1 - cx0) / 4)
                var yy = cy0
                while yy < cy1 {
                    var xx = cx0
                    while xx < cx1 {
                        let idx = yy * fw + xx
                        if validMask[idx] != 0 {
                            cellP.append(parallaxMap[idx])
                        }
                        xx += stepX
                    }
                    yy += stepY
                }
                guard !cellP.isEmpty else { continue }
                cellP.sort()
                let mp = Double(cellP[cellP.count / 2])
                let xSrc = (0.5 * Double(cx0 + cx1)) * scaleX - 0.5 + xShiftOffsetPx
                let ySrc = (0.5 * Double(cy0 + cy1)) * scaleY - 0.5
                let clampedX = min(Double(srcW - 1), max(0.0, xSrc))
                let clampedY = min(Double(srcH - 1), max(0.0, ySrc))
                let isEdge = (clampedX <= leftEdgeX || clampedX >= rightEdgeX || clampedY <= topEdgeY || clampedY >= bottomEdgeY)
                samples.append(StudioRAFTDisparitySamplePoint(x: clampedX, y: clampedY, parallax: mp, isEdge: isEdge))
            }
        }
        // ロバスト極値点も明示追加して P0.5 / P99.5 レンジを保持
        samples.append(StudioRAFTDisparitySamplePoint(
            x: nearPt.x, y: nearPt.y, parallax: nearP,
            isEdge: (nearPt.x <= leftEdgeX || nearPt.x >= rightEdgeX || nearPt.y <= topEdgeY || nearPt.y >= bottomEdgeY)
        ))
        samples.append(StudioRAFTDisparitySamplePoint(
            x: farPt.x, y: farPt.y, parallax: farP,
            isEdge: (farPt.x <= leftEdgeX || farPt.x >= rightEdgeX || farPt.y <= topEdgeY || farPt.y >= bottomEdgeY)
        ))

        let invW = 100.0 / Double(srcW)
        let nearPct = nearP * invW
        let farPct = farP * invW
        let totalPct = max(0.0, farPct - nearPct)

        return StudioRAFTDisparityAnalysis(
            flowWidth: fw,
            flowHeight: fh,
            sourceWidth: srcW,
            sourceHeight: srcH,
            isSwapped: isSwapped,
            shiftDeltaX: shiftDeltaX,
            inlierCount: inlierCount,
            inlierRatio: inlierRatio,
            isReliable: isReliable,
            removedIslandPixelCount: removedIslands,
            nearParallaxPx: nearP,
            farParallaxPx: farP,
            medianParallaxPx: medP,
            nearPercent: nearPct,
            farPercent: farPct,
            totalRangePercent: totalPct,
            nearPoint: nearPt,
            farPoint: farPt,
            hasWindowViolationRisk: hasWV,
            worstEdgeParallaxPx: worstEdgeP,
            effectiveParallaxMap: parallaxMap,
            validMask: validMask,
            sampledPoints: samples
        )
    }

    // MARK: - Helpers

    private static func makeEmpty(
        fw: Int, fh: Int, srcW: Int, srcH: Int, isSwapped: Bool, shiftDeltaX: Double
    ) -> StudioRAFTDisparityAnalysis {
        let n = max(0, fw * fh)
        return StudioRAFTDisparityAnalysis(
            flowWidth: fw, flowHeight: fh, sourceWidth: srcW, sourceHeight: srcH,
            isSwapped: isSwapped, shiftDeltaX: shiftDeltaX,
            inlierCount: 0, inlierRatio: 0, isReliable: false, removedIslandPixelCount: 0,
            nearParallaxPx: 0, farParallaxPx: 0, medianParallaxPx: 0,
            nearPercent: 0, farPercent: 0, totalRangePercent: 0,
            nearPoint: .zero, farPoint: .zero,
            hasWindowViolationRisk: false, worstEdgeParallaxPx: 0,
            effectiveParallaxMap: [Float](repeating: .nan, count: n),
            validMask: [UInt8](repeating: 0, count: n),
            sampledPoints: []
        )
    }

    /// 物理右眼座標系における双方向一貫性誤差 `||f_RL(x_R) + f_LR(x_R + f_RL(x_R))||` を計算する
    private static func computeBackwardFBConsistencyError(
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
            let rowOff = y * fw
            for x in 0..<fw {
                let idx = rowOff + x
                let u = bX[idx]
                let v = bY[idx]
                let tx = Float(x) + u * sx
                let ty = Float(y) + v * sy
                if tx < 0 || tx > maxX || ty < 0 || ty > maxY {
                    err[idx] = 1e4
                    continue
                }
                let x0 = Int(floor(tx))
                let y0 = Int(floor(ty))
                let x1 = min(fw - 1, x0 + 1)
                let y1 = min(fh - 1, y0 + 1)
                let fx = tx - Float(x0)
                let fy = ty - Float(y0)
                let w00 = (1 - fx) * (1 - fy)
                let w10 = fx * (1 - fy)
                let w01 = (1 - fx) * fy
                let w11 = fx * fy
                let i00 = y0 * fw + x0
                let i10 = y0 * fw + x1
                let i01 = y1 * fw + x0
                let i11 = y1 * fw + x1
                let fu = w00 * fX[i00] + w10 * fX[i10] + w01 * fX[i01] + w11 * fX[i11]
                let fv = w00 * fY[i00] + w10 * fY[i10] + w01 * fY[i01] + w11 * fY[i11]
                err[idx] = hypot(u + fu, v + fv)
            }
        }
        return err
    }
}

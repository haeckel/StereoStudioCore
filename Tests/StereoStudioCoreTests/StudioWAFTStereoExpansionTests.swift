import XCTest
@testable import StereoStudioCore

final class StudioWAFTStereoExpansionTests: XCTestCase {

    func testFlipHorizontalAndLRCConsistency() {
        let w = 32
        let h = 16
        let n = w * h

        // RGB 水平反転の往復一致
        var rgb = [UInt8](repeating: 0, count: n * 3)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 3
                rgb[i] = UInt8(x * 7 % 256)
                rgb[i + 1] = UInt8(y * 13 % 256)
                rgb[i + 2] = UInt8((x + y) % 256)
            }
        }
        let flipped = StudioWAFTStereoLRC.flipHorizontalRGB(rgb, width: w, height: h)
        let restored = StudioWAFTStereoLRC.flipHorizontalRGB(flipped, width: w, height: h)
        XCTAssertEqual(restored, rgb)

        // 定数視差 d = 4.0 px の LRC 一貫性誤差が内部領域で 0.0 になることを検証
        let dispL = [Float](repeating: 4.0, count: n)
        let dispR = [Float](repeating: 4.0, count: n)
        let lrc = StudioWAFTStereoLRC.computeConsistencyErrors(
            dispL: dispL,
            dispR: dispR,
            width: w,
            height: h,
            sourceWidth: w
        )
        XCTAssertGreaterThan(lrc.inlierRatio, 0.80)
        // 内部点 (x=10, y=8) は x_R = 6 で枠内かつ誤差 0
        XCTAssertLessThan(lrc.errorL[8 * w + 10], 1e-4)
        XCTAssertLessThan(lrc.errorR[8 * w + 10], 1e-4)
        // 左端 (x=1) は x_R = -3 で枠外 → 1e4
        XCTAssertGreaterThan(lrc.errorL[8 * w + 1], 1000.0)
    }

    func testWAFTBidirectionalPrepareFieldAndSynthesizeView() {
        let w = 64
        let h = 48
        let n = w * h
        let dispVal: Float = 6.0

        let geom = StudioWAFTStereoResamplingGeometry(sourceWidth: w, sourceHeight: h)
        let diag = StudioWAFTStereoDiagnostics(
            usedComputeUnitsLabel: "test",
            usedRetryShift: false,
            appliedShiftBucket: 52,
            zeroClippedRatio: 0.0,
            nonFiniteRatio: 0.0,
            mixLapMedianBucketPx: 0.5,
            mixLapHighUncRatio: 0.0,
            disparitySpanSourcePx: 6.0,
            precheckRAFTBucketDYP50: nil,
            precheckRAFTBucketDYP90: nil,
            unreliableReason: nil
        )
        let leftRes = StudioWAFTStereoResult(
            width: w,
            height: h,
            sourceWidth: w,
            sourceHeight: h,
            geometry: geom,
            disparitySourcePx: [Float](repeating: dispVal, count: n),
            uncertaintyBucketPx: [Float](repeating: 0.5, count: n),
            uncertaintySourcePx: [Float](repeating: 0.5, count: n),
            isReliable: true,
            diagnostics: diag,
            elapsedMs: 1.0
        )
        let dispR = [Float](repeating: dispVal, count: n)
        let lrc = StudioWAFTStereoLRC.computeConsistencyErrors(
            dispL: leftRes.disparitySourcePx,
            dispR: dispR,
            width: w,
            height: h,
            sourceWidth: w
        )
        let bi = StudioWAFTStereoBidirectionalResult(
            width: w,
            height: h,
            sourceWidth: w,
            sourceHeight: h,
            left: leftRes,
            rightDisparitySourcePx: dispR,
            rightUncertaintyBucketPx: [Float](repeating: 0.5, count: n),
            rightUncertaintySourcePx: [Float](repeating: 0.5, count: n),
            lrcErrorLeftSourcePx: lrc.errorL,
            lrcErrorRightSourcePx: lrc.errorR,
            isReliable: true,
            lrcInlierRatio: lrc.inlierRatio,
            elapsedMs: 2.0
        )

        let field = StudioRAFTRebaseliner.prepareField(
            waftBidirectional: bi,
            width: w,
            height: h,
            isSwapped: false,
            shiftDeltaX: 0.0
        )
        XCTAssertTrue(field.isReliable)
        // u_LR = -d_LR = -6.0, u_RL = +d_RL = +6.0
        let centerIdx = (h / 2) * w + (w / 2)
        XCTAssertEqual(field.uLR[centerIdx], -dispVal, accuracy: 0.1)
        XCTAssertEqual(field.uRL[centerIdx], dispVal, accuracy: 0.1)

        // 縦ストライプのテスト画像で t=0, t=0.5, t=1.0 の任意視点合成を検証
        var leftRGB = [UInt8](repeating: 20, count: n * 3)
        var rightRGB = [UInt8](repeating: 20, count: n * 3)
        for y in 0..<h {
            for x in 0..<w {
                if x >= 30 && x <= 34 {
                    let i = (y * w + x) * 3
                    leftRGB[i] = 240; leftRGB[i + 1] = 240; leftRGB[i + 2] = 240
                }
                if x >= 24 && x <= 28 {
                    let i = (y * w + x) * 3
                    rightRGB[i] = 240; rightRGB[i + 1] = 240; rightRGB[i + 2] = 240
                }
            }
        }

        // t = 0.0 -> 左眼完全一致バイパス
        let v0 = StudioRAFTRebaseliner.synthesizeView(leftRGB: leftRGB, rightRGB: rightRGB, field: field, t: 0.0)
        XCTAssertTrue(v0.wasBypassed)
        XCTAssertEqual(v0.rgb, leftRGB)

        // t = 1.0 -> 右眼完全一致バイパス
        let v1 = StudioRAFTRebaseliner.synthesizeView(leftRGB: leftRGB, rightRGB: rightRGB, field: field, t: 1.0)
        XCTAssertTrue(v1.wasBypassed)
        XCTAssertEqual(v1.rgb, rightRGB)

        // t = 0.5 -> ストライプ中心が x=32 と x=26 の中点 x=29 付近へ移動
        let vMid = StudioRAFTRebaseliner.synthesizeView(leftRGB: leftRGB, rightRGB: rightRGB, field: field, t: 0.5)
        XCTAssertFalse(vMid.wasBypassed)
        let midPx = vMid.rgb[((h / 2) * w + 29) * 3]
        XCTAssertGreaterThan(midPx, 180)
    }

    func testWAFTDisparityAnalyzerExcludesHighUncertaintySky() {
        let w = 64
        let h = 48
        let n = w * h
        let geom = StudioWAFTStereoResamplingGeometry(sourceWidth: w, sourceHeight: h)
        let diag = StudioWAFTStereoDiagnostics(
            usedComputeUnitsLabel: "test",
            usedRetryShift: false,
            appliedShiftBucket: 52,
            zeroClippedRatio: 0.0,
            nonFiniteRatio: 0.0,
            mixLapMedianBucketPx: 0.8,
            mixLapHighUncRatio: 0.1,
            disparitySpanSourcePx: 4.0,
            precheckRAFTBucketDYP50: nil,
            precheckRAFTBucketDYP90: nil,
            unreliableReason: nil
        )

        var disp = [Float](repeating: 2.0, count: n)
        var uncB = [Float](repeating: 0.6, count: n)
        // 上部 1/4 を「誤マッチの空（極端な視差 30px だが MixLaplace 不確実性 12.0px）」として配置
        for y in 0..<(h / 4) {
            for x in 0..<w {
                disp[y * w + x] = 30.0
                uncB[y * w + x] = 12.0
            }
        }
        let waftRes = StudioWAFTStereoResult(
            width: w,
            height: h,
            sourceWidth: w,
            sourceHeight: h,
            geometry: geom,
            disparitySourcePx: disp,
            uncertaintyBucketPx: uncB,
            uncertaintySourcePx: uncB,
            isReliable: true,
            diagnostics: diag,
            elapsedMs: 1.0
        )

        let analysis = StudioRAFTDisparityAnalyzer.analyze(waft: waftRes)
        XCTAssertTrue(analysis.isReliable)
        // 空の誤マッチ (d=30 -> p=-30) が除外され、地面の p=-2.0 付近のみが評価されていること
        XCTAssertEqual(analysis.nearParallaxPx, -2.0, accuracy: 0.5)
        XCTAssertEqual(analysis.farParallaxPx, -2.0, accuracy: 0.5)
    }

    func testLargeNegativeDisparitySwappedAndShiftDeltaXConsistency() {
        let w = 128
        let h = 64
        let n = w * h
        // 大負視差（-8.2% 相当 = -10.5 px @ w=128）＋ isSwapped == true ＋ shiftDeltaX == +4.0
        let negDisp: Float = -10.5
        let shiftDeltaX: Double = 4.0

        // retryShiftBucket = 96 のジオメトリで負視差が余裕で収まることを検証
        let geom96 = StudioWAFTStereoResamplingGeometry(sourceWidth: 1000, sourceHeight: 1000, shiftBucket: 96)
        XCTAssertGreaterThan(geom96.maxNegativeDisparitySourcePx, 150.0) // > 15%

        let geom = StudioWAFTStereoResamplingGeometry(sourceWidth: w, sourceHeight: h, shiftBucket: 96)
        let diag = StudioWAFTStereoDiagnostics(
            usedComputeUnitsLabel: "test",
            usedRetryShift: true,
            appliedShiftBucket: 96,
            zeroClippedRatio: 0.0,
            nonFiniteRatio: 0.0,
            mixLapMedianBucketPx: 0.6,
            mixLapHighUncRatio: 0.0,
            disparitySpanSourcePx: 10.5,
            precheckRAFTBucketDYP50: nil,
            precheckRAFTBucketDYP90: nil,
            unreliableReason: nil
        )
        let dispL = [Float](repeating: negDisp, count: n)
        let dispR = [Float](repeating: negDisp, count: n)
        let lrc = StudioWAFTStereoLRC.computeConsistencyErrors(
            dispL: dispL,
            dispR: dispR,
            width: w,
            height: h,
            sourceWidth: w
        )
        XCTAssertGreaterThan(lrc.inlierRatio, 0.80)

        let leftRes = StudioWAFTStereoResult(
            width: w,
            height: h,
            sourceWidth: w,
            sourceHeight: h,
            geometry: geom,
            disparitySourcePx: dispL,
            uncertaintyBucketPx: [Float](repeating: 0.5, count: n),
            uncertaintySourcePx: [Float](repeating: 0.5, count: n),
            isReliable: true,
            diagnostics: diag,
            elapsedMs: 1.0
        )
        let bi = StudioWAFTStereoBidirectionalResult(
            width: w,
            height: h,
            sourceWidth: w,
            sourceHeight: h,
            left: leftRes,
            rightDisparitySourcePx: dispR,
            rightUncertaintyBucketPx: [Float](repeating: 0.5, count: n),
            rightUncertaintySourcePx: [Float](repeating: 0.5, count: n),
            lrcErrorLeftSourcePx: lrc.errorL,
            lrcErrorRightSourcePx: lrc.errorR,
            isReliable: true,
            lrcInlierRatio: lrc.inlierRatio,
            elapsedMs: 2.0
        )

        // isSwapped == true 時の視差解析: p_view = u_RL - Δtx = (-10.5) - 4.0 = -14.5
        let analysis = StudioRAFTDisparityAnalyzer.analyze(
            waftBidirectional: bi,
            isSwapped: true,
            shiftDeltaX: shiftDeltaX
        )
        XCTAssertTrue(analysis.isReliable)
        XCTAssertEqual(analysis.medianParallaxPx, Double(negDisp) - shiftDeltaX, accuracy: 0.5)

        // prepareField の Δtx 追従: uLR = -d + Δtx = +14.5, uRL = +d - Δtx = -14.5
        let field = StudioRAFTRebaseliner.prepareField(
            waftBidirectional: bi,
            width: w,
            height: h,
            isSwapped: true,
            shiftDeltaX: shiftDeltaX
        )
        XCTAssertTrue(field.isReliable)
        let cIdx = (h / 2) * w + (w / 2)
        XCTAssertEqual(field.uLR[cIdx], -negDisp + Float(shiftDeltaX), accuracy: 0.1)
        XCTAssertEqual(field.uRL[cIdx], negDisp - Float(shiftDeltaX), accuracy: 0.1)
    }
}

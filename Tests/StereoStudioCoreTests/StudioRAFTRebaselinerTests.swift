import Foundation
import XCTest
@testable import StereoStudioCore

final class StudioRAFTRebaselinerTests: XCTestCase {

    /// 特徴的な縦ストライプ前景（視差 u_fg）とゼロ視差ウィンドウ面マーカー（u = 0）を持つ合成ステレオペアを生成
    private func makeSyntheticRebaselineScene(
        width w: Int,
        height h: Int,
        fgCenterX: Int,
        fgParallax: Float,
        windowMarkerX: Int,
        isPseudoscopicPhysical: Bool = false
    ) -> (leftRGB: [UInt8], rightRGB: [UInt8], flow: StudioRAFTFlowResult) {
        let n = w * h
        var leftRGB = [UInt8](repeating: 40, count: n * 3)
        var rightRGB = [UInt8](repeating: 40, count: n * 3)
        var fX = [Float](repeating: 0, count: n)
        let fY = [Float](repeating: 0, count: n)
        var bX = [Float](repeating: 0, count: n)
        let bY = [Float](repeating: 0, count: n)
        let fb = [Float](repeating: 0.05, count: n)

        let physFG = isPseudoscopicPhysical ? -fgParallax : fgParallax

        // 1. ゼロ視差マーカー（緑の縦バー、幅 8 px、左右同一位置 x = windowMarkerX）
        for y in (h / 4)..<(3 * h / 4) {
            for x in (windowMarkerX - 4)..<(windowMarkerX + 4) where x >= 0 && x < w {
                let i = (y * w + x) * 3
                leftRGB[i] = 30; leftRGB[i + 1] = 230; leftRGB[i + 2] = 40
                rightRGB[i] = 30; rightRGB[i + 1] = 230; rightRGB[i + 2] = 40
            }
        }

        // 2. 前景バー（明るい赤、幅 12 px、物理 L で fgCenterX、物理 R で fgCenterX + physFG）
        let halfW = 6
        for y in (h / 4)..<(3 * h / 4) {
            for dx in -halfW..<halfW {
                let xL = fgCenterX + dx
                let xR = Int((Float(xL) + physFG).rounded())
                if xL >= 0 && xL < w {
                    let iL = (y * w + xL) * 3
                    leftRGB[iL] = 240; leftRGB[iL + 1] = 35; leftRGB[iL + 2] = 35
                    fX[y * w + xL] = physFG
                }
                if xR >= 0 && xR < w {
                    let iR = (y * w + xR) * 3
                    rightRGB[iR] = 240; rightRGB[iR + 1] = 35; rightRGB[iR + 2] = 35
                    bX[y * w + xR] = -physFG
                }
            }
        }

        let geom = StudioRAFTResamplingGeometry(sourceWidth: w, sourceHeight: h, bucketWidth: w, bucketHeight: h)
        let flow = StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: w, sourceHeight: h,
            geometry: geom, forwardX: fX, forwardY: fY, backwardX: bX, backwardY: bY,
            fbConsistencyError: fb, usedMetalCorrelation: false, elapsedMs: 0
        )
        return (leftRGB, rightRGB, flow)
    }

    private func centroidX(of rgb: [UInt8], width w: Int, height h: Int, matching predicate: (UInt8, UInt8, UInt8) -> Bool) -> Double {
        var sumX = 0.0
        var cnt = 0.0
        for y in (h / 3)..<(2 * h / 3) {
            for x in 0..<w {
                let i = (y * w + x) * 3
                if predicate(rgb[i], rgb[i + 1], rgb[i + 2]) {
                    sumX += Double(x)
                    cnt += 1.0
                }
            }
        }
        return cnt > 0 ? (sumX / cnt) : -1.0
    }

    // MARK: - 1. Identity Scale (s == 1.0) Bit-Exact Bypass

    func testIdentityScaleBypassReturnsBitExactOriginalBuffers() {
        let w = 128, h = 128
        let scene = makeSyntheticRebaselineScene(width: w, height: h, fgCenterX: 70, fgParallax: -16.0, windowMarkerX: 28)

        let res = StudioRAFTRebaseliner.rebaseline(
            leftRGB: scene.leftRGB,
            rightRGB: scene.rightRGB,
            width: w,
            height: h,
            flow: scene.flow,
            scale: 1.0
        )
        XCTAssertTrue(res.wasBypassed)
        XCTAssertEqual(res.appliedScale, 1.0)
        XCTAssertEqual(res.leftRGB, scene.leftRGB, "s=1.0 must return bit-exact leftRGB")
        XCTAssertEqual(res.rightRGB, scene.rightRGB, "s=1.0 must return bit-exact rightRGB")
    }

    // MARK: - 2. Interpolation (s = 0.50) & Extrapolation (s = 1.25, 1.50) Exact Disparity Scaling & Zero-Window Invariance

    func testInterpolationAndExtrapolationExactDisparityScalingAndZeroWindowInvariance() {
        let w = 256, h = 128
        let fgX = 140
        let fgParallax: Float = -20.0 // 物理 L: 140, 物理 R: 120 -> 視差 -20 px
        let winX = 48                 // ウィンドウ面マーカー (u = 0)

        let scene = makeSyntheticRebaselineScene(width: w, height: h, fgCenterX: fgX, fgParallax: fgParallax, windowMarkerX: winX)
        let isRed: (UInt8, UInt8, UInt8) -> Bool = { r, g, b in r > 180 && g < 100 && b < 100 }
        let isGreen: (UInt8, UInt8, UInt8) -> Bool = { r, g, b in g > 180 && r < 100 && b < 100 }

        for scale in [0.50, 1.25, 1.50] {
            let res = StudioRAFTRebaseliner.rebaseline(
                leftRGB: scene.leftRGB,
                rightRGB: scene.rightRGB,
                width: w,
                height: h,
                flow: scene.flow,
                scale: scale
            )
            XCTAssertFalse(res.wasBypassed, "scale=\(scale) should synthesize")
            XCTAssertEqual(res.appliedScale, scale, accuracy: 1e-6)

            let fgL = centroidX(of: res.leftRGB, width: w, height: h, matching: isRed)
            let fgR = centroidX(of: res.rightRGB, width: w, height: h, matching: isRed)
            let measuredParallax = fgR - fgL
            let expectedParallax = Double(fgParallax) * scale

            let winL = centroidX(of: res.leftRGB, width: w, height: h, matching: isGreen)
            let winR = centroidX(of: res.rightRGB, width: w, height: h, matching: isGreen)

            print(String(
                format: "[RebaselineTest][s=%.2f][metal=%@] fgL=%.2f fgR=%.2f parallax=%.2f (expected=%.2f) | winL=%.2f winR=%.2f (expected=%.1f) | %.2fms",
                scale, res.usedMetal ? "Y" : "N", fgL, fgR, measuredParallax, expectedParallax, winL, winR, Double(winX) - 0.5, res.elapsedMs
            ))

            XCTAssertEqual(measuredParallax, expectedParallax, accuracy: 1.2, "Parallax must scale precisely by s=\(scale) (including right-eye extrapolation sign)")
            XCTAssertEqual(winL, Double(winX) - 0.5, accuracy: 0.6, "Zero-disparity window plane must stay stationary in L")
            XCTAssertEqual(winR, Double(winX) - 0.5, accuracy: 0.6, "Zero-disparity window plane must stay stationary in R")
            XCTAssertEqual(winR - winL, 0.0, accuracy: 0.5)
        }
    }

    // MARK: - 3. Swapped Sign Consistency & Δtx Offset & Low-Inlier Safe Bypass

    func testSwappedSignConsistencyDeltaTxOffsetAndLowInlierSafeBypass() {
        let w = 256, h = 128
        // 擬立体 (isSwapped == true) に対する内挿 s=0.50 と外挿 s=1.50
        let pseudo = makeSyntheticRebaselineScene(
            width: w, height: h, fgCenterX: 120, fgParallax: -20.0, windowMarkerX: 48, isPseudoscopicPhysical: true
        )
        let isRed: (UInt8, UInt8, UInt8) -> Bool = { r, g, b in r > 180 && g < 100 && b < 100 }

        for scale in [0.50, 1.50] {
            let res = StudioRAFTRebaseliner.rebaseline(
                leftRGB: pseudo.leftRGB, rightRGB: pseudo.rightRGB,
                width: w, height: h, flow: pseudo.flow, scale: scale, isSwapped: true
            )
            XCTAssertFalse(res.wasBypassed)
            let physL = centroidX(of: res.leftRGB, width: w, height: h, matching: isRed)
            let physR = centroidX(of: res.rightRGB, width: w, height: h, matching: isRed)
            // スワップ後の表示視差 = physL - physR（近景は負）
            let viewParallax = physL - physR
            XCTAssertEqual(viewParallax, -20.0 * scale, accuracy: 1.2, "Swapped view parallax must scale accurately for s=\(scale)")
        }

        // Δtx オフセット整合: prepareField に shiftDeltaX = +10.0 を渡すと、元 u_LR = -20 が -10 に、u_RL = +20 が +10 になる
        let normal = makeSyntheticRebaselineScene(width: w, height: h, fgCenterX: 140, fgParallax: -20.0, windowMarkerX: 48)
        let fieldShifted = StudioRAFTRebaseliner.prepareField(
            flow: normal.flow, width: w, height: h, isSwapped: false, shiftDeltaX: 10.0
        )
        XCTAssertTrue(fieldShifted.isReliable)
        // 元 fgCenterX=140 は Δtx=+10 後に左眼で 140 - 5 = 135 へ移動、視差は -20 + 10 = -10
        XCTAssertEqual(fieldShifted.uLR[(h / 2) * w + 135], -10.0, accuracy: 0.6)
        // 元右眼 120 は Δtx=+10 後に右眼で 120 + 5 = 125 へ移動、逆視差は +20 - 10 = +10
        XCTAssertEqual(fieldShifted.uRL[(h / 2) * w + 125], +10.0, accuracy: 0.6)

        // インライア < 10% の破綻フロー → 安全に 1.0 バイパス
        let n = w * h
        let badGeom = StudioRAFTResamplingGeometry(sourceWidth: w, sourceHeight: h, bucketWidth: w, bucketHeight: h)
        let badFlow = StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: w, sourceHeight: h,
            geometry: badGeom,
            forwardX: [Float](repeating: 0, count: n),
            forwardY: [Float](repeating: 0, count: n),
            backwardX: nil, backwardY: nil,
            fbConsistencyError: [Float](repeating: 50.0, count: n),
            usedMetalCorrelation: false, elapsedMs: 0
        )
        let bypassRes = StudioRAFTRebaseliner.rebaseline(
            leftRGB: normal.leftRGB, rightRGB: normal.rightRGB,
            width: w, height: h, flow: badFlow, scale: 0.65
        )
        XCTAssertTrue(bypassRes.wasBypassed, "Inlier ratio < 10% must safely bypass re-baselining")
        XCTAssertEqual(bypassRes.leftRGB, normal.leftRGB)
        XCTAssertEqual(bypassRes.rightRGB, normal.rightRGB)
    }
}

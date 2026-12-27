import Foundation
import simd
import XCTest
@testable import StereoStudioCore

final class StudioRAFTDisparityAnalyzerTests: XCTestCase {

    /// 合成双方向フロー生成ヘルパー（物理左眼座標系で `u_LR(x, y)` を定義し、一貫する `u_RL` と `fbErr` を構築）
    private func makeSyntheticFlow(
        width w: Int,
        height h: Int,
        parallaxAt: (Int, Int) -> Float,
        verticalAt: (Int, Int) -> Float = { _, _ in 0 },
        fbErrAt: (Int, Int) -> Float = { _, _ in 0.1 }
    ) -> StudioRAFTFlowResult {
        let n = w * h
        var fX = [Float](repeating: 0, count: n)
        var fY = [Float](repeating: 0, count: n)
        var bX = [Float](repeating: 0, count: n)
        var bY = [Float](repeating: 0, count: n)
        var fb = [Float](repeating: 0, count: n)

        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let u = parallaxAt(x, y)
                let v = verticalAt(x, y)
                fX[idx] = u
                fY[idx] = v
                fb[idx] = fbErrAt(x, y)
            }
        }
        // 対応先の右眼座標へ逆フロー -u を配置（背景先書き・手前優先）
        // まず遠景（大きい u）から先に書いて近景（小さい u）で上書き
        var order = [Int](0..<n)
        order.sort { fX[$0] > fX[$1] }
        for idx in order {
            let x = idx % w
            let y = idx / w
            let u = fX[idx]
            let v = fY[idx]
            let rx = Int((Float(x) + u).rounded())
            let ry = Int((Float(y) + v).rounded())
            if rx >= 0 && rx < w && ry >= 0 && ry < h {
                bX[ry * w + rx] = -u
                bY[ry * w + rx] = -v
            }
        }
        let geom = StudioRAFTResamplingGeometry(sourceWidth: w, sourceHeight: h, bucketWidth: w, bucketHeight: h)
        return StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: w, sourceHeight: h,
            geometry: geom,
            forwardX: fX, forwardY: fY,
            backwardX: bX, backwardY: bY,
            fbConsistencyError: fb,
            usedMetalCorrelation: false, elapsedMs: 0
        )
    }

    func testConnectedComponentFilterRejectsMicroNoiseIslandsAndPreservesSlenderForeground() {
        let w = 256, h = 256
        // 背景: +16 px、中央に細長い実前景柱 (幅 10 px × 高さ 160 px = 1600 px ≈ 2.6%): -12 px
        // さらに物理妥当レンジ内の微小ゴミ島 (4×4 = 16 px < 24 px): -28 px、フラッシュ反射偽島 (5×5 = 25 px < 0.15% ≈ 90 px): +38 px
        let flow = makeSyntheticFlow(width: w, height: h) { x, y in
            if x >= 40 && x < 44 && y >= 40 && y < 44 {
                return -28.0 // 微小ゴミ（16 px、中央値差 44 px < 51.2 px で Step 2 通過 → BFS で除去）
            }
            if x >= 150 && x < 155 && y >= 180 && y < 185 {
                return 38.0 // 微小反射（25 px、x+u=193 枠内＆中央値差 22 px で Step 2 通過 → BFS で除去）
            }
            if x >= 120 && x < 130 && y >= 48 && y < 208 {
                return -12.0 // 細長い実前景（1600 px）
            }
            return 16.0
        }

        let res = StudioRAFTDisparityAnalyzer.analyze(flow: flow)
        XCTAssertTrue(res.isReliable)
        XCTAssertGreaterThanOrEqual(res.removedIslandPixelCount, 41, "Both 16px and 25px micro-islands must be removed")
        XCTAssertEqual(res.nearParallaxPx, -12.0, accuracy: 0.5, "Micro dust island (-28px) must not pollute nearParallaxPx; slender pole (-12px) must remain")
        XCTAssertEqual(res.farParallaxPx, 16.0, accuracy: 0.5, "Micro flash island (+38px) must not pollute farParallaxPx")
        XCTAssertEqual(res.nearPercent, -12.0 / 256.0 * 100.0, accuracy: 0.25)
        XCTAssertEqual(res.farPercent, 16.0 / 256.0 * 100.0, accuracy: 0.25)
        XCTAssertFalse(res.hasWindowViolationRisk, "Central pole does not touch 8% edge band")
    }

    func testSwappedSignAndCoordinateConsistencyMatchesViewStereoConvention() {
        let w = 256, h = 256
        // 擬立体（左右逆の物理ペア）を模擬：
        // 物理的には前景が +14 px（右眼が右寄り）、背景が -10 px（右眼が左寄り）になっている状態。
        let n = w * h
        var fX = [Float](repeating: -10.0, count: n)
        let fY = [Float](repeating: 0.0, count: n)
        var bX = [Float](repeating: +10.0, count: n)
        let bY = [Float](repeating: 0.0, count: n)
        let fb = [Float](repeating: 0.1, count: n)

        // 物理 R（＝スワップ後の表示左眼）の中央左寄り矩形 (x in 80..<130, y in 70..<190) に実前景を配置
        // 物理 R -> 物理 L へは -14 px（表示左眼で近景 = -14 px）
        for y in 70..<190 {
            for xR in 80..<130 {
                let xL = xR - 14
                bX[y * w + xR] = -14.0
                fX[y * w + xL] = +14.0
            }
        }
        let geom = StudioRAFTResamplingGeometry(sourceWidth: w, sourceHeight: h, bucketWidth: w, bucketHeight: h)
        let flow = StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: w, sourceHeight: h,
            geometry: geom, forwardX: fX, forwardY: fY, backwardX: bX, backwardY: bY,
            fbConsistencyError: fb, usedMetalCorrelation: false, elapsedMs: 0
        )

        // isSwapped == true で解析：近景 = -14 px（負）、遠景 = +10 px（正）、代表座標は物理 R 側の中心 x≈105
        let swapped = StudioRAFTDisparityAnalyzer.analyze(flow: flow, isSwapped: true)
        XCTAssertTrue(swapped.isReliable)
        XCTAssertEqual(swapped.nearParallaxPx, -14.0, accuracy: 0.5)
        XCTAssertEqual(swapped.farParallaxPx, 10.0, accuracy: 0.5)
        XCTAssertEqual(swapped.nearPoint.x, 104.5, accuracy: 3.0, "Swapped nearPoint must be in physical-R (display-left) coordinates")

        // Δtx = +4.0（物理パララックス +4 ⇒ スワップ後表示パララックス -4）の整合確認
        let swappedShifted = StudioRAFTDisparityAnalyzer.analyze(flow: flow, isSwapped: true, shiftDeltaX: 4.0)
        XCTAssertEqual(swappedShifted.nearParallaxPx, -18.0, accuracy: 0.5)
        XCTAssertEqual(swappedShifted.farParallaxPx, 6.0, accuracy: 0.5)
    }

    func testEdge8PercentWindowViolationAndShiftDeltaXOffset() {
        let w = 256, h = 256
        // 左端帯域（x in 8..<20, y in 60..<200）に手前飛び出し (-8 px) の前景オブジェクト
        let flow = makeSyntheticFlow(width: w, height: h) { x, y in
            if x >= 8 && x < 22 && y >= 60 && y < 200 {
                return -8.0
            }
            return 10.0
        }

        let res0 = StudioRAFTDisparityAnalyzer.analyze(flow: flow, shiftDeltaX: 0.0)
        XCTAssertTrue(res0.isReliable)
        XCTAssertTrue(res0.hasWindowViolationRisk, "Foreground (-8px) inside left 8% band must trigger window violation")
        XCTAssertEqual(res0.nearParallaxPx, -8.0, accuracy: 0.5)

        // Δtx = +10.0 で奥へ押し込むと -8 + 10 = +2 px > 0 となりバイオレーション解消
        let resShifted = StudioRAFTDisparityAnalyzer.analyze(flow: flow, shiftDeltaX: 10.0)
        XCTAssertFalse(resShifted.hasWindowViolationRisk, "Pushing scene behind window by +10px must clear violation")
        XCTAssertEqual(resShifted.nearParallaxPx, 2.0, accuracy: 0.5)
        XCTAssertEqual(resShifted.farParallaxPx, 20.0, accuracy: 0.5)
    }
}

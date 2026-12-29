import CoreGraphics
import Foundation
import ImageIO
import XCTest
@testable import StereoStudioCore

final class StudioRAFTDepthMapAndRGBDTests: XCTestCase {

    private func makeTestColorCGImage(width w: Int, height h: Int) -> CGImage {
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                rgba[i] = UInt8((x * 255) / max(1, w - 1))
                rgba[i + 1] = UInt8((y * 255) / max(1, h - 1))
                rgba[i + 2] = UInt8(((x + y) * 127) / max(1, w + h - 2))
            }
        }
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        let provider = CGDataProvider(data: Data(rgba) as CFData)!
        return CGImage(
            width: w, height: h,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
            space: cs, bitmapInfo: info, provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )!
    }

    // MARK: - 1. 16-bit Depth PNG & 16-bit SBS RGB+D PNG Roundtrip (ColorSync Gamma-Free Check)

    func test16BitDepthAndRGBDSideBySideRoundtripAccuracyWithoutColorSyncGammaShift() throws {
        let w = 128, h = 64
        let checkpoints: [Float] = [0.0, 0.25, 0.50, 0.75, 1.0]
        var values = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                // 5 段階の定数ストライプ（0.0, 0.25, 0.50, 0.75, 1.0）＋ 滑らかなグラデーション
                if y < 32 {
                    let band = min(checkpoints.count - 1, (x * checkpoints.count) / w)
                    values[y * w + x] = checkpoints[band]
                } else {
                    values[y * w + x] = Float(x) / Float(w - 1)
                }
            }
        }

        // (A) 16-bit グレースケール PNG ラウンドトリップ
        guard let depth16PNG = RGBDImageCodec.encodeDisparityTo16BitPNG(values: values, width: w, height: h),
              let dSrc = CGImageSourceCreateWithData(depth16PNG as CFData, nil),
              let dCG = CGImageSourceCreateImageAtIndex(dSrc, 0, nil),
              let decodedDepth16 = RGBDImageCodec.extractNormalizedDisparity(from: dCG) else {
            XCTFail("Failed to encode/decode 16-bit grayscale depth PNG")
            return
        }
        XCTAssertEqual(decodedDepth16.count, values.count)
        var maxErrDepth16: Float = 0.0
        for i in 0..<values.count {
            maxErrDepth16 = max(maxErrDepth16, abs(decodedDepth16[i] - values[i]))
        }
        print(String(format: "[RGBD16Test] 16-bit Grayscale PNG maxAbsError = %.6f", maxErrDepth16))
        XCTAssertLessThan(maxErrDepth16, 1e-4, "16-bit depth PNG roundtrip error must be < 1e-4")

        // (B) 16-bit Side-by-Side RGB+D PNG → autoSplitRGBDFileIfApplicable ラウンドトリップ
        let colorCG = makeTestColorCGImage(width: w, height: h)
        guard let rgbd16PNG = RGBDImageCodec.composeRGBD16BitSideBySidePNG(
            colorImage: colorCG,
            disparityValues: values,
            width: w,
            height: h
        ) else {
            XCTFail("Failed to compose 16-bit SBS RGB+D PNG")
            return
        }
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("RGBD16Roundtrip_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let rgbdURL = tmpDir.appendingPathComponent("sample_rgbd.png")
        try rgbd16PNG.write(to: rgbdURL)

        guard let split = RGBDImageCodec.autoSplitRGBDFileIfApplicable(url: rgbdURL) else {
            XCTFail("RGBDImageCodec.autoSplitRGBDFileIfApplicable failed on 16-bit SBS RGB+D PNG")
            return
        }
        XCTAssertEqual(split.width, w)
        XCTAssertEqual(split.height, h)
        XCTAssertEqual(split.disparityValues.count, values.count)

        var maxErrRGBD16: Float = 0.0
        var maxMidErr: Float = 0.0
        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let err = abs(split.disparityValues[idx] - values[idx])
                maxErrRGBD16 = max(maxErrRGBD16, err)
                if y < 32 {
                    maxMidErr = max(maxMidErr, err)
                }
            }
        }
        print(String(format: "[RGBD16Test] 16-bit SBS RGB+D PNG maxAbsError = %.6f (checkpoints 0/0.25/0.5/0.75/1.0 maxErr = %.6f)", maxErrRGBD16, maxMidErr))
        XCTAssertLessThan(maxErrRGBD16, 1e-4, "16-bit SBS RGB+D roundtrip error must be < 1e-4 (no ColorSync gamma distortion)")
        XCTAssertLessThan(maxMidErr, 1e-4)

        // (C) 既存の 8-bit SBS RGB+D PNG 読み込み後方互換も 100% 維持
        guard let legacy8PNG = RGBDImageCodec.composeRGBDSideBySidePNG(colorImage: colorCG, depthImage: dCG) else {
            XCTFail("Failed to compose legacy 8-bit SBS RGB+D PNG")
            return
        }
        let legacyURL = tmpDir.appendingPathComponent("legacy_rgbd.png")
        try legacy8PNG.write(to: legacyURL)
        guard let legacySplit = RGBDImageCodec.autoSplitRGBDFileIfApplicable(url: legacyURL) else {
            XCTFail("Legacy 8-bit SBS RGB+D import must remain compatible")
            return
        }
        XCTAssertEqual(legacySplit.width, w)
        XCTAssertEqual(legacySplit.height, h)
    }

    // MARK: - 2. StudioHandoff Polarity Conversion (DepthStereo vs SplatStereo)

    func testStudioHandoffPolarityConversionForDepthStereoAndSplatStereo() throws {
        let w = 64, h = 64
        let colorCG = makeTestColorCGImage(width: w, height: h)
        // disparityNearHigh: 上半分 = 近景 (0.85), 下半分 = 遠景 (0.15)
        var depthNearHigh = [Float](repeating: 0.15, count: w * h)
        for y in 0..<(h / 2) {
            for x in 0..<w {
                depthNearHigh[y * w + x] = 0.85
            }
        }

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("HandoffPolarity_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let written = try StudioHandoffManager.writePackage(
            sourceApp: "ViewStereo",
            sourceTitle: "TestCard",
            colorImage: colorCG,
            depthValues: depthNearHigh,
            depthConvention: .disparityNearHigh,
            zeroDisparityPlane: 0.42,
            includeRGBDSideBySide: true,
            metadata: ["mode": "StereoPair", "depthSource": "RAFT"],
            stagingRootURL: tmpRoot
        )

        // SplatStereo (.disparityNearHigh): そのまま近=0.85, 遠=0.15
        let forSplat = try StudioHandoffManager.readPackage(
            id: written.id,
            targetConvention: StudioAppTarget.splatstereo.preferredDepthConvention,
            stagingRootURL: tmpRoot
        )
        XCTAssertEqual(forSplat.depthConvention, .disparityNearHigh)
        XCTAssertEqual(forSplat.payload.zeroDisparityPlane ?? -1, 0.42, accuracy: 1e-6)
        guard let splatDepth = forSplat.depthValues else {
            XCTFail("Expected depth values for SplatStereo")
            return
        }
        XCTAssertEqual(splatDepth[10 * w + 32], 0.85, accuracy: 1e-4)
        XCTAssertEqual(splatDepth[50 * w + 32], 0.15, accuracy: 1e-4)

        // DepthStereo (.depthNearLow): 自動反転 近=0.15, 遠=0.85
        let forDepthStereo = try StudioHandoffManager.readPackage(
            id: written.id,
            targetConvention: StudioAppTarget.depthstereo.preferredDepthConvention,
            stagingRootURL: tmpRoot
        )
        XCTAssertEqual(forDepthStereo.depthConvention, .depthNearLow)
        guard let dsDepth = forDepthStereo.depthValues else {
            XCTFail("Expected depth values for DepthStereo")
            return
        }
        XCTAssertEqual(dsDepth[10 * w + 32], 0.15, accuracy: 1e-4)
        XCTAssertEqual(dsDepth[50 * w + 32], 0.85, accuracy: 1e-4)

        // resolveHandoffOpenURLIfApplicable 経由の 16-bit *_rgbd.png 精度検証（DepthStereo 向け）
        let handoffURL = StudioHandoffManager.handoffURL(for: .depthstereo, id: written.id)!
        guard let resolvedURL = StudioHandoffManager.resolveHandoffOpenURLIfApplicable(
            handoffURL,
            for: .depthstereo,
            stagingRootURL: tmpRoot
        ),
              let resolvedSplit = RGBDImageCodec.autoSplitRGBDFileIfApplicable(url: resolvedURL) else {
            XCTFail("resolveHandoffOpenURLIfApplicable must produce valid 16-bit RGB+D PNG")
            return
        }
        XCTAssertEqual(resolvedSplit.disparityValues[10 * w + 32], 0.15, accuracy: 1e-4)
        XCTAssertEqual(resolvedSplit.disparityValues[50 * w + 32], 0.85, accuracy: 1e-4)
    }

    func testStudioHandoffResolveAndPrepareTemporaryRGBD16BitPrecisionForDepthPanorSplat() throws {
        // ViewStereo 送信 (.disparityNearHigh, 16-bit 5段階＋グラデーション) を
        // DepthStereo (.depthNearLow) / PanorStereo (.depthNearLow) / SplatStereo (.disparityNearHigh) が
        // resolveHandoffOpenURLIfApplicable → prepareTemporaryRGBDImportIfApplicable → extractNormalizedDisparity
        // 経由で受け取った際の全ピクセル 16-bit 精度（最大誤差 < 1e-4）と極性整合をエンドツーエンド検証する
        let w = 128, h = 64
        let colorCG = makeTestColorCGImage(width: w, height: h)
        let checkpoints: [Float] = [0.0, 0.25, 0.50, 0.75, 1.0]
        var srcNearHigh = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                if y < h / 2 {
                    let band = min(checkpoints.count - 1, (x * checkpoints.count) / w)
                    srcNearHigh[y * w + x] = checkpoints[band]
                } else {
                    srcNearHigh[y * w + x] = Float(x) / Float(w - 1)
                }
            }
        }

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("HandoffE2E16_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let written = try StudioHandoffManager.writePackage(
            sourceApp: "ViewStereo",
            sourceTitle: "ArchivalPlate",
            colorImage: colorCG,
            depthValues: srcNearHigh,
            depthConvention: .disparityNearHigh,
            zeroDisparityPlane: 0.45,
            includeRGBDSideBySide: true,
            metadata: ["mode": "StereoPair", "depthSource": "RAFT"],
            stagingRootURL: tmpRoot
        )

        let cases: [(target: StudioAppTarget, expectInverted: Bool)] = [
            (.depthstereo, true),
            (.panorstereo, true),
            (.splatstereo, false)
        ]

        for c in cases {
            let handoffURL = try XCTUnwrap(StudioHandoffManager.handoffURL(for: c.target, id: written.id))
            let resolvedURL = try XCTUnwrap(
                StudioHandoffManager.resolveHandoffOpenURLIfApplicable(
                    handoffURL,
                    for: c.target,
                    stagingRootURL: tmpRoot
                ),
                "resolveHandoffOpenURLIfApplicable failed for \(c.target.rawValue)"
            )
            let prepared = try XCTUnwrap(
                RGBDImageCodec.prepareTemporaryRGBDImportIfApplicable(url: resolvedURL),
                "prepareTemporaryRGBDImportIfApplicable failed for \(c.target.rawValue)"
            )
            defer {
                try? FileManager.default.removeItem(at: prepared.colorFileURL.deletingLastPathComponent())
            }

            // 分離カラー PNG の寸法整合確認（SplatStereo / DepthStereo / PanorStereo 共通）
            let colorSrc = try XCTUnwrap(CGImageSourceCreateWithURL(prepared.colorFileURL as CFURL, nil))
            let splitColor = try XCTUnwrap(CGImageSourceCreateImageAtIndex(colorSrc, 0, nil))
            XCTAssertEqual(splitColor.width, w)
            XCTAssertEqual(splitColor.height, h)

            // 16-bit グレースケール PNG を ColorSync バイパス読み戻しして全ピクセル誤差 < 1e-4 を検証
            let depthSrc = try XCTUnwrap(CGImageSourceCreateWithData(prepared.depth16BitPNG as CFData, nil))
            let depthCG = try XCTUnwrap(CGImageSourceCreateImageAtIndex(depthSrc, 0, nil))
            let decoded = try XCTUnwrap(RGBDImageCodec.extractNormalizedDisparity(from: depthCG))
            XCTAssertEqual(decoded.count, w * h)

            var maxErr: Float = 0.0
            for i in 0..<(w * h) {
                let expected = c.expectInverted ? (1.0 - srcNearHigh[i]) : srcNearHigh[i]
                maxErr = max(maxErr, abs(decoded[i] - expected))
            }
            XCTAssertLessThan(
                maxErr,
                1e-4,
                "E2E 16-bit Handoff maxAbsError for \(c.target.rawValue) must be < 1e-4 (got \(maxErr))"
            )
        }
    }

    // MARK: - 3. StudioRAFTDepthMapGenerator (Occlusion Background Fill + Edge Snap + Card Mask + Zero Plane)

    func testRAFTDepthMapGeneratorOcclusionBackgroundPriorityCardMaskAndZeroPlane() {
        let fw = 128, fh = 128
        let fullW = 256, fullH = 256

        // ガイド RGB: 中央前景ブロック（x in 80..<176, y in 64..<192）を明るい赤、背景を暗い青
        var guideRGB = [UInt8](repeating: 0, count: fullW * fullH * 3)
        for y in 0..<fullH {
            for x in 0..<fullW {
                let idx = (y * fullW + x) * 3
                let isFG = (x >= 80 && x < 176 && y >= 64 && y < 192)
                guideRGB[idx] = isFG ? 220 : 35
                guideRGB[idx + 1] = isFG ? 60 : 55
                guideRGB[idx + 2] = isFG ? 50 : 140
            }
        }

        // フロー（128x128）: 前景 = -12 px（近景）、背景 = +8 px（遠景）。
        // 前景左隣の幅 6 px を FB 不一致オクルージョン帯に設定 → 背景側 (+8 px, 近接度 0.0) で埋まるべき！
        var fX = [Float](repeating: 8.0, count: fw * fh)
        let fY = [Float](repeating: 0.0, count: fw * fh)
        var fb = [Float](repeating: 0.1, count: fw * fh)
        for y in 32..<96 {
            for x in 40..<88 {
                fX[y * fw + x] = -12.0
            }
            for x in 34..<40 {
                fX[y * fw + x] = -12.0 // 偽の前景値を置いておいても FB 不一致なので背景優先補完されるはず
                fb[y * fw + x] = 10.0
            }
        }
        let geom = StudioRAFTResamplingGeometry(sourceWidth: fullW, sourceHeight: fullH, bucketWidth: fw, bucketHeight: fh)
        let flow = StudioRAFTFlowResult(
            flowWidth: fw, flowHeight: fh, sourceWidth: fullW, sourceHeight: fullH,
            geometry: geom, forwardX: fX, forwardY: fY, backwardX: nil, backwardY: nil,
            fbConsistencyError: fb, usedMetalCorrelation: false, elapsedMs: 0
        )

        // 四隅をアーチ外に見立てた cardMask（上部角を 0 に）
        var cardMask = [UInt8](repeating: 255, count: fullW * fullH)
        for y in 0..<24 {
            for x in 0..<24 {
                cardMask[y * fullW + x] = 0
            }
        }

        guard let depthRes = StudioRAFTDepthMapGenerator.generate(
            guidePrimaryRGB: guideRGB,
            width: fullW,
            height: fullH,
            flow: flow,
            cardMask: cardMask,
            isSwapped: false
        ) else {
            XCTFail("StudioRAFTDepthMapGenerator.generate returned nil")
            return
        }

        XCTAssertEqual(depthRes.width, fullW)
        XCTAssertEqual(depthRes.height, fullH)
        XCTAssertTrue(depthRes.isReliable)

        // 前景中心は白（~1.0）、遠景背景は黒（~0.0）
        let fgVal = depthRes.disparityNearHigh[128 * fullW + 128]
        let bgVal = depthRes.disparityNearHigh[128 * fullW + 220]
        // オクルージョン帯（x=72, y=128 — 前景 x=80 のすぐ左、元ガイド RGB は背景色）は背景寄り（< 0.25）で埋まるべき！
        let occVal = depthRes.disparityNearHigh[128 * fullW + 72]
        // cardMask 外 (x=8, y=8) は厳密 0.0
        let maskedOutVal = depthRes.disparityNearHigh[8 * fullW + 8]

        print(String(
            format: "[DepthGenTest] fg=%.3f bg=%.3f occ(bg-priority)=%.3f maskOut=%.3f zeroPlane=%.3f metal=%@ elapsed=%.2fms",
            fgVal, bgVal, occVal, maskedOutVal, depthRes.zeroDisparityPlane,
            depthRes.usedMetalGuidedFilter ? "Y" : "N", depthRes.elapsedMs
        ))

        XCTAssertGreaterThan(fgVal, 0.85, "Foreground should map near 1.0 (white)")
        XCTAssertLessThan(bgVal, 0.15, "Background should map near 0.0 (black)")
        XCTAssertLessThan(occVal, 0.25, "Occlusion band next to foreground must be filled with background depth, not foreground halo")
        XCTAssertEqual(maskedOutVal, 0.0, accuracy: 1e-6, "Pixels outside cardMask must be zeroed")
        // near=-12 (dNear=+12), far=+8 (dFar=-8), span=20 => zero plane (d=0) = (0 - (-8))/20 = 0.40
        XCTAssertEqual(depthRes.zeroDisparityPlane, 0.40, accuracy: 0.05)
    }
}

import Foundation
import StereoStudioCore
import XCTest

final class StudioWAFTStereoTests: XCTestCase {

    // MARK: - 1. Geometry, Low-Res Vertical Guard & Aspect Ratio

    func testResamplingGeometryNormalLowResAndWideAspect() {
        // (A) 通常高解像度ステレオカード (1200x1250): 有効枠 588x640 を全活用
        let normal = StudioWAFTStereoResamplingGeometry(
            sourceWidth: 1200, sourceHeight: 1250,
            bucketWidth: 640, bucketHeight: 640, shiftBucket: 52
        )
        XCTAssertFalse(normal.usedZeroPadLetterbox)
        XCTAssertEqual(normal.validWidth, 588)
        XCTAssertEqual(normal.validHeight, 640)
        XCTAssertEqual(normal.padTop, 0)
        XCTAssertEqual(normal.padBottom, 0)
        XCTAssertEqual(normal.padRightExtra, 0)
        XCTAssertLessThanOrEqual(normal.scaleY, 1.0)

        // (B) 低解像度カード (480x400): 縦拡大を禁止 (r_y <= 1.0) し上下・右へゼロパディング
        let lowRes = StudioWAFTStereoResamplingGeometry(
            sourceWidth: 480, sourceHeight: 400,
            bucketWidth: 640, bucketHeight: 640, shiftBucket: 52
        )
        XCTAssertTrue(lowRes.usedZeroPadLetterbox)
        XCTAssertEqual(lowRes.validWidth, 480)
        XCTAssertEqual(lowRes.validHeight, 400)
        XCTAssertEqual(lowRes.scaleY, 1.0, accuracy: 1e-6)
        XCTAssertEqual(lowRes.padTop, 120)
        XCTAssertEqual(lowRes.padTop + lowRes.validHeight + lowRes.padBottom, 640)
        XCTAssertEqual(lowRes.shiftBucket + lowRes.validWidth + lowRes.padRightExtra, 640)

        // (C) 16:9 横長 (1920x1080): 歪み比 > 1.6 のため等方縮小＋上下ゼロパディング
        let wide = StudioWAFTStereoResamplingGeometry(
            sourceWidth: 1920, sourceHeight: 1080,
            bucketWidth: 640, bucketHeight: 640, shiftBucket: 52
        )
        XCTAssertTrue(wide.usedZeroPadLetterbox)
        XCTAssertEqual(wide.validWidth, 588)
        XCTAssertEqual(wide.validHeight, 330)
        XCTAssertLessThan(wide.scaleY, 0.35)
        XCTAssertEqual(wide.padTop + wide.validHeight + wide.padBottom, 640)
    }

    // MARK: - 2. Zero-Padding NCHW Layout & Disparity / MixLaplace Recovery

    func testZeroPaddedNCHWLayoutAndOutputRecovery() {
        let srcW = 128, srcH = 96
        let geom = StudioWAFTStereoResamplingGeometry(
            sourceWidth: srcW, sourceHeight: srcH,
            bucketWidth: 192, bucketHeight: 192, shiftBucket: 32
        )
        XCTAssertTrue(geom.usedZeroPadLetterbox)
        XCTAssertEqual(geom.validWidth, 128)
        XCTAssertEqual(geom.validHeight, 96)
        XCTAssertEqual(geom.padTop, 48)
        XCTAssertEqual(geom.padRightExtra, 32)

        // 定数色 RGB=(120, 180, 240) を入力してゼロパディング境界が厳密に 0.0 になることを検証
        var rgb = [UInt8](repeating: 0, count: srcW * srcH * 3)
        for i in 0..<(srcW * srcH) {
            rgb[i * 3] = 120
            rgb[i * 3 + 1] = 180
            rgb[i * 3 + 2] = 240
        }

        let leftNCHW = geom.makeZeroPaddedNCHW(rgb: rgb, isLeft: true)
        let rightNCHW = geom.makeZeroPaddedNCHW(rgb: rgb, isLeft: false)
        let bw = geom.bucketWidth
        let bh = geom.bucketHeight
        let plane = bw * bh

        // 左画像: 左パディング [0..<32], 上パディング [0..<48], 右余白 [160..<192] は厳密に 0.0
        XCTAssertEqual(leftNCHW[geom.padTop * bw + 0], 0.0)
        XCTAssertEqual(leftNCHW[geom.padTop * bw + 31], 0.0)
        XCTAssertEqual(leftNCHW[geom.padTop * bw + 32], 120.0, accuracy: 1e-3)
        XCTAssertEqual(leftNCHW[plane + geom.padTop * bw + 32], 180.0, accuracy: 1e-3)
        XCTAssertEqual(leftNCHW[2 * plane + geom.padTop * bw + 32], 240.0, accuracy: 1e-3)
        XCTAssertEqual(leftNCHW[geom.padTop * bw + 160], 0.0)
        XCTAssertEqual(leftNCHW[0 * bw + 64], 0.0)

        // 右画像: 左端 x=0 から有効、右パディング [128..<192] は厳密に 0.0
        XCTAssertEqual(rightNCHW[geom.padTop * bw + 0], 120.0, accuracy: 1e-3)
        XCTAssertEqual(rightNCHW[geom.padTop * bw + 127], 120.0, accuracy: 1e-3)
        XCTAssertEqual(rightNCHW[geom.padTop * bw + 128], 0.0)
        XCTAssertEqual(rightNCHW[geom.padTop * bw + 191], 0.0)

        // 既知のシフト後バケット視差を埋めて復元精度を検証（真値: 左半分 -14px, 右半分 +18px）
        var bucketDisp = [Float](repeating: 0, count: plane)
        var bucketInfo = [Float](repeating: 0, count: 4 * plane)
        for y in 0..<geom.validHeight {
            for x in 0..<geom.validWidth {
                let bIdx = (y + geom.padTop) * bw + (x + geom.shiftBucket)
                let gtDisp: Float = (x < geom.validWidth / 2) ? -14.0 : 18.0
                bucketDisp[bIdx] = gtDisp * geom.scaleX + Float(geom.shiftBucket)
                // MixLaplace: logits = (0, 0) -> w0=0.5, w1=0.5, log_b = log(3.0) -> scale = 0.5*3 + 0.5*1 = 2.0
                bucketInfo[bIdx] = 0.0
                bucketInfo[plane + bIdx] = 0.0
                bucketInfo[2 * plane + bIdx] = log(3.0)
            }
        }

        let extracted = geom.extractValidOutputs(bucketDisp: bucketDisp, bucketDeltaInfo: bucketInfo)
        XCTAssertEqual(extracted.disparitySourcePx[0], -14.0, accuracy: 1e-4)
        XCTAssertEqual(extracted.disparitySourcePx[geom.validWidth - 1], 18.0, accuracy: 1e-4)
        XCTAssertEqual(extracted.uncertaintyBucketPx[0], 2.0, accuracy: 1e-4)
    }

    // MARK: - 3. 3-Stage Reliability Gate

    func testReliabilityGatePrecheckSaturationAndCollapse() {
        let w = 64, h = 64
        let n = w * h
        let geom = StudioWAFTStereoResamplingGeometry(
            sourceWidth: 640, sourceHeight: 640,
            bucketWidth: 640, bucketHeight: 640, shiftBucket: 52
        )
        let opts = StudioWAFTStereoOptions()

        // Gate 1: 正常な垂直ズレ (0.5px) は通過、高垂直ズレ (2.5px) は拒否
        let raftGeom = StudioRAFTResamplingGeometry(sourceWidth: 640, sourceHeight: 640, bucketWidth: w, bucketHeight: h)
        let okFlow = StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: 640, sourceHeight: 640,
            geometry: raftGeom,
            forwardX: [Float](repeating: -8.0, count: n),
            forwardY: [Float](repeating: 0.5, count: n),
            backwardX: nil, backwardY: nil,
            fbConsistencyError: [Float](repeating: 0.2, count: n),
            usedMetalCorrelation: false, elapsedMs: 0
        )
        XCTAssertTrue(StudioWAFTStereoReliabilityGate.evaluatePrecheckRAFTDY(flow: okFlow, geometry: geom, options: opts).passed)

        let badDYFlow = StudioRAFTFlowResult(
            flowWidth: w, flowHeight: h, sourceWidth: 640, sourceHeight: 640,
            geometry: raftGeom,
            forwardX: [Float](repeating: -8.0, count: n),
            forwardY: [Float](repeating: 2.5, count: n),
            backwardX: nil, backwardY: nil,
            fbConsistencyError: [Float](repeating: 0.2, count: n),
            usedMetalCorrelation: false, elapsedMs: 0
        )
        let preBad = StudioWAFTStereoReliabilityGate.evaluatePrecheckRAFTDY(flow: badDYFlow, geometry: geom, options: opts)
        XCTAssertFalse(preBad.passed)
        XCTAssertGreaterThan(preBad.bucketDYP50, 2.0)

        // Gate 2: 0 張り付き飽和 >= 10% -> canRetry=true ならリトライ要求、false なら unreliable
        var dispSrc = [Float](repeating: 0, count: n)
        for i in 0..<n { dispSrc[i] = (i < n / 2) ? -12.0 : 12.0 }
        var shiftedSat = [Float](repeating: 40.0, count: n)
        for i in 0..<(n / 5) { shiftedSat[i] = 0.0 } // 20% clipped at 0
        let normalUnc = [Float](repeating: 1.2, count: n)

        let satRetry = StudioWAFTStereoReliabilityGate.evaluateOutputs(
            shiftedBucketDisp: shiftedSat, disparitySourcePx: dispSrc, uncertaintyBucketPx: normalUnc,
            width: w, height: h, options: opts, canRetryWithLargerShift: true
        )
        XCTAssertFalse(satRetry.isReliable)
        XCTAssertTrue(satRetry.needsShiftRetry)

        let satFinal = StudioWAFTStereoReliabilityGate.evaluateOutputs(
            shiftedBucketDisp: shiftedSat, disparitySourcePx: dispSrc, uncertaintyBucketPx: normalUnc,
            width: w, height: h, options: opts, canRetryWithLargerShift: false
        )
        XCTAssertFalse(satFinal.isReliable)
        XCTAssertFalse(satFinal.needsShiftRetry)

        // Gate 3: MixLaplace 崩壊 (median > 4.0 && highUnc >= 40%) -> unreliable
        let healthyShifted = [Float](repeating: 40.0, count: n)
        let collapsedUnc = [Float](repeating: 8.5, count: n)
        let collapseEval = StudioWAFTStereoReliabilityGate.evaluateOutputs(
            shiftedBucketDisp: healthyShifted, disparitySourcePx: dispSrc, uncertaintyBucketPx: collapsedUnc,
            width: w, height: h, options: opts, canRetryWithLargerShift: false
        )
        XCTAssertFalse(collapseEval.isReliable)
        XCTAssertNotNil(collapseEval.unreliableReason)

        // 正常ケース
        let okEval = StudioWAFTStereoReliabilityGate.evaluateOutputs(
            shiftedBucketDisp: healthyShifted, disparitySourcePx: dispSrc, uncertaintyBucketPx: normalUnc,
            width: w, height: h, options: opts, canRetryWithLargerShift: true
        )
        XCTAssertTrue(okEval.isReliable)
        XCTAssertFalse(okEval.needsShiftRetry)
        XCTAssertNil(okEval.unreliableReason)
    }

    // MARK: - 4. Model Catalog, OS Cache Marker Invalidation & Full Cleanup

    func testModelCatalogCacheMarkerInvalidationZipVerifyAndFullRemoval() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("StudioWAFTStereoTests_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let model = StudioStereoDepthModel.waftStereoDAv2S640FP16
        XCTAssertTrue(model.hasConfiguredReleaseDigest)
        XCTAssertEqual(model.expectedBytes, 142_102_392)

        // 1. ダミー .mlpackage を ZIP 化して SHA-256 検証インストールをテスト
        let srcDir = tmpRoot.appendingPathComponent("src_pkg", isDirectory: true)
        let pkgDir = srcDir.appendingPathComponent(model.primaryPackageName, isDirectory: true)
        try FileManager.default.createDirectory(at: pkgDir, withIntermediateDirectories: true)
        try Data("dummy-mlpackage".utf8).write(to: pkgDir.appendingPathComponent("Manifest.json"))

        let zipURL = tmpRoot.appendingPathComponent("test_waft.mlpackage.zip")
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        ditto.arguments = ["-c", "-k", "--keepParent", pkgDir.path, zipURL.path]
        try ditto.run()
        ditto.waitUntilExit()
        XCTAssertEqual(ditto.terminationStatus, 0)

        let validSHA = try StudioAuxiliaryModelDownloader.computeSHA256(of: zipURL)
        let appSupportBase = tmpRoot.appendingPathComponent("AppSupport", isDirectory: true)
        let modelsRoot = StudioStereoDepthModel.modelsDirectory(createIfMissing: true, overrideAppSupportBaseURL: appSupportBase)

        // 不正 SHA-256 は確実に拒否される
        XCTAssertThrowsError(
            try StudioAuxiliaryModelDownloader.installVerifiedZipArchive(
                zipURL: zipURL,
                expectedSHA256: String(repeating: "0", count: 64),
                targetPackageName: model.primaryPackageName,
                destinationRoot: modelsRoot,
                removeSourceZipOnFinish: false
            )
        )

        // 正しい SHA-256 で展開成功
        let installedURL = try StudioAuxiliaryModelDownloader.installVerifiedZipArchive(
            zipURL: zipURL,
            expectedSHA256: validSHA,
            targetPackageName: model.primaryPackageName,
            destinationRoot: modelsRoot,
            removeSourceZipOnFinish: true
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: installedURL.path))
        XCTAssertTrue(model.isInstalled(overrideAppSupportBaseURL: appSupportBase))

        // 2. コンパイルキャッシュ & OS バージョンマーカーの有効性 / OS 更新無効化
        let compiledURL = model.compiledModelCacheURL(createParentIfMissing: true, overrideAppSupportBaseURL: appSupportBase)
        try FileManager.default.createDirectory(at: compiledURL, withIntermediateDirectories: true)
        try Data("dummy-mlmodelc".utf8).write(to: compiledURL.appendingPathComponent("coremldata.bin"))

        let marker = StudioStereoDepthModel.CacheMarker(
            modelId: model.id,
            modelSHA256: validSHA,
            osVersionString: "Version 27.2.1 (Build 26B131)",
            anePrewarmed: true
        )
        try model.writeCacheMarker(marker, overrideAppSupportBaseURL: appSupportBase)

        XCTAssertTrue(model.isANEPrewarmCacheValid(
            currentOSVersion: "Version 27.2.1 (Build 26B131)",
            expectedDigestOverride: validSHA,
            overrideAppSupportBaseURL: appSupportBase
        ))
        // OS アップデートで自動無効化
        XCTAssertFalse(model.isANEPrewarmCacheValid(
            currentOSVersion: "Version 27.3.0 (Build 26C100)",
            expectedDigestOverride: validSHA,
            overrideAppSupportBaseURL: appSupportBase
        ))
        // モデル差し替え（SHA 変更）で自動無効化
        XCTAssertFalse(model.isANEPrewarmCacheValid(
            currentOSVersion: "Version 27.2.1 (Build 26B131)",
            expectedDigestOverride: String(repeating: "a", count: 64),
            overrideAppSupportBaseURL: appSupportBase
        ))
        XCTAssertGreaterThan(model.installedTotalBytes(overrideAppSupportBaseURL: appSupportBase), 0)

        // 3. 一括削除で本体・.mlmodelc キャッシュ・マーカーすべて残留ゼロ
        let removed = try model.removeInstalledModelAndCache(overrideAppSupportBaseURL: appSupportBase)
        XCTAssertEqual(removed.count, 3)
        XCTAssertFalse(model.isInstalled(overrideAppSupportBaseURL: appSupportBase))
        XCTAssertFalse(FileManager.default.fileExists(atPath: compiledURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: model.cacheMarkerURL(overrideAppSupportBaseURL: appSupportBase).path))
        XCTAssertEqual(model.installedTotalBytes(overrideAppSupportBaseURL: appSupportBase), 0)
    }

    // MARK: - 5. Confidence-Weighted Refiner (Metal + CPU Fallback), Outlier Exclusion, ShiftDeltaX & CardMask

    func testDepthRefinerWeightedMPSAndCPUFallbackOutlierExclusionAndMask() {
        let fullW = 192, fullH = 192
        let lowW = 96, lowH = 96
        let geom = StudioWAFTStereoResamplingGeometry(
            sourceWidth: fullW, sourceHeight: fullH,
            bucketWidth: 128, bucketHeight: 128, shiftBucket: 16
        )

        var guideRGB = [UInt8](repeating: 0, count: fullW * fullH * 3)
        var cardMask = [UInt8](repeating: 255, count: fullW * fullH)
        for y in 0..<fullH {
            for x in 0..<fullW {
                let idx = y * fullW + x
                // 左上コーナーをアーチ外マスク (= 0) に設定
                if x < 16 && y < 16 { cardMask[idx] = 0 }
                let isFG = (x >= fullW / 3 && x < (2 * fullW) / 3 && y >= fullH / 4 && y < (3 * fullH) / 4)
                guideRGB[idx * 3] = isFG ? 225 : 40
                guideRGB[idx * 3 + 1] = isFG ? 95 : 70
                guideRGB[idx * 3 + 2] = isFG ? 65 : 155
            }
        }

        var dispLow = [Float](repeating: -8.0, count: lowW * lowH)
        var uncLow = [Float](repeating: 1.0, count: lowW * lowH)
        for y in 0..<lowH {
            for x in 0..<lowW {
                let idx = y * lowW + x
                let isFG = (x >= lowW / 3 && x < (2 * lowW) / 3 && y >= lowH / 4 && y < (3 * lowH) / 4)
                if isFG {
                    dispLow[idx] = 10.0
                }
                // 右端 5% に極端な低信頼外れ値 (-200px, unc=12px) を注入 -> 高信頼レンジ統計から除外されるべき
                if x >= lowW - 5 {
                    dispLow[idx] = -200.0
                    uncLow[idx] = 12.0
                }
            }
        }

        let diag = StudioWAFTStereoDiagnostics(
            usedComputeUnitsLabel: "test", usedRetryShift: false, appliedShiftBucket: 16,
            zeroClippedRatio: 0, nonFiniteRatio: 0, mixLapMedianBucketPx: 1.0,
            mixLapHighUncRatio: 0.05, disparitySpanSourcePx: 18.0,
            precheckRAFTBucketDYP50: nil, precheckRAFTBucketDYP90: nil, unreliableReason: nil
        )
        let waftRes = StudioWAFTStereoResult(
            width: lowW, height: lowH, sourceWidth: fullW, sourceHeight: fullH,
            geometry: geom,
            disparitySourcePx: dispLow,
            uncertaintyBucketPx: uncLow,
            uncertaintySourcePx: uncLow,
            isReliable: true, diagnostics: diag, elapsedMs: 1.0
        )

        // 信頼度重み計算の単調性チェック
        let weights = StudioWAFTStereoDepthRefiner.computeConfidenceWeights(uncertaintyBucketPx: [0.5, 1.5, 4.5, 12.0])
        XCTAssertEqual(weights[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(weights[1], 1.0, accuracy: 1e-6)
        XCTAssertLessThan(weights[2], 0.4)
        XCTAssertGreaterThanOrEqual(weights[3], 0.05)

        // CPU パス & Metal パス（実機 Metal 利用可能時）双方で同一契約を検証
        for useMetal in [false, true] {
            let opts = StudioWAFTStereoDepthRefinerOptions(useMetalGuidedFilter: useMetal)
            guard let depthRes = StudioWAFTStereoDepthRefiner.refine(
                guidePrimaryRGB: guideRGB,
                width: fullW, height: fullH,
                waftResult: waftRes,
                cardMask: cardMask,
                shiftDeltaX: 6.0,
                options: opts
            ) else {
                XCTFail("StudioWAFTStereoDepthRefiner.refine returned nil (useMetal=\(useMetal))")
                return
            }

            // 外れ値 (-200) がレンジから除外されているため、dNear = 10 - 6 = +4, dFar = -8 - 6 = -14 -> zeroPlane = 14 / 18 = 0.7778
            XCTAssertEqual(depthRes.zeroDisparityPlane, 14.0 / 18.0, accuracy: 0.03)
            XCTAssertEqual(depthRes.disparityNearHigh.count, fullW * fullH)

            // マスク外 (左上コーナー) は厳密に 0.0
            XCTAssertEqual(depthRes.disparityNearHigh[0], 0.0, accuracy: 1e-6)
            XCTAssertEqual(depthRes.disparityNearHigh[10 * fullW + 10], 0.0, accuracy: 1e-6)

            // 前景中心は 1.0 付近、背景は 0.0 付近（低信頼外れ値に潰されていないこと）
            let fgCenter = depthRes.disparityNearHigh[(fullH / 2) * fullW + (fullW / 2)]
            let bgCorner = depthRes.disparityNearHigh[(fullH - 20) * fullW + 20]
            XCTAssertGreaterThan(fgCenter, 0.85, "useMetal=\(useMetal)")
            XCTAssertLessThan(bgCorner, 0.15, "useMetal=\(useMetal)")
            XCTAssertTrue(depthRes.disparityNearHigh.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
        }
    }

    // MARK: - 6. Blast Radius Guard

    func testStudioAuxiliaryModelRemainsIsolatedFromStereoDepthModels() {
        // 2DtoStereo 設定画面が ForEach(StudioAuxiliaryModel.allCases) を使うため、既存 3 モデルから増やさないことを保証
        XCTAssertEqual(StudioAuxiliaryModel.allCases.map(\.rawValue), ["ddcolor_large", "ddcolor_tiny", "lama_inpaint"])
    }
}

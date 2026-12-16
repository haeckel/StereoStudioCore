import XCTest
import CoreGraphics
import Photos
@testable import StereoStudioCore

final class StereoStudioCoreTests: XCTestCase {

    // MARK: - StudioUpdateManager Semver Comparison

    func testSemverComparison() {
        XCTAssertEqual(StudioUpdateManager.compareVersions("0.2.0", "0.1.0"), .orderedDescending)
        XCTAssertEqual(StudioUpdateManager.compareVersions("v2.1.1", "2.1.1"), .orderedSame)
        XCTAssertEqual(StudioUpdateManager.compareVersions("0.10.0", "0.2.9"), .orderedDescending)
        XCTAssertEqual(StudioUpdateManager.compareVersions("0.2.0", "0.2.1"), .orderedAscending)
        XCTAssertEqual(StudioUpdateManager.compareVersions("1.0", "1.0.0"), .orderedSame)
    }

    // MARK: - StudioModelLocator

    func testModelLocatorFindsHostFirstThenCrossSeries() throws {
        let fm = FileManager.default
        let tmpBase = fm.temporaryDirectory.appendingPathComponent("StudioModelLocatorTests-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpBase, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpBase) }

        // PanorStereo 側にモデルを配置
        let panorModelDir = tmpBase.appendingPathComponent("PanorStereo/Models/DepthPro", isDirectory: true)
        try fm.createDirectory(at: panorModelDir, withIntermediateDirectories: true)
        let panorFile = panorModelDir.appendingPathComponent("DepthPro_fp16.mlmodelc")
        try Data([1, 2, 3]).write(to: panorFile)

        // DepthStereo からは PanorStereo 側のモデルを自動共有検出できる
        let crossHit = StudioModelLocator.locateExistingItem(
            relativeSubpath: "Models/DepthPro/DepthPro_fp16.mlmodelc",
            preferredAppFolder: "DepthStereo",
            overrideAppSupportBaseURL: tmpBase
        )
        XCTAssertEqual(crossHit?.url.path, panorFile.path)
        XCTAssertEqual(crossHit?.ownerFolder, "PanorStereo")

        // DepthStereo 自身にもモデルが置かれたらホスト側が最優先になる
        let depthModelDir = tmpBase.appendingPathComponent("DepthStereo/Models/DepthPro", isDirectory: true)
        try fm.createDirectory(at: depthModelDir, withIntermediateDirectories: true)
        let depthFile = depthModelDir.appendingPathComponent("DepthPro_fp16.mlmodelc")
        try Data([4, 5, 6]).write(to: depthFile)

        let hostHit = StudioModelLocator.locateExistingItem(
            relativeSubpath: "Models/DepthPro/DepthPro_fp16.mlmodelc",
            preferredAppFolder: "DepthStereo",
            overrideAppSupportBaseURL: tmpBase
        )
        XCTAssertEqual(hostHit?.url.path, depthFile.path)
        XCTAssertEqual(hostHit?.ownerFolder, "DepthStereo")
    }

    // MARK: - StudioPresetClipboard

    func testPresetClipboardEncodeDecodeRoundtrip() {
        let payload = StudioPresetPayload(
            sourceApp: "DepthStereo",
            exportedAt: Date(timeIntervalSince1970: 1_763_000_000),
            stereoMode: 0,
            isHalfSBS: false,
            isSwapped: true,
            depth: 42.5,
            focus: 58.0,
            roll: -1.5,
            lightingEnabled: true,
            lightIntensity: 0.75,
            depthGamma: 1.15,
            enableEdgeProtection: true
        )

        guard let data = StudioPresetClipboard.encode(payload) else {
            return XCTFail("Failed to encode StudioPresetPayload")
        }
        let decoded = StudioPresetClipboard.decode(data)
        XCTAssertEqual(decoded, payload)

        // 関係ない JSON は nil になること
        let invalidData = Data("{\"hello\":\"world\"}".utf8)
        XCTAssertNil(StudioPresetClipboard.decode(invalidData))
    }

    // MARK: - RGBDImageCodec

    func testRGBDFilenameDetectionAndRoundtripSplit() throws {
        XCTAssertTrue(RGBDImageCodec.isLikelyRGBDFilename(URL(fileURLWithPath: "/tmp/sample_rgbd.png")))
        XCTAssertTrue(RGBDImageCodec.isLikelyRGBDFilename(URL(fileURLWithPath: "/tmp/scene_view_rgbd.png")))
        XCTAssertFalse(RGBDImageCodec.isLikelyRGBDFilename(URL(fileURLWithPath: "/tmp/regular_sbs.png")))
        XCTAssertFalse(RGBDImageCodec.isLikelyRGBDFilename(URL(fileURLWithPath: "/tmp/photo.heic")))

        // 左=カラー、右=単一勾配深度 の RGBD 画像を合成して分離テスト
        let w = 64
        let h = 32
        guard let colorImg = makeSolidColorCGImage(width: w, height: h, r: 220, g: 80, b: 40),
              let depthData = RGBDImageCodec.encodeDisparityTo16BitPNG(
                values: (0..<(w * h)).map { Float($0 % w) / Float(w - 1) },
                width: w,
                height: h
              ),
              let depthSrc = CGImageSourceCreateWithData(depthData as CFData, nil),
              let depthImg = CGImageSourceCreateImageAtIndex(depthSrc, 0, nil),
              let combinedPNG = RGBDImageCodec.composeRGBDSideBySidePNG(colorImage: colorImg, depthImage: depthImg) else {
            return XCTFail("Failed to synthesize RGBD PNG")
        }

        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("test_sample_rgbd.png")
        try combinedPNG.write(to: tmpURL)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        guard let split = RGBDImageCodec.autoSplitRGBDFileIfApplicable(url: tmpURL) else {
            return XCTFail("Expected autoSplitRGBDFileIfApplicable to detect and split _rgbd.png")
        }
        XCTAssertEqual(split.width, w)
        XCTAssertEqual(split.height, h)
        XCTAssertEqual(split.colorImage.width, w)
        XCTAssertEqual(split.disparityValues.count, w * h)
        XCTAssertLessThan(split.disparityValues[0], 0.05)
        XCTAssertGreaterThan(split.disparityValues[w - 1], 0.95)

        // 右側にも色がある通常のステレオ SBS はファイル名に _rgbd があっても拒否されるべき
        guard let stereoSBS = RGBDImageCodec.composeRGBDSideBySidePNG(colorImage: colorImg, depthImage: colorImg) else {
            return XCTFail("Failed to synthesize color SBS PNG")
        }
        let fakeURL = FileManager.default.temporaryDirectory.appendingPathComponent("false_positive_rgbd.png")
        try stereoSBS.write(to: fakeURL)
        defer { try? FileManager.default.removeItem(at: fakeURL) }
        XCTAssertNil(RGBDImageCodec.autoSplitRGBDFileIfApplicable(url: fakeURL))
    }

    func testTemporaryRGBDImportProducesCleanFilenameAnd16BitDepth() throws {
        let w = 32
        let h = 16
        guard let colorImg = makeSolidColorCGImage(width: w, height: h, r: 40, g: 180, b: 210),
              let depthData = RGBDImageCodec.encodeDisparityTo16BitPNG(
                values: [Float](repeating: 0.75, count: w * h),
                width: w,
                height: h
              ),
              let depthSrc = CGImageSourceCreateWithData(depthData as CFData, nil),
              let depthImg = CGImageSourceCreateImageAtIndex(depthSrc, 0, nil),
              let combinedPNG = RGBDImageCodec.composeRGBDSideBySidePNG(colorImage: colorImg, depthImage: depthImg) else {
            return XCTFail("Failed to synthesize temporary RGBD PNG")
        }

        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("mountain_vista_rgbd.png")
        try combinedPNG.write(to: tmpURL)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        guard let prepared = RGBDImageCodec.prepareTemporaryRGBDImportIfApplicable(url: tmpURL) else {
            return XCTFail("Expected prepareTemporaryRGBDImportIfApplicable to succeed")
        }
        defer { try? FileManager.default.removeItem(at: prepared.colorFileURL.deletingLastPathComponent()) }

        XCTAssertEqual(prepared.colorFileURL.lastPathComponent, "mountain_vista.png")
        XCTAssertTrue(FileManager.default.fileExists(atPath: prepared.colorFileURL.path))

        guard let depthOutSrc = CGImageSourceCreateWithData(prepared.depth16BitPNG as CFData, nil),
              let depthOutImg = CGImageSourceCreateImageAtIndex(depthOutSrc, 0, nil) else {
            return XCTFail("Failed to decode output 16-bit depth PNG")
        }
        XCTAssertEqual(depthOutImg.width, w)
        XCTAssertEqual(depthOutImg.height, h)
        XCTAssertEqual(depthOutImg.bitsPerComponent, 16)
    }

    func testStudioPresetDepthSettingsBindingRoundtrip() {
        final class MockDepthSettings: StudioPresetDepthSettings {
            var stereoMode: Int = 0
            var isHalfSBS: Bool = false
            var isSwapped: Bool = false
            var depth: Double = 30
            var focus: Double = 50
            var roll: Double = 0
            var stereoPopOutRatio: Double = 0.5
            var dfwMode: Int = 0
            var dfwAmount: Double = 0.2
            var isCinemaRigMode: Bool = false
            var rigInteraxial: Double = 65
            var rigConvergenceDistance: Double = 2.5
            var rigFocalLength: Double = 35
            var stereoSafetyLimitEnabled: Bool = true
            var stereoBorderSize: Double = 0
            var stereoBorderColor: String = "#000000"
            var bgMode: Int = 0
            var backgroundColor: String = "#000000"
            var backgroundColorBottom: String = "#111111"
            var displayMode: Int = 0
            var lightingEnabled: Bool = false
            var lightAzimuth: Double = 0
            var lightElevation: Double = 45
            var lightIntensity: Double = 0.5
            var ambientIntensity: Double = 0.5
            var shadowContrast: Double = 0.5
            var restoreBlackPointEnabled: Bool = false
            var restoreBlackPoint: Double = 0
            var brightness: Double = 0
            var contrast: Double = 1.0
            var aspectFillMode: Int = 0
            var depthGamma: Double = 1.0
            var depthContrast: Double = 1.0
            var depthScale: Double = 1.0
            var invertDepth: Bool = false
            var enableEdgeProtection: Bool = true
            var edgeProtectionMode: Int = 1
            var enableAILDIInpainting: Bool = false
            var edgeSoftness: Double = 0.2
        }

        let src = MockDepthSettings()
        src.stereoMode = 4
        src.isSwapped = true
        src.depth = 77
        src.depthGamma = 1.45
        src.enableEdgeProtection = false

        let payload = src.buildDepthPresetPayload(sourceApp: "PanorStereo")
        let dst = MockDepthSettings()
        dst.applyDepthPresetPayload(payload)

        XCTAssertEqual(dst.stereoMode, 4)
        XCTAssertTrue(dst.isSwapped)
        XCTAssertEqual(dst.depth, 77)
        XCTAssertEqual(dst.depthGamma, 1.45)
        XCTAssertFalse(dst.enableEdgeProtection)
    }

    // MARK: - StudioHandoff

    func testHandoffURLParsingAndConventionConversion() throws {
        let uuid = UUID().uuidString
        guard let splatURL = StudioHandoffManager.handoffURL(for: .splatstereo, id: uuid) else {
            return XCTFail("Failed to construct handoff URL")
        }
        XCTAssertEqual(splatURL.scheme, "splatstereo")
        XCTAssertEqual(StudioHandoffManager.parseHandoffID(from: splatURL), uuid)
        XCTAssertNil(StudioHandoffManager.parseHandoffID(from: URL(string: "splatstereo://handoff?id=../escape")!))

        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("StudioHandoffTests-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        let w = 16
        let h = 16
        guard let colorImg = makeSolidColorCGImage(width: w, height: h, r: 245, g: 166, b: 35) else {
            return XCTFail("Failed to make test CGImage")
        }
        let sourceDisparity: [Float] = (0..<(w * h)).map { $0 == 0 ? 0.9 : 0.1 }

        let written = try StudioHandoffManager.writePackage(
            sourceApp: "ViewStereo",
            sourceTitle: "Enami_Geisha",
            colorImage: colorImg,
            depthValues: sourceDisparity,
            depthConvention: .disparityNearHigh,
            zeroDisparityPlane: 0.42,
            includeRGBDSideBySide: true,
            metadata: ["era": "1890s"],
            stagingRootURL: tmpRoot
        )

        // DepthStereo 規約（depth_near_low）として読み込むと自動的に 1.0 - v に反転変換される
        let loadedForDepth = try StudioHandoffManager.readPackage(
            id: written.id,
            targetConvention: .depthNearLow,
            stagingRootURL: tmpRoot
        )
        XCTAssertEqual(loadedForDepth.payload.sourceTitle, "Enami_Geisha")
        XCTAssertEqual(loadedForDepth.payload.zeroDisparityPlane, 0.42)
        XCTAssertEqual(loadedForDepth.depthConvention, .depthNearLow)
        XCTAssertNotNil(loadedForDepth.rgbdImageURL)
        XCTAssertEqual(loadedForDepth.depthValues?.first ?? -1, 0.1, accuracy: 0.01)
        XCTAssertEqual(loadedForDepth.depthValues?.last ?? -1, 0.9, accuracy: 0.01)

        // 24時間経過した古いフォルダの自動クリーンアップテスト
        let expiredDir = tmpRoot.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: expiredDir, withIntermediateDirectories: true)
        let oldDate = Date(timeIntervalSinceNow: -90_000)
        try fm.setAttributes([.modificationDate: oldDate], ofItemAtPath: expiredDir.path)

        let removed = StudioHandoffManager.cleanupExpiredPackages(stagingRootURL: tmpRoot)
        XCTAssertEqual(removed, 1)
        XCTAssertFalse(fm.fileExists(atPath: expiredDir.path))
        XCTAssertTrue(fm.fileExists(atPath: written.directoryURL.path))
    }

    // MARK: - StudioSidecarStore

    func testHybridSidecarSaveLoadAndReadOnlyFallback() throws {
        struct SampleSidecar: Codable, Equatable {
            let version: Int
            let windowShiftX: Double
            let isSwapped: Bool
        }

        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("SidecarTests-\(UUID().uuidString)", isDirectory: true)
        let cacheDir = fm.temporaryDirectory.appendingPathComponent("SidecarCache-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: tmpDir)
            try? fm.removeItem(at: cacheDir)
        }

        // 1. 書き込み可能フォルダでは隣接 `.vstereo` へ保存される
        let mediaURL = tmpDir.appendingPathComponent("card01.jpg")
        try Data([0xFF, 0xD8]).write(to: mediaURL)
        let sample = SampleSidecar(version: 1, windowShiftX: -1.5, isSwapped: true)
        let saved = try StudioSidecarStore.save(sample, for: mediaURL, cacheDirectory: cacheDir)
        XCTAssertFalse(saved.usedFallbackCache)
        XCTAssertEqual(saved.savedURL.lastPathComponent, "card01.jpg.vstereo")

        let loaded = StudioSidecarStore.load(SampleSidecar.self, for: mediaURL, cacheDirectory: cacheDir)
        XCTAssertEqual(loaded?.payload, sample)

        // 2. 読み取り専用フォルダ時は自動的にキャッシュフォルダへフォールバック保存される
        let roDir = tmpDir.appendingPathComponent("readonly_dir", isDirectory: true)
        try fm.createDirectory(at: roDir, withIntermediateDirectories: true)
        let roMedia = roDir.appendingPathComponent("locked.jpg")
        try Data([0xFF, 0xD8]).write(to: roMedia)
        try fm.setAttributes([.posixPermissions: 0o555], ofItemAtPath: roDir.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: roDir.path) }

        let fallbackSaved = try StudioSidecarStore.save(sample, for: roMedia, cacheDirectory: cacheDir)
        XCTAssertTrue(fallbackSaved.usedFallbackCache)
        let fallbackLoaded = StudioSidecarStore.load(SampleSidecar.self, for: roMedia, cacheDirectory: cacheDir)
        XCTAssertEqual(fallbackLoaded?.payload, sample)
    }

    private func makeSolidColorCGImage(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) -> CGImage? {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            bytes[i * 4 + 0] = r
            bytes[i * 4 + 1] = g
            bytes[i * 4 + 2] = b
            bytes[i * 4 + 3] = 255
        }
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs, bitmapInfo: bitmapInfo) else {
            return nil
        }
        return ctx.makeImage()
    }

    // MARK: - SpatialDeliveryService

    @MainActor
    func testMakeTemporaryDeliveryURLSanitizesFilenameAndCreatesDirectory() throws {
        let url = try SpatialDeliveryService.makeTemporaryDeliveryURL(filename: "foo/bar:baz", ext: ".heic")
        XCTAssertEqual(url.lastPathComponent, "foo_bar_baz.heic")
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.deletingLastPathComponent().path))
        try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
    }

    @MainActor
    func testSpatialDeliverySavesAndCleansTemporaryFile() async throws {
        let tempURL = try SpatialDeliveryService.makeTemporaryDeliveryURL(filename: "spatial_test", ext: "heic")
        try Data([0x01, 0x02, 0x03]).write(to: tempURL)

        let backend = MockPhotoLibraryBackend(status: .authorized, shouldThrow: false)
        let service = SpatialDeliveryService(photoBackend: backend)
        let item = SpatialDeliveryItem(url: tempURL, kind: .spatialPhoto, isTemporaryFile: true)

        try await service.saveToPhotoLibrary(item)
        XCTAssertEqual(backend.savedCount, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: tempURL.path), "Temporary file must be deleted after delivery")
    }

    @MainActor
    func testSpatialDeliveryDeniedThrowsAndCleansTemporaryFile() async throws {
        let tempURL = try SpatialDeliveryService.makeTemporaryDeliveryURL(filename: "spatial_denied", ext: "heic")
        try Data([0x01, 0x02]).write(to: tempURL)

        let backend = MockPhotoLibraryBackend(status: .denied, shouldThrow: false)
        let service = SpatialDeliveryService(photoBackend: backend)
        let item = SpatialDeliveryItem(url: tempURL, kind: .spatialPhoto, isTemporaryFile: true)

        do {
            try await service.saveToPhotoLibrary(item)
            XCTFail("Expected photoLibraryPermissionDenied")
        } catch let error as SpatialDeliveryError {
            XCTAssertEqual(error, .photoLibraryPermissionDenied)
        }
        XCTAssertEqual(backend.savedCount, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: tempURL.path), "Temporary file must be cleaned up on error")
    }

    func testEvaluateParallaxBudgetZones() {
        let comfort = StereoErgonomics.evaluateParallaxBudget(nearPercent: -0.5, farPercent: 2.0)
        XCTAssertEqual(comfort.zone, .comfortable)
        XCTAssertEqual(comfort.totalRangePercent, 2.5, accuracy: 0.0001)
        XCTAssertFalse(comfort.isNearExcessive)
        XCTAssertFalse(comfort.isFarExcessive)

        let boundaryComfort = StereoErgonomics.evaluateParallaxBudget(nearPercent: -1.0, farPercent: 2.5)
        XCTAssertEqual(boundaryComfort.zone, .comfortable)
        XCTAssertEqual(boundaryComfort.totalRangePercent, 3.5, accuracy: 0.0001)

        let moderateNear = StereoErgonomics.evaluateParallaxBudget(nearPercent: -1.4, farPercent: 1.5)
        XCTAssertEqual(moderateNear.zone, .moderate)

        let moderateViolation = StereoErgonomics.evaluateParallaxBudget(nearPercent: -0.2, farPercent: 1.8, hasWindowViolation: true)
        XCTAssertEqual(moderateViolation.zone, .moderate)
        XCTAssertTrue(moderateViolation.hasWindowViolation)

        let excessiveFar = StereoErgonomics.evaluateParallaxBudget(nearPercent: 0.0, farPercent: 4.5)
        XCTAssertEqual(excessiveFar.zone, .excessive)
        XCTAssertTrue(excessiveFar.isFarExcessive)

        let excessiveNear = StereoErgonomics.evaluateParallaxBudget(nearPercent: -2.4, farPercent: 1.0)
        XCTAssertEqual(excessiveNear.zone, .excessive)
        XCTAssertTrue(excessiveNear.isNearExcessive)

        let reversedOrder = StereoErgonomics.evaluateParallaxBudget(nearPercent: 2.0, farPercent: -0.5)
        XCTAssertEqual(reversedOrder.nearPercent, -0.5, accuracy: 0.0001)
        XCTAssertEqual(reversedOrder.farPercent, 2.0, accuracy: 0.0001)
    }

    func testEstimateParallaxBudgetProfiles() {
        StereoErgonomics.configure(profile: .dibr25D)
        let zero = StereoErgonomics.estimateParallaxBudget(depth: 0.0, focus: 0.0, popOutRatio: 0.0)
        XCTAssertEqual(zero.totalRangePercent, 0.0, accuracy: 0.0001)
        XCTAssertEqual(zero.zone, .comfortable)

        let comfortDibr = StereoErgonomics.estimateParallaxBudget(depth: 20.0, focus: 0.0, popOutRatio: 0.1)
        XCTAssertEqual(comfortDibr.zone, .comfortable)
        XCTAssertLessThan(comfortDibr.nearPercent, 0.0)
        XCTAssertGreaterThan(comfortDibr.farPercent, 0.0)

        StereoErgonomics.configure(profile: .gaussianSplat3D)
        let excessiveSplat = StereoErgonomics.estimateParallaxBudget(depth: 50.0, focus: 0.0, popOutRatio: 0.0)
        XCTAssertEqual(excessiveSplat.zone, .excessive)
        StereoErgonomics.configure(profile: .dibr25D)
    }

    // MARK: - StereoErgonomics (Cinema Rig & Optical Conversions)

    func testStereoErgonomicsCinemaRigAndOpticalConversions() {
        // 焦点距離 <-> 垂直FOV の可逆性
        for focal in [18.0, 35.0, 50.0, 85.0] {
            let fov = StereoErgonomics.fovDegreesFromFocalLength(focal)
            let roundtrip = StereoErgonomics.focalLengthMmFromFovDegrees(fov)
            XCTAssertEqual(roundtrip, focal, accuracy: 0.001)
        }

        // プロファイル別の depth <-> interaxialMm の可逆性
        for profile in [StereoCalibrationProfile.dibr25D, .gaussianSplat3D] {
            StereoErgonomics.configure(profile: profile)
            let interaxial = StereoErgonomics.interaxialMmFromDepth(StereoErgonomics.optimalComfortDepth)
            XCTAssertEqual(interaxial, 64.0, accuracy: 0.001)
            let back = StereoErgonomics.depthFromInteraxialMm(interaxial)
            XCTAssertEqual(back, StereoErgonomics.optimalComfortDepth, accuracy: 0.001)
        }
        StereoErgonomics.configure(profile: .dibr25D)

        // Bercovitz 最適基線長: 正常系・クランプ・近遠逆転耐性
        let normal = StereoErgonomics.calculateBercovitzInteraxial(zNear: 1.5, zFar: 8.0, focalLengthMm: 35.0)
        XCTAssertGreaterThanOrEqual(normal, 5.0)
        XCTAssertLessThanOrEqual(normal, 250.0)
        let reversed = StereoErgonomics.calculateBercovitzInteraxial(zNear: 8.0, zFar: 1.5, focalLengthMm: 35.0)
        XCTAssertEqual(reversed, normal, accuracy: 0.0001)

        // 収束距離と安全ゾーン境界
        XCTAssertEqual(StereoErgonomics.calculateConvergenceDistance(zNear: 2.0, zFar: 6.0, popOutRatio: 0.25), 3.0, accuracy: 0.0001)
        XCTAssertEqual(StereoErgonomics.evaluateSafetyZone(disparityAngleDeg: 0.80), .comfortable)
        XCTAssertEqual(StereoErgonomics.evaluateSafetyZone(disparityAngleDeg: 1.00), .moderate)
        XCTAssertEqual(StereoErgonomics.evaluateSafetyZone(disparityAngleDeg: 1.50), .excessive)
        XCTAssertEqual(StereoErgonomics.computeDiopterDelta(disparityAngleDeg: 1.0), 0.2687, accuracy: 0.0001)
    }

    // MARK: - StudioUndoHistory

    func testSnapshotUndoStackLifecycleAndMaxDepth() {
        let stack = StudioSnapshotUndoStack<Int>(maxDepth: 3)
        XCTAssertFalse(stack.canUndo)
        XCTAssertFalse(stack.canRedo)

        stack.push(1, actionName: "Step 1")
        // 重複スナップショットは isEqual により無視される
        stack.push(1, actionName: "Duplicate", isEqual: ==)
        stack.push(2, actionName: "Step 2")
        stack.push(3, actionName: "Step 3")
        stack.push(4, actionName: "Step 4") // maxDepth=3 のため Step 1 が押し出される

        XCTAssertTrue(stack.canUndo)
        XCTAssertEqual(stack.undoActionName, "Step 4")

        XCTAssertEqual(stack.undo(currentSnapshot: 5), 4)
        XCTAssertTrue(stack.canRedo)
        XCTAssertEqual(stack.redoActionName, "Step 4")

        XCTAssertEqual(stack.undo(currentSnapshot: 4), 3)
        XCTAssertEqual(stack.undo(currentSnapshot: 3), 2)
        XCTAssertNil(stack.undo(currentSnapshot: 2)) // Step 1 は上限超過で破棄済み

        // Redo で元に戻せる
        XCTAssertEqual(stack.redo(currentSnapshot: 2), 3)
        // 新しい push で redoStack がクリアされる
        stack.push(99, actionName: "Branch")
        XCTAssertFalse(stack.canRedo)

        stack.clear()
        XCTAssertFalse(stack.canUndo)
        XCTAssertFalse(stack.canRedo)
    }

    func testStudioUndoHelperRoundtrip() {
        final class Box { var value: Int = 0 }
        let box = Box()
        let um = UndoManager()
        um.groupsByEvent = false

        um.beginUndoGrouping()
        box.value = 10
        StudioUndoHelper.registerValueChange(
            undoManager: um,
            target: box,
            actionName: "Set 10",
            oldValue: 0,
            newValue: 10
        ) { target, val in
            target.value = val
        }
        um.endUndoGrouping()

        XCTAssertTrue(um.canUndo)
        XCTAssertEqual(um.undoActionName, "Set 10")
        um.undo()
        XCTAssertEqual(box.value, 0)
        XCTAssertTrue(um.canRedo)
        um.redo()
        XCTAssertEqual(box.value, 10)
    }

    // MARK: - SpatialMediaMP4Injector

    func testSpatialMediaMP4InjectorEmbedsST3DAndSV3DAndShiftsSTCO() throws {
        // 最小限の有効な MP4 (ftyp + moov[trak/mdia/(hdlr:vide + minf/stbl/(stsd + stco))] + mdat) を構築
        func makeBox(_ type: String, payload: Data) -> Data {
            var d = Data()
            var size = UInt32(8 + payload.count).bigEndian
            Swift.withUnsafeBytes(of: &size) { d.append(contentsOf: $0) }
            d.append(contentsOf: type.utf8)
            d.append(payload)
            return d
        }
        func u32be(_ v: UInt32) -> Data {
            var be = v.bigEndian
            return Swift.withUnsafeBytes(of: &be) { Data($0) }
        }
        func readU32BE(_ data: Data, at offset: Int) -> UInt32 {
            var val: UInt32 = 0
            _ = Swift.withUnsafeMutableBytes(of: &val) { data.copyBytes(to: $0, from: offset..<(offset + 4)) }
            return UInt32(bigEndian: val)
        }

        let ftyp = makeBox("ftyp", payload: Data("isom\0\0\0\0isom".utf8))
        var hdlrPayload = Data(repeating: 0, count: 8) // ver/flags + pre_defined
        hdlrPayload.append(contentsOf: "vide".utf8)
        hdlrPayload.append(Data(repeating: 0, count: 12))
        let hdlr = makeBox("hdlr", payload: hdlrPayload)

        let sampleEntry = makeBox("avc1", payload: Data(repeating: 0, count: 16))
        var stsdPayload = Data()
        stsdPayload.append(u32be(0)) // ver/flags
        stsdPayload.append(u32be(1)) // entry_count
        stsdPayload.append(sampleEntry)
        let stsd = makeBox("stsd", payload: stsdPayload)

        let initialChunkOffset: UInt32 = 512
        var stcoPayload = Data()
        stcoPayload.append(u32be(0)) // ver/flags
        stcoPayload.append(u32be(1)) // entry_count
        stcoPayload.append(u32be(initialChunkOffset))
        let stco = makeBox("stco", payload: stcoPayload)

        let stbl = makeBox("stbl", payload: stsd + stco)
        let minf = makeBox("minf", payload: stbl)
        let mdia = makeBox("mdia", payload: hdlr + minf)
        let trak = makeBox("trak", payload: mdia)
        let moov = makeBox("moov", payload: trak)
        let mdat = makeBox("mdat", payload: Data([0xDE, 0xAD, 0xBE, 0xEF]))

        let originalMP4 = ftyp + moov + mdat
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("test_spatial_\(UUID().uuidString).mp4")
        try originalMP4.write(to: tmpURL)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let ok = SpatialMediaMP4Injector.inject(into: tmpURL, stereoMode: .leftRight, isHalfSphere: true)
        XCTAssertTrue(ok)

        let updated = try Data(contentsOf: tmpURL)
        let delta = updated.count - originalMP4.count
        XCTAssertGreaterThan(delta, 0)

        // st3d ボックスと stereoMode == 2 (leftRight) が含まれること
        let st3dMarker = Data("st3d".utf8)
        guard let st3dRange = updated.range(of: st3dMarker) else {
            return XCTFail("st3d box not found in injected MP4")
        }
        XCTAssertEqual(updated[st3dRange.upperBound + 4], SpatialMediaMP4Injector.StereoMode.leftRight.rawValue)

        // sv3d / equi ボックスが含まれ、isHalfSphere=true により bounds_left/right == 0x4000_0000 であること
        XCTAssertNotNil(updated.range(of: Data("sv3d".utf8)))
        guard let equiRange = updated.range(of: Data("equi".utf8)) else {
            return XCTFail("equi box not found in injected MP4")
        }
        let boundsLeft = readU32BE(updated, at: equiRange.upperBound + 12)
        let boundsRight = readU32BE(updated, at: equiRange.upperBound + 16)
        XCTAssertEqual(boundsLeft, 0x4000_0000)
        XCTAssertEqual(boundsRight, 0x4000_0000)

        // moov が mdat より前にあるため、stco のチャンクオフセットが delta 分シフトされていること
        guard let stcoRange = updated.range(of: Data("stco".utf8)) else {
            return XCTFail("stco box not found in injected MP4")
        }
        let shiftedOffset = readU32BE(updated, at: stcoRange.upperBound + 8)
        XCTAssertEqual(shiftedOffset, initialChunkOffset + UInt32(delta))

        // 無効なファイルに対しては false を返すこと
        let invalidURL = FileManager.default.temporaryDirectory.appendingPathComponent("invalid_\(UUID().uuidString).mp4")
        try Data("not an mp4".utf8).write(to: invalidURL)
        defer { try? FileManager.default.removeItem(at: invalidURL) }
        XCTAssertFalse(SpatialMediaMP4Injector.inject(into: invalidURL, stereoMode: .topBottom))
    }

    // MARK: - StudioStereoFrameCompositor

    func testStudioStereoFrameCompositorSBSAndLRRL() {
        let w = 4
        let h = 2
        let left = (0..<(w * h)).flatMap { _ in [UInt8(200), UInt8(10), UInt8(20)] }
        let right = (0..<(w * h)).flatMap { _ in [UInt8(30), UInt8(180), UInt8(240)] }

        let fullSBS = StudioStereoFrameCompositor.combineSBS(left: left, right: right, width: w, height: h, halfWidth: false)
        XCTAssertEqual(fullSBS.width, w * 2)
        XCTAssertEqual(fullSBS.height, h)
        XCTAssertEqual(Array(fullSBS.rgb[0..<3]), [200, 10, 20])
        XCTAssertEqual(Array(fullSBS.rgb[(w * 3)..<(w * 3 + 3)]), [30, 180, 240])

        let halfSBS = StudioStereoFrameCompositor.combineSBS(left: left, right: right, width: w, height: h, halfWidth: true)
        XCTAssertEqual(halfSBS.width, w)
        XCTAssertEqual(halfSBS.height, h)
        XCTAssertEqual(halfSBS.rgb.count, w * h * 3)

        let lrrl = StudioStereoFrameCompositor.combineLRRL(left: left, right: right, width: w, height: h, borderSize: 0.0)
        XCTAssertEqual(lrrl.count, (w * 2) * (h * 2) * 3)
        // 上段左 = L, 上段右 = R, 下段左 = R, 下段右 = L
        let outW = w * 2
        XCTAssertEqual(Array(lrrl[0..<3]), [200, 10, 20])
        XCTAssertEqual(Array(lrrl[(w * 3)..<(w * 3 + 3)]), [30, 180, 240])
        let botLeft = h * outW * 3
        XCTAssertEqual(Array(lrrl[botLeft..<(botLeft + 3)]), [30, 180, 240])
        XCTAssertEqual(Array(lrrl[(botLeft + w * 3)..<(botLeft + w * 3 + 3)]), [200, 10, 20])

        // ボーダー描画時は外周ピクセルが指定色になること
        let bordered = StudioStereoFrameCompositor.combineLRRL(left: left, right: right, width: w, height: h, borderSize: 2.0, borderColorHex: "#112233")
        XCTAssertEqual(Array(bordered[0..<3]), [0x11, 0x22, 0x33])
    }

    func testStudioStereoFrameCompositorAnaglyphPolarizedAndDepthGrayscale() {
        let w = 2
        let h = 2
        let left: [UInt8] = [
            200, 100, 50,  200, 100, 50,
            200, 100, 50,  200, 100, 50
        ]
        let right: [UInt8] = [
            10, 160, 220,  10, 160, 220,
            10, 160, 220,  10, 160, 220
        ]

        // Color Anaglyph: R=left.R, G=right.G, B=right.B
        let colorAna = StudioStereoFrameCompositor.makeAnaglyph(left: left, right: right, width: w, height: h, mode: .color)
        XCTAssertEqual(Array(colorAna[0..<3]), [200, 160, 220])

        // Gray Anaglyph: R=lum(L), G=B=lum(R)
        let grayAna = StudioStereoFrameCompositor.makeAnaglyph(left: left, right: right, width: w, height: h, mode: .gray)
        XCTAssertEqual(grayAna[1], grayAna[2])
        XCTAssertNotEqual(grayAna[0], grayAna[1])

        // Dubois Anaglyph: 有効なバイト数で生成されること
        let duboisAna = StudioStereoFrameCompositor.makeAnaglyph(left: left, right: right, width: w, height: h, mode: .dubois)
        XCTAssertEqual(duboisAna.count, w * h * 3)

        // Polarized: 偶数行=左目, 奇数行=右目
        let polarized = StudioStereoFrameCompositor.makePolarized(left: left, right: right, width: w, height: h)
        XCTAssertEqual(Array(polarized[0..<3]), [200, 100, 50])
        XCTAssertEqual(Array(polarized[(w * 3)..<(w * 3 + 3)]), [10, 160, 220])

        // Depth Grayscale: 0.0 -> 0, 1.0 -> 255
        let depth = StudioStereoFrameCompositor.makeDepthGrayscaleRGB(
            disparityMap: [0.0, 1.0, 0.5, 0.0],
            depthW: 2,
            depthH: 2,
            targetW: 2,
            targetH: 2
        )
        XCTAssertEqual(depth.count, 12)
        XCTAssertEqual(depth[0], depth[1])
        XCTAssertEqual(depth[1], depth[2])
        XCTAssertLessThan(depth[0], 10)
        XCTAssertGreaterThan(depth[3], 200)

        // 不正入力時は安全にゼロ埋め配列を返す
        let invalidDepth = StudioStereoFrameCompositor.makeDepthGrayscaleRGB(disparityMap: [], depthW: 2, depthH: 2, targetW: 2, targetH: 2)
        XCTAssertEqual(invalidDepth, [UInt8](repeating: 0, count: 12))
    }

    // MARK: - StudioDepthEngine & Brand Metadata Integrity

    func testStudioDepthEngineCatalogIntegrity() {
        let all = StudioDepthEngine.allCases
        XCTAssertEqual(all.count, 9)
        XCTAssertEqual(Set(all.map(\.rawValue)).count, all.count, "rawValue must be unique")
        XCTAssertNil(StudioDepthEngine(rawValue: 6), "rawValue 6 must remain reserved")

        for engine in all {
            XCTAssertFalse(engine.shortLabel.isEmpty)
            XCTAssertFalse(engine.displayName.isEmpty)
            XCTAssertFalse(engine.displayNameEN.isEmpty)
            XCTAssertFalse(engine.candidateHuggingFaceRepos.isEmpty)
            XCTAssertFalse(engine.primaryPackageName.isEmpty)
            XCTAssertFalse(engine.candidateFileNames.isEmpty)
        }

        XCTAssertTrue(StudioDepthEngine.moge2ViTL.isMoGeEngine)
        XCTAssertTrue(StudioDepthEngine.moge2ViTL.prefersCPUAndGPU)
        XCTAssertTrue(StudioDepthEngine.depthPro2Large.isDepthPro2Engine)
        XCTAssertTrue(StudioDepthEngine.depthPro2Large.isAppleEngine)
        XCTAssertTrue(StudioDepthEngine.depthPro2Large.prefersCPUAndGPU)
        XCTAssertFalse(StudioDepthEngine.depthAnythingV2Small.prefersCPUAndGPU)
    }

    func testUpdateBrandConfigAndMetadataSchemaDecoding() throws {
        let brands: [StudioUpdateBrandConfig] = [.panorStereo, .depthStereo, .splatStereo, .viewStereo]
        for brand in brands {
            XCTAssertEqual(brand.updateJsonURL.scheme, "https")
            XCTAssertEqual(brand.websiteURL.scheme, "https")
            XCTAssertFalse(brand.fallbackVersion.isEmpty)
            XCTAssertTrue(brand.defaultDMGFileName.hasSuffix(".dmg"))
        }

        // minimum_supported_version を含む正規スキーマはデコード成功
        let validJSON = """
        {
          "latest_version": "0.3.4",
          "release_date": "2026-12-10",
          "download_url": "https://viewstereo.p-media.jp/ViewStereo.dmg",
          "changelog": { "ja": "改善", "en": "Improvements" },
          "minimum_supported_version": "0.1.0"
        }
        """
        let decoded = try JSONDecoder().decode(StudioUpdateMetadata.self, from: Data(validJSON.utf8))
        XCTAssertEqual(decoded.latestVersion, "0.3.4")
        XCTAssertEqual(decoded.minimumSupportedVersion, "0.1.0")

        // minimum_supported_version 欠落時はデコード失敗すること（スキーマ契約の保証）
        let missingMinVersionJSON = """
        {
          "latest_version": "0.3.4",
          "release_date": "2026-12-10",
          "download_url": "https://viewstereo.p-media.jp/ViewStereo.dmg",
          "changelog": { "ja": "改善" }
        }
        """
        XCTAssertThrowsError(try JSONDecoder().decode(StudioUpdateMetadata.self, from: Data(missingMinVersionJSON.utf8)))
    }
}

private final class MockPhotoLibraryBackend: PhotoLibraryDeliveryBackend, @unchecked Sendable {
    let status: PHAuthorizationStatus
    let shouldThrow: Bool
    private(set) var savedCount = 0

    init(status: PHAuthorizationStatus, shouldThrow: Bool) {
        self.status = status
        self.shouldThrow = shouldThrow
    }

    func requestAddOnlyAuthorization() async -> PHAuthorizationStatus {
        status
    }

    func addAsset(at fileURL: URL, resourceType: PHAssetResourceType) async throws {
        if shouldThrow {
            throw SpatialDeliveryError.photoLibrarySaveFailed("Mock failure")
        }
        savedCount += 1
    }
}

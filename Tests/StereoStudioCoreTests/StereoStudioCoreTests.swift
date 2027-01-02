import XCTest
import Combine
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
        XCTAssertEqual(all.count, 10)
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
        XCTAssertEqual(StudioDepthEngine.depthPro2Huge.rawValue, 10)
        XCTAssertTrue(StudioDepthEngine.depthPro2Huge.isDepthPro2Engine)
        XCTAssertTrue(StudioDepthEngine.depthPro2Huge.isAppleEngine)
        XCTAssertTrue(StudioDepthEngine.depthPro2Huge.prefersCPUAndGPU)
        XCTAssertEqual(StudioDepthEngine.depthPro2Huge.primaryPackageName, "depthpro2-h_w4.mlpackage")
        XCTAssertNil(StudioDepthPro2Resolution.standard480p.coreMLFunctionName)
        XCTAssertEqual(StudioDepthPro2Resolution.high720p.coreMLFunctionName, "res_1280x720")
        XCTAssertFalse(StudioDepthEngine.depthAnythingV2Small.prefersCPUAndGPU)
    }

    func testUpdateBrandConfigAndMetadataSchemaDecoding() throws {
        let brands: [StudioUpdateBrandConfig] = [.panorStereo, .depthStereo, .splatStereo, .viewStereo, .twoDToStereo]
        for brand in brands {
            XCTAssertEqual(brand.updateJsonURL.scheme, "https")
            XCTAssertEqual(brand.updateJsonURL.lastPathComponent, "update-macos27.json")
            XCTAssertEqual(brand.websiteURL.scheme, "https")
            XCTAssertFalse(brand.fallbackVersion.isEmpty)
            XCTAssertTrue(brand.defaultDMGFileName.hasSuffix("-macOS27.dmg"))
        }
        XCTAssertEqual(StudioUpdateBrandConfig.panorStereo.bundleIdentifier, "com.okano.PanorStereo")
        XCTAssertEqual(StudioUpdateBrandConfig.depthStereo.bundleIdentifier, "com.okano.DepthStereo")
        XCTAssertEqual(StudioUpdateBrandConfig.splatStereo.bundleIdentifier, "com.okano.SplatStereo")
        XCTAssertEqual(StudioUpdateBrandConfig.viewStereo.bundleIdentifier, "jp.p-media.ViewStereo")
        XCTAssertEqual(StudioUpdateBrandConfig.twoDToStereo.bundleIdentifier, "jp.p-media.2DtoStereo")

        // minimum_supported_version を含み minimum_macos_version 省略の後方互換スキーマはデコード成功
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
        XCTAssertNil(decoded.minimumMacOSVersion)

        // minimum_macos_version 指定ありのスキーマもデコード成功
        let withMinOSJSON = """
        {
          "latest_version": "0.8.0",
          "release_date": "2027-01-10",
          "download_url": "https://viewstereo.p-media.jp/ViewStereo.dmg",
          "changelog": { "ja": "macOS 27対応", "en": "macOS 27 support" },
          "minimum_supported_version": "0.1.0",
          "minimum_macos_version": "27.0"
        }
        """
        let decodedWithMinOS = try JSONDecoder().decode(StudioUpdateMetadata.self, from: Data(withMinOSJSON.utf8))
        XCTAssertEqual(decodedWithMinOS.latestVersion, "0.8.0")
        XCTAssertEqual(decodedWithMinOS.minimumMacOSVersion, "27.0")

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

    // MARK: - DIBR Occlusion & Ghosting Regression Tests

    func testDIBRForwardZBufferEliminatesGhostingAndFillsOcclusionWithBackgroundGPUAndCPU() {
        XCTAssertTrue(StudioMetalDIBR.shared.isAvailable, "Metal DIBR pipeline must compile and be available on macOS")

        // GPU 経路 (320x240 = 76,800 >= 65,536) と CPU 経路 (160x80 = 12,800 < 65,536) の両方を検証
        let configs: [(w: Int, h: Int, depthDiv: Int, label: String)] = [
            (320, 240, 1, "GPU-FullResDepth"),
            (320, 240, 4, "GPU-LowResDepth"),
            (160, 80, 1, "CPU-FullResDepth"),
            (160, 80, 4, "CPU-LowResDepth")
        ]

        for cfg in configs {
            let w = cfg.w
            let h = cfg.h
            let depthW = w / cfg.depthDiv
            let depthH = h / cfg.depthDiv

            // 青背景 (30, 120, 220, d=0.0) の中央に赤い前景柱 (230, 30, 30, d=1.0)
            let fgStart = Int(Double(w) * 0.40)
            let fgEnd = Int(Double(w) * 0.60)
            var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
            for y in 0..<h {
                for x in 0..<w {
                    let idx = (y * w + x) * 3
                    let isFG = x >= fgStart && x < fgEnd && y >= h / 6 && y < (h * 5) / 6
                    if isFG {
                        baseRGB[idx] = 230; baseRGB[idx + 1] = 30; baseRGB[idx + 2] = 30
                    } else {
                        baseRGB[idx] = 30; baseRGB[idx + 1] = 120; baseRGB[idx + 2] = 220
                    }
                }
            }

            var disp = [Float](repeating: 0.0, count: depthW * depthH)
            for y in 0..<depthH {
                let imgY = Int((Float(y) + 0.5) * Float(h) / Float(depthH))
                for x in 0..<depthW {
                    let imgX = Int((Float(x) + 0.5) * Float(w) / Float(depthW))
                    let isFG = imgX >= fgStart && imgX < fgEnd && imgY >= h / 6 && imgY < (h * 5) / 6
                    disp[y * depthW + x] = isFG ? 1.0 : 0.0
                }
            }

            // targetDisparityPercent = 6.0%, focusRatio = 0.5 → halfBaseline = w * 0.03
            // 前景 (d=1.0) は左目で +w*0.015、右目で -w*0.015 シフト
            // 背景 (d=0.0) は左目で -w*0.015、右目で +w*0.015 シフト
            let (leftRGB, rightRGB) = StudioVideoDepthSynthesizer.shared.synthesizeStereoPair(
                baseRGB: baseRGB,
                width: w,
                height: h,
                disparityMap: disp,
                depthW: depthW,
                depthH: depthH,
                targetDisparityPercent: 6.0,
                depthGamma: 1.0,
                depthContrast: 0.0,
                focusRatio: 0.5,
                useLaMaCleanPlate: false,
                autoCropBorders: false
            )

            let shiftPx = Int((Double(w) * 0.015).rounded())
            let midY = h / 2

            // 1. 左目のオクルージョン領域（元前景の左端付近: fgStart ..< fgStart + shiftPx - 2）は
            //    完全に青背景で埋まっており、赤い前景ゴースト（分身）が出ていないこと
            for x in (fgStart - shiftPx + 2)..<(fgStart + shiftPx - 2) {
                let idx = (midY * w + x) * 3
                let r = leftRGB[idx]
                let b = leftRGB[idx + 2]
                XCTAssertLessThan(r, 80, "[\(cfg.label)] Left eye occlusion at x=\(x) leaked foreground red (\(r))")
                XCTAssertGreaterThan(b, 160, "[\(cfg.label)] Left eye occlusion at x=\(x) missing background blue (\(b))")
            }

            // 2. 左目の前景移動先（fgEnd ..< fgEnd + shiftPx - 2）が背景に削られず赤前景で覆われていること
            for x in (fgStart + shiftPx + 2)..<(fgEnd + shiftPx - 2) {
                let idx = (midY * w + x) * 3
                let r = leftRGB[idx]
                let b = leftRGB[idx + 2]
                XCTAssertGreaterThan(r, 180, "[\(cfg.label)] Left eye foreground at x=\(x) was clipped (r=\(r))")
                XCTAssertLessThan(b, 80, "[\(cfg.label)] Left eye foreground at x=\(x) contaminated by blue (b=\(b))")
            }

            // 3. 右目のオクルージョン領域（元前景の右端付近: fgEnd - shiftPx + 2 ..< fgEnd + shiftPx - 2）は
            //    完全に青背景で埋まっており、赤い前景ゴーストが出ていないこと
            for x in (fgEnd - shiftPx + 2)..<(fgEnd + shiftPx - 2) {
                let idx = (midY * w + x) * 3
                let r = rightRGB[idx]
                let b = rightRGB[idx + 2]
                XCTAssertLessThan(r, 80, "[\(cfg.label)] Right eye occlusion at x=\(x) leaked foreground red (\(r))")
                XCTAssertGreaterThan(b, 160, "[\(cfg.label)] Right eye occlusion at x=\(x) missing background blue (\(b))")
            }

            // 4. 右目の前景移動先（fgStart - shiftPx + 2 ..< fgEnd - shiftPx - 2）が赤前景で覆われていること
            for x in (fgStart - shiftPx + 2)..<(fgEnd - shiftPx - 2) {
                let idx = (midY * w + x) * 3
                let r = rightRGB[idx]
                let b = rightRGB[idx + 2]
                XCTAssertGreaterThan(r, 180, "[\(cfg.label)] Right eye foreground at x=\(x) was clipped (r=\(r))")
                XCTAssertLessThan(b, 80, "[\(cfg.label)] Right eye foreground at x=\(x) contaminated by blue (b=\(b))")
            }
        }
    }

    func testDIBRAutoCropBordersEliminatesEdgeStretchArtifacts() {
        // GPU (320x240) と CPU (160x80) の両方で画面左右端の横引き伸ばし帯が自動クロップで消えることを検証
        let sizes: [(w: Int, h: Int, label: String)] = [
            (320, 240, "GPU"),
            (160, 80, "CPU")
        ]
        for sz in sizes {
            let w = sz.w
            let h = sz.h
            // 全面奥の背景 (d=0.0, 青) で、最左端 2px と最右端 2px だけ赤マーカーを配置
            var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
            for y in 0..<h {
                for x in 0..<w {
                    let idx = (y * w + x) * 3
                    if x < 2 || x >= w - 2 {
                        baseRGB[idx] = 240; baseRGB[idx + 1] = 20; baseRGB[idx + 2] = 20
                    } else {
                        baseRGB[idx] = 30; baseRGB[idx + 1] = 120; baseRGB[idx + 2] = 220
                    }
                }
            }
            let disp = [Float](repeating: 0.0, count: w * h)

            let (leftRGB, rightRGB) = StudioVideoDepthSynthesizer.shared.synthesizeStereoPair(
                baseRGB: baseRGB,
                width: w,
                height: h,
                disparityMap: disp,
                depthW: w,
                depthH: h,
                targetDisparityPercent: 4.0,
                depthGamma: 1.0,
                depthContrast: 0.0,
                focusRatio: 0.75,
                useLaMaCleanPlate: false,
                autoCropBorders: true
            )

            let midY = h / 2
            // 自動エッジクロップ有効時は、左目の右端にも右目の左端にも赤マーカーの引き伸ばし帯が残らないこと
            for x in [0, 1, w - 2, w - 1] {
                let idx = (midY * w + x) * 3
                XCTAssertLessThan(leftRGB[idx], 80, "[\(sz.label)] Left eye edge x=\(x) still has border stretch red=\(leftRGB[idx])")
                XCTAssertGreaterThan(leftRGB[idx + 2], 160, "[\(sz.label)] Left eye edge x=\(x) missing blue=\(leftRGB[idx + 2])")
                XCTAssertLessThan(rightRGB[idx], 80, "[\(sz.label)] Right eye edge x=\(x) still has border stretch red=\(rightRGB[idx])")
                XCTAssertGreaterThan(rightRGB[idx + 2], 160, "[\(sz.label)] Right eye edge x=\(x) missing blue=\(rightRGB[idx + 2])")
            }
        }
    }

    func testCleanPlateGeneratorDepthConventionsAndFallback() {
        let w = 240
        let h = 120
        let fgStart = 90
        let fgEnd = 150

        var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
        var dispNearIsOne = [Float](repeating: 0.1, count: w * h)
        var depthNearIsZero = [Float](repeating: 0.9, count: w * h)

        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let isFG = (x >= fgStart && x < fgEnd && y >= 20 && y < h - 20)
                if isFG {
                    baseRGB[idx * 3] = 230; baseRGB[idx * 3 + 1] = 30; baseRGB[idx * 3 + 2] = 30
                    dispNearIsOne[idx] = 0.9
                    depthNearIsZero[idx] = 0.1
                } else {
                    baseRGB[idx * 3] = 30; baseRGB[idx * 3 + 1] = 120; baseRGB[idx * 3 + 2] = 220
                    dispNearIsOne[idx] = 0.1
                    depthNearIsZero[idx] = 0.9
                }
            }
        }

        StudioCleanPlateGenerator.clearCache()

        // 1. .nearIsOne (ViewStereo 規約: 0.0=奥, 1.0=手前)
        let resNearOne = StudioCleanPlateGenerator.generate(
            baseRGB: baseRGB,
            width: w,
            height: h,
            depthMap: dispNearIsOne,
            depthW: w,
            depthH: h,
            options: StudioCleanPlateOptions(useLaMa: false, depthConvention: .nearIsOne)
        )
        XCTAssertFalse(resNearOne.usedLaMa)
        let midIdx = (resNearOne.height / 2) * resNearOne.width + (resNearOne.width / 2)
        XCTAssertEqual(resNearOne.foregroundMask[midIdx], 255)
        XCTAssertEqual(resNearOne.holeMask[midIdx], 255)
        XCTAssertLessThan(resNearOne.backgroundDepth[midIdx], 0.25, ".nearIsOne では背景深度が前景(0.9)より奥側(小さい値)になること")
        XCTAssertLessThan(resNearOne.backgroundRGB[midIdx * 3], 80)
        XCTAssertGreaterThan(resNearOne.backgroundRGB[midIdx * 3 + 2], 160)

        // 2. .nearIsZero (DepthStereo / PanorStereo 規約: 0.0=手前, 1.0=奥)
        let resNearZero = StudioCleanPlateGenerator.generate(
            baseRGB: baseRGB,
            width: w,
            height: h,
            depthMap: depthNearIsZero,
            depthW: w,
            depthH: h,
            options: StudioCleanPlateOptions(useLaMa: false, depthConvention: .nearIsZero)
        )
        XCTAssertFalse(resNearZero.usedLaMa)
        XCTAssertEqual(resNearZero.foregroundMask[midIdx], 255)
        XCTAssertEqual(resNearZero.holeMask[midIdx], 255)
        XCTAssertGreaterThan(resNearZero.backgroundDepth[midIdx], 0.75, ".nearIsZero では背景深度が前景(0.1)より奥側(大きい値)になること")
        XCTAssertLessThan(resNearZero.backgroundRGB[midIdx * 3], 80)
        XCTAssertGreaterThan(resNearZero.backgroundRGB[midIdx * 3 + 2], 160)

        // 3. 作業解像度上限チェック（大きな入力でも不要な 4K 配列確保を避けて長辺 512px 以下に収まること）
        let bigW = 960, bigH = 540
        let bigRGB = [UInt8](repeating: 100, count: bigW * bigH * 3)
        let bigDepth = [Float](repeating: 0.8, count: bigW * bigH)
        let bigRes = StudioCleanPlateGenerator.generate(
            baseRGB: bigRGB,
            width: bigW,
            height: bigH,
            depthMap: bigDepth,
            depthW: bigW,
            depthH: bigH,
            options: StudioCleanPlateOptions(useLaMa: false, depthConvention: .nearIsZero)
        )
        XCTAssertLessThanOrEqual(max(bigRes.width, bigRes.height), 512)
    }

    func testCleanPlateGeneratorEquirectangularSeamContinuity() {
        // 2:1 Equirectangular 画像の経度 ±180° 境界（左端 x<24 と右端 x>=232）を跨ぐ前景オブジェクトを検証
        let w = 256
        let h = 128
        var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
        var depthNearIsZero = [Float](repeating: 0.9, count: w * h)

        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let wrapsSeamFG = (x < 24 || x >= w - 24) && (y >= 16 && y < h - 16)
                if wrapsSeamFG {
                    // 経度 ±180° を跨ぐ赤い前景柱 (手前 = 0.1)
                    baseRGB[idx * 3] = 235; baseRGB[idx * 3 + 1] = 25; baseRGB[idx * 3 + 2] = 25
                    depthNearIsZero[idx] = 0.1
                } else {
                    // 周期連続な青緑背景 (奥 = 0.9)
                    baseRGB[idx * 3] = 35; baseRGB[idx * 3 + 1] = 130; baseRGB[idx * 3 + 2] = 215
                    depthNearIsZero[idx] = 0.9
                }
            }
        }

        StudioCleanPlateGenerator.clearCache()
        let res = StudioCleanPlateGenerator.generate(
            baseRGB: baseRGB,
            width: w,
            height: h,
            depthMap: depthNearIsZero,
            depthW: w,
            depthH: h,
            options: StudioCleanPlateOptions(
                useLaMa: false,
                depthConvention: .nearIsZero,
                isEquirectangular: true,
                preferredAppFolder: "PanorStereo"
            )
        )

        // 1. 中央 360° に正確に切り戻されていること
        XCTAssertEqual(res.width, w)
        XCTAssertEqual(res.height, h)

        let midY = h / 2
        let leftIdx = midY * w + 0
        let rightIdx = midY * w + (w - 1)

        // 2. 経度 ±180° を跨ぐ前景が両端とも漏れなく検出・除去され、背景深度（奥側 >= 0.75）で補完されていること
        XCTAssertEqual(res.foregroundMask[leftIdx], 255)
        XCTAssertEqual(res.foregroundMask[rightIdx], 255)
        XCTAssertGreaterThan(res.backgroundDepth[leftIdx], 0.75)
        XCTAssertGreaterThan(res.backgroundDepth[rightIdx], 0.75)
        XCTAssertLessThan(res.backgroundRGB[leftIdx * 3], 80)
        XCTAssertGreaterThan(res.backgroundRGB[leftIdx * 3 + 2], 160)
        XCTAssertLessThan(res.backgroundRGB[rightIdx * 3], 80)
        XCTAssertGreaterThan(res.backgroundRGB[rightIdx * 3 + 2], 160)

        // 3. 左端 (x=0) と右端 (x=w-1) の RGB・深度が連続一致し、縦の継ぎ目が出ないこと
        for c in 0..<3 {
            let diff = abs(Int(res.backgroundRGB[leftIdx * 3 + c]) - Int(res.backgroundRGB[rightIdx * 3 + c]))
            XCTAssertLessThanOrEqual(diff, 3, "Seam RGB discontinuity on channel \(c): diff=\(diff)")
        }
        XCTAssertLessThanOrEqual(abs(res.backgroundDepth[leftIdx] - res.backgroundDepth[rightIdx]), 0.02)
    }

    func testDIBRSoftEdgeColorUnmixingEliminatesHaloOnGPUAndCPU() {
        XCTAssertTrue(StudioMetalDIBR.shared.isAvailable, "Metal DIBR pipeline must be available")

        // GPU 経路 (320x240 >= 65,536) と CPU 経路 (240x120 = 28,800 < 65,536) の両方で完全パリティ検証
        let configs: [(w: Int, h: Int, label: String)] = [
            (320, 240, "GPU"),
            (240, 120, "CPU")
        ]

        for cfg in configs {
            let w = cfg.w
            let h = cfg.h
            let fgStart = Int(Double(w) * 0.35)
            let fgEnd = Int(Double(w) * 0.55)
            let halfBaseline = Double(w) * 0.04 // targetDisparityPercent = 8.0%
            let shiftF = 0.5 * halfBaseline
            let shiftPx = Int(shiftF.rounded())
            // 前景真後ろはダイレーション半径後もしっかり青背景が残り、
            // 前景右端の左目移動先 (srcBgX ≈ fgEnd - 1 + 2*shift) は確実に緑背景になる位置で分離
            let bgSplitX = fgEnd + shiftPx

            var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
            var disp = [Float](repeating: 0.0, count: w * h)

            for y in 0..<h {
                let inVert = (y >= h / 6 && y < (h * 5) / 6)
                for x in 0..<w {
                    let idx = y * w + x
                    let o = idx * 3
                    if inVert && x >= fgStart && x < fgEnd {
                        disp[idx] = 1.0
                        if x >= fgEnd - 2 {
                            // 右端境界 2px: 赤前景 (235, 25, 25) 50% ＋ 青元背景 (20, 110, 235) 50% の半透明混色フリンジ
                            baseRGB[o + 0] = 128
                            baseRGB[o + 1] = 68
                            baseRGB[o + 2] = 130
                        } else if x == fgStart {
                            // 左端境界 1px: 異色ハイライト（黄色）→ Depth-Aware サンプリング＋直交残差ガードで完全保護されるべき画素
                            baseRGB[o + 0] = 245
                            baseRGB[o + 1] = 235
                            baseRGB[o + 2] = 20
                        } else {
                            // 純粋赤前景内部
                            baseRGB[o + 0] = 235
                            baseRGB[o + 1] = 25
                            baseRGB[o + 2] = 25
                        }
                    } else if x < bgSplitX {
                        // 元背景（青）
                        baseRGB[o + 0] = 20; baseRGB[o + 1] = 110; baseRGB[o + 2] = 235
                    } else {
                        // 視差移動先の新背景（緑）
                        baseRGB[o + 0] = 20; baseRGB[o + 1] = 215; baseRGB[o + 2] = 40
                    }
                }
            }

            StudioCleanPlateGenerator.clearCache()
            let (leftNaive, _) = StudioVideoDepthSynthesizer.shared.synthesizeStereoPair(
                baseRGB: baseRGB,
                width: w,
                height: h,
                disparityMap: disp,
                depthW: w,
                depthH: h,
                targetDisparityPercent: 8.0,
                depthGamma: 1.0,
                depthContrast: 0.0,
                focusRatio: 0.5,
                useLaMaCleanPlate: false,
                autoCropBorders: false,
                highResCleanPlate: false,
                softEdgeUnmixing: false
            )
            let (leftUnmixed, _) = StudioVideoDepthSynthesizer.shared.synthesizeStereoPair(
                baseRGB: baseRGB,
                width: w,
                height: h,
                disparityMap: disp,
                depthW: w,
                depthH: h,
                targetDisparityPercent: 8.0,
                depthGamma: 1.0,
                depthContrast: 0.0,
                focusRatio: 0.5,
                useLaMaCleanPlate: false,
                autoCropBorders: false,
                highResCleanPlate: false,
                softEdgeUnmixing: true
            )

            let midY = h / 2
            let dstRightEdgeX = fgEnd - 1 + shiftPx
            let edgeOff = (midY * w + dstRightEdgeX) * 3

            // 1. 混色右端境界で、元背景の青ハローが劇的に除去され、新背景の緑が Premultiplied Alpha 合成されていること
            let naiveB = Int(leftNaive[edgeOff + 2])
            let unmixedB = Int(leftUnmixed[edgeOff + 2])
            let naiveG = Int(leftNaive[edgeOff + 1])
            let unmixedG = Int(leftUnmixed[edgeOff + 1])
            XCTAssertGreaterThan(naiveB, 100, "[\(cfg.label)] Baseline naive output should retain blue halo (got B=\(naiveB))")
            XCTAssertLessThan(unmixedB, naiveB - 45, "[\(cfg.label)] Color unmixing must significantly suppress blue halo (naiveB=\(naiveB), unmixedB=\(unmixedB))")
            XCTAssertGreaterThan(unmixedG, naiveG + 30, "[\(cfg.label)] Premultiplied Alpha must blend new green background (naiveG=\(naiveG), unmixedG=\(unmixedG))")

            // 2. 前景内部は 100% ビット完全一致で無改変であること
            let innerX = ((fgStart + fgEnd) / 2) + shiftPx
            let innerOff = (midY * w + innerX) * 3
            for c in 0..<3 {
                XCTAssertEqual(leftUnmixed[innerOff + c], leftNaive[innerOff + c], "[\(cfg.label)] Foreground interior must remain bit-identical on channel \(c)")
            }

            // 3. 左端の異色ハイライト（黄色）は Depth-Aware サンプリング＋直交残差ガードにより青汚染せず保護されること
            //    (srcX = fgStart + 0.2 等の同深度サブピクセル補間時は 0.8*235 + 0.2*25 = 193 となるため > 185 を検証)
            let dstLeftEdgeX = fgStart + shiftPx
            let leftOff = (midY * w + dstLeftEdgeX) * 3
            XCTAssertGreaterThan(leftUnmixed[leftOff + 0], 210, "[\(cfg.label)] Yellow highlight R must be protected")
            XCTAssertGreaterThan(leftUnmixed[leftOff + 1], 185, "[\(cfg.label)] Yellow highlight G must be protected")
            XCTAssertLessThan(leftUnmixed[leftOff + 2], 45, "[\(cfg.label)] Yellow highlight B must not be contaminated by blue background")
        }
    }

    func testCleanPlateHighResTileModeROISkippingSeamSmoothnessAndHugeHoleGuard() {
        // 1. タイル開始座標の均等オーバーラップ配置検証
        XCTAssertEqual(StudioCleanPlateGenerator.computeTileStarts(total: 800, tileSize: 800, overlap: 128), [0])
        XCTAssertEqual(StudioCleanPlateGenerator.computeTileStarts(total: 1400, tileSize: 800, overlap: 128), [0, 600])
        XCTAssertEqual(StudioCleanPlateGenerator.computeTileStarts(total: 1600, tileSize: 800, overlap: 128), [0, 400, 800])

        let workW = 1400
        let workH = 900
        let count = workW * workH

        // 非穴領域に高周波チェッカー模様を置き、元画素 100% 保持も同時に検証
        var workRGB = [Float](repeating: 0, count: count * 3)
        var globalBaseRGB = [UInt8](repeating: 0, count: count * 3)
        for y in 0..<workH {
            for x in 0..<workW {
                let idx = (y * workW + x) * 3
                let r = UInt8((x * 3 + y) % 256)
                let g = UInt8((x + y * 5) % 256)
                let b = UInt8((x * 7 + y * 2) % 256)
                workRGB[idx + 0] = Float(r)
                workRGB[idx + 1] = Float(g)
                workRGB[idx + 2] = Float(b)
                globalBaseRGB[idx + 0] = 50
                globalBaseRGB[idx + 1] = 180
                globalBaseRGB[idx + 2] = 90
            }
        }

        // 2. ROI スキップ検証: 左側タイルのみに穴を置いた場合、右側 2 タイルは推論されないこと
        var leftOnlyMask = [UInt8](repeating: 0, count: count)
        for y in 150..<260 {
            for x in 100..<250 {
                leftOnlyMask[y * workW + x] = 255
            }
        }
        var roiCallCount = 0
        let roiRes = StudioCleanPlateGenerator.runTiledInpainting(
            workRGB: workRGB,
            holeMask: leftOnlyMask,
            workW: workW,
            workH: workH,
            globalBaseRGB: globalBaseRGB,
            tileSize: 800,
            overlap: 128
        ) { _, _, tw, th in
            roiCallCount += 1
            var filled = [UInt8](repeating: 0, count: tw * th * 3)
            for i in 0..<(tw * th) {
                filled[i * 3 + 0] = 40; filled[i * 3 + 1] = 150; filled[i * 3 + 2] = 210
            }
            return filled
        }
        XCTAssertEqual(roiCallCount, 2, "Only the 2 left tiles containing holes should be inferred; right 2 tiles must be skipped")
        XCTAssertEqual(roiRes.activeTileCount, 2)
        XCTAssertEqual(roiRes.guardedHugeHoleTileCount, 0)

        // 非穴領域は元画素 workRGB と 100% ビット一致すること
        let nonHoleIdx = (500 * workW + 1100) * 3
        XCTAssertEqual(roiRes.rgb[nonHoleIdx + 0], UInt8(workRGB[nonHoleIdx + 0]))
        XCTAssertEqual(roiRes.rgb[nonHoleIdx + 1], UInt8(workRGB[nonHoleIdx + 1]))
        XCTAssertEqual(roiRes.rgb[nonHoleIdx + 2], UInt8(workRGB[nonHoleIdx + 2]))

        // 3. オーバーラップ帯域 (x = 600..<800) を跨ぐ水平穴でのシームレス合成検証
        var seamMask = [UInt8](repeating: 0, count: count)
        for y in 300..<420 {
            for x in 550..<850 {
                seamMask[y * workW + x] = 255
            }
        }
        let seamRes = StudioCleanPlateGenerator.runTiledInpainting(
            workRGB: workRGB,
            holeMask: seamMask,
            workW: workW,
            workH: workH,
            globalBaseRGB: globalBaseRGB,
            tileSize: 800,
            overlap: 128
        ) { _, _, tw, th in
            var filled = [UInt8](repeating: 0, count: tw * th * 3)
            for i in 0..<(tw * th) {
                filled[i * 3 + 0] = 42; filled[i * 3 + 1] = 152; filled[i * 3 + 2] = 212
            }
            return filled
        }
        let testY = 360
        for x in 551..<850 {
            let p0 = (testY * workW + (x - 1)) * 3
            let p1 = (testY * workW + x) * 3
            for c in 0..<3 {
                XCTAssertLessThanOrEqual(abs(Int(seamRes.rgb[p1 + c]) - Int(seamRes.rgb[p0 + c])), 1, "Tile overlap seam discontinuity at x=\(x), c=\(c)")
            }
        }

        // 4. 巨大穴ガード (> 75%) 検証: 穴面積 85% 超のタイルはモック破綻色ではなく Pass A グローバルへフォールバックすること
        var hugeMask = [UInt8](repeating: 0, count: count)
        for y in 0..<800 {
            for x in 0..<760 {
                hugeMask[y * workW + x] = 255
            }
        }
        let hugeRes = StudioCleanPlateGenerator.runTiledInpainting(
            workRGB: workRGB,
            holeMask: hugeMask,
            workW: workW,
            workH: workH,
            globalBaseRGB: globalBaseRGB,
            tileSize: 800,
            overlap: 128,
            maxTileHoleRatio: 0.75
        ) { _, _, tw, th in
            // 推論が走った場合に識別できる破綻マゼンタ色
            var bad = [UInt8](repeating: 0, count: tw * th * 3)
            for i in 0..<(tw * th) {
                bad[i * 3 + 0] = 255; bad[i * 3 + 1] = 0; bad[i * 3 + 2] = 255
            }
            return bad
        }
        XCTAssertGreaterThanOrEqual(hugeRes.guardedHugeHoleTileCount, 1)
        let centerHuge = (400 * workW + 300) * 3
        XCTAssertEqual(hugeRes.rgb[centerHuge + 0], 50, "Huge hole tile must fall back to Pass A globalBaseRGB R")
        XCTAssertEqual(hugeRes.rgb[centerHuge + 1], 180, "Huge hole tile must fall back to Pass A globalBaseRGB G")
        XCTAssertEqual(hugeRes.rgb[centerHuge + 2], 90, "Huge hole tile must fall back to Pass A globalBaseRGB B")

        // 5. generate(..., highResTileMode: true) で作業解像度が従来上限 (512px) を超えて 1024px へ引き上がること
        StudioCleanPlateGenerator.clearCache()
        let hiW = 1920, hiH = 1080
        let hiRGB = [UInt8](repeating: 100, count: hiW * hiH * 3)
        let hiDepth = [Float](repeating: 0.8, count: hiW * hiH)
        let hiRes = StudioCleanPlateGenerator.generate(
            baseRGB: hiRGB,
            width: hiW,
            height: hiH,
            depthMap: hiDepth,
            depthW: hiW,
            depthH: hiH,
            options: StudioCleanPlateOptions(useLaMa: false, depthConvention: .nearIsZero, highResTileMode: true)
        )
        XCTAssertEqual(max(hiRes.width, hiRes.height), 1024, "highResTileMode (Push-Pull) should elevate max work dimension to 1024px")
    }

    func testCleanPlateHighResTileModeEquirectangularSeamContinuity() {
        let w = 1280
        let h = 640
        var baseRGB = [UInt8](repeating: 0, count: w * h * 3)
        var depthNearIsZero = [Float](repeating: 0.9, count: w * h)

        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let wrapsSeamFG = (x < 96 || x >= w - 96) && (y >= 80 && y < h - 80)
                if wrapsSeamFG {
                    baseRGB[idx * 3] = 235; baseRGB[idx * 3 + 1] = 25; baseRGB[idx * 3 + 2] = 25
                    depthNearIsZero[idx] = 0.1
                } else {
                    baseRGB[idx * 3] = 35; baseRGB[idx * 3 + 1] = 130; baseRGB[idx * 3 + 2] = 215
                    depthNearIsZero[idx] = 0.9
                }
            }
        }

        StudioCleanPlateGenerator.clearCache()
        let res = StudioCleanPlateGenerator.generate(
            baseRGB: baseRGB,
            width: w,
            height: h,
            depthMap: depthNearIsZero,
            depthW: w,
            depthH: h,
            options: StudioCleanPlateOptions(
                useLaMa: false,
                depthConvention: .nearIsZero,
                isEquirectangular: true,
                highResTileMode: true,
                preferredAppFolder: "PanorStereo"
            )
        )

        XCTAssertEqual(res.width, 1024)
        XCTAssertEqual(res.height, 512)

        let midY = res.height / 2
        let leftIdx = midY * res.width + 0
        let rightIdx = midY * res.width + (res.width - 1)
        for c in 0..<3 {
            let diff = abs(Int(res.backgroundRGB[leftIdx * 3 + c]) - Int(res.backgroundRGB[rightIdx * 3 + c]))
            XCTAssertLessThanOrEqual(diff, 3, "High-res equirectangular seam RGB diff on channel \(c): \(diff)")
        }
        XCTAssertLessThanOrEqual(abs(res.backgroundDepth[leftIdx] - res.backgroundDepth[rightIdx]), 0.02)
    }

    // MARK: - Phase 1: 5-App Unified Infrastructure Tests

    func testModelLocatorIncludes2DtoStereoBidirectionalSharing() throws {
        let fm = FileManager.default
        let tmpBase = fm.temporaryDirectory.appendingPathComponent("StudioModelLocator2DS-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpBase, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpBase) }

        XCTAssertTrue(StudioModelLocator.defaultSeriesAppFolders.contains("2DtoStereo"))
        XCTAssertEqual(StudioModelLocator.defaultSeriesAppFolders.first, StudioModelLocator.sharedModelsFolderName)

        // 1. 2DtoStereo 側に配置されたモデルを他の 4 アプリすべてから自動検出できること
        let t2sDir = tmpBase.appendingPathComponent("2DtoStereo/Models", isDirectory: true)
        try fm.createDirectory(at: t2sDir, withIntermediateDirectories: true)
        let t2sModel = t2sDir.appendingPathComponent("depthpro2-s_w4.mlpackage")
        try Data([0xAA, 0xBB]).write(to: t2sModel)

        for app in ["ViewStereo", "DepthStereo", "PanorStereo", "SplatStereo"] {
            let hit = StudioModelLocator.locateExistingItem(
                relativeSubpath: "Models/depthpro2-s_w4.mlpackage",
                preferredAppFolder: app,
                overrideAppSupportBaseURL: tmpBase
            )
            XCTAssertEqual(hit?.url.path, t2sModel.path, "\(app) should locate model stored in 2DtoStereo")
            XCTAssertEqual(hit?.ownerFolder, "2DtoStereo")
        }

        // 2. 逆に ViewStereo 側に配置されたモデルを 2DtoStereo から自動検出できること
        let vsDir = tmpBase.appendingPathComponent("ViewStereo/Models", isDirectory: true)
        try fm.createDirectory(at: vsDir, withIntermediateDirectories: true)
        let vsModel = vsDir.appendingPathComponent("LaMa.mlmodelc")
        try Data([0xCC, 0xDD]).write(to: vsModel)

        let reverseHit = StudioModelLocator.locateExistingItem(
            relativeSubpath: "Models/LaMa.mlmodelc",
            preferredAppFolder: "2DtoStereo",
            overrideAppSupportBaseURL: tmpBase
        )
        XCTAssertEqual(reverseHit?.url.path, vsModel.path)
        XCTAssertEqual(reverseHit?.ownerFolder, "ViewStereo")
    }

    func testModelLocatorPrioritizesSharedFolderWithLegacyAppFallback() throws {
        let fm = FileManager.default
        let tmpBase = fm.temporaryDirectory.appendingPathComponent("StudioModelLocatorShared-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpBase, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpBase) }

        // 新規ダウンロード既定保存先が共通フォルダ <base>/StereoStudio/Models であること
        let sharedDir = StudioModelLocator.sharedModelsDirectory(
            subpath: "Models",
            createIfMissing: true,
            overrideAppSupportBaseURL: tmpBase
        )
        XCTAssertEqual(sharedDir.path, tmpBase.appendingPathComponent("StereoStudio/Models").path)
        XCTAssertTrue(fm.fileExists(atPath: sharedDir.path))
        XCTAssertEqual(
            StudioDepthEngine.defaultModelsDirectory.lastPathComponent,
            "Models"
        )
        XCTAssertEqual(
            StudioDepthEngine.defaultModelsDirectory.deletingLastPathComponent().lastPathComponent,
            "StereoStudio"
        )

        // 旧アプリ固有フォルダ（DepthStereo）にのみ存在する場合は後方互換フォールバックで検出
        let legacyDir = tmpBase.appendingPathComponent("DepthStereo/Models", isDirectory: true)
        try fm.createDirectory(at: legacyDir, withIntermediateDirectories: true)
        let legacyModel = legacyDir.appendingPathComponent("DepthAnythingV2SmallF16.mlpackage")
        try Data([1, 2]).write(to: legacyModel)

        let fallbackHit = StudioModelLocator.locateExistingItem(
            relativeSubpath: "Models/DepthAnythingV2SmallF16.mlpackage",
            preferredAppFolder: "2DtoStereo",
            overrideAppSupportBaseURL: tmpBase
        )
        XCTAssertEqual(fallbackHit?.url.path, legacyModel.path)
        XCTAssertEqual(fallbackHit?.ownerFolder, "DepthStereo")

        // 共通フォルダ StereoStudio/Models にも配置された場合、どのアプリから参照しても共通フォルダが最優先になること
        let sharedModel = sharedDir.appendingPathComponent("DepthAnythingV2SmallF16.mlpackage")
        try Data([3, 4]).write(to: sharedModel)

        for app in ["DepthStereo", "2DtoStereo", "ViewStereo", "PanorStereo", "SplatStereo"] {
            let sharedHit = StudioModelLocator.locateExistingItem(
                relativeSubpath: "Models/DepthAnythingV2SmallF16.mlpackage",
                preferredAppFolder: app,
                overrideAppSupportBaseURL: tmpBase
            )
            XCTAssertEqual(sharedHit?.url.path, sharedModel.path, "\(app) should prioritize shared StereoStudio folder")
            XCTAssertEqual(sharedHit?.ownerFolder, "StereoStudio")
        }
    }

    func testStudioAppTargetTwoDToStereoAndHandoff() {
        let target = StudioAppTarget.twoDToStereo
        XCTAssertEqual(target.rawValue, "twodtostereo")
        XCTAssertEqual(target.urlScheme, "twodtostereo")
        XCTAssertEqual(target.bundleIdentifier, "jp.p-media.2DtoStereo")
        XCTAssertEqual(target.displayName, "2DtoStereo")
        XCTAssertEqual(target.officialURL.absoluteString, "https://2dtostereo.p-media.jp/")
        XCTAssertEqual(target.preferredDepthConvention, .disparityNearHigh)

        let others = StudioAppTarget.otherApps(excluding: .twoDToStereo)
        XCTAssertEqual(others.count, 4)
        XCTAssertFalse(others.contains(.twoDToStereo))
        XCTAssertTrue(others.contains(.viewstereo))
        XCTAssertTrue(others.contains(.splatstereo))
        XCTAssertTrue(others.contains(.depthstereo))
        XCTAssertTrue(others.contains(.panorstereo))

        let uuid = UUID().uuidString
        guard let url = StudioHandoffManager.handoffURL(for: .twoDToStereo, id: uuid) else {
            return XCTFail("Failed to build handoff URL for 2DtoStereo")
        }
        XCTAssertEqual(url.scheme, "twodtostereo")
        XCTAssertEqual(StudioHandoffManager.parseHandoffID(from: url), uuid)
    }

    func testTwoDToStereoBrandAndUpdateConfig() {
        let about = AboutBrandInfo.twoDToStereo
        XCTAssertEqual(about.prefixTitle, "2Dto")
        XCTAssertEqual(about.suffixTitle, "Stereo")
        XCTAssertEqual(about.websiteURL?.absoluteString, "https://2dtostereo.p-media.jp/")

        let update = StudioUpdateBrandConfig.twoDToStereo
        XCTAssertEqual(update.appName, "2DtoStereo")
        XCTAssertEqual(update.bundleIdentifier, "jp.p-media.2DtoStereo")
        XCTAssertEqual(update.updateJsonURL.absoluteString, "https://2dtostereo.p-media.jp/update-macos27.json")
        XCTAssertEqual(update.defaultDMGFileName, "2DtoStereo-macOS27.dmg")
    }

    func testCleanPlateGeneratorReleaseCachedModelIsThreadSafe() {
        let group = DispatchGroup()
        for _ in 0..<8 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                StudioCleanPlateGenerator.releaseCachedModel()
                StudioVideoDepthSynthesizer.shared.releaseCachedModels()
                group.leave()
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 5.0), .success)
        XCTAssertFalse(StudioCleanPlateGenerator.hasCachedLaMaModel)
    }

    // MARK: - Phase 2a: StudioAuxiliaryModel & Verified Downloader Tests

    func testAuxiliaryModelCatalogAndDiscoveryAndRemoval() throws {
        let fm = FileManager.default
        let tmpBase = fm.temporaryDirectory.appendingPathComponent("StudioAuxCatalog-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpBase, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpBase) }

        // 全 3 モデル（DDColor Large / DDColor Tiny / LaMa）がカタログ定義されていること
        XCTAssertEqual(StudioAuxiliaryModel.allCases.count, 3)
        XCTAssertEqual(StudioAuxiliaryModel.ddColorLarge.primaryPackageName, "StereoColorizer.mlpackage")
        XCTAssertEqual(StudioAuxiliaryModel.ddColorTiny.primaryPackageName, "DDColor_Tiny.mlpackage")
        XCTAssertEqual(StudioAuxiliaryModel.lamaInpaint.primaryPackageName, "LaMa.mlpackage")

        if case .directZip(let url, let sha, let bytes) = StudioAuxiliaryModel.ddColorLarge.downloadSource {
            XCTAssertTrue(url.absoluteString.contains("github.com/haeckel/StereoStudio-Models/releases/download/ddcolor-large-v1"))
            XCTAssertEqual(sha.count, 64)
            XCTAssertGreaterThan(bytes, 100_000_000)
        } else {
            XCTFail("ddColorLarge must use directZip GitHub Releases source")
        }

        // 未導入時は false
        XCTAssertFalse(StudioAuxiliaryModel.ddColorLarge.isInstalled(preferredAppFolder: "2DtoStereo", overrideAppSupportBaseURL: tmpBase))

        // DepthStereo 旧フォルダの DDColor_Tiny を 2DtoStereo から共有検出できること
        let legacyTiny = tmpBase.appendingPathComponent("DepthStereo/Models/DDColor_Tiny.mlpackage", isDirectory: true)
        try fm.createDirectory(at: legacyTiny, withIntermediateDirectories: true)
        let tinyHit = StudioAuxiliaryModel.ddColorTiny.locateInstalledModel(preferredAppFolder: "2DtoStereo", overrideAppSupportBaseURL: tmpBase)
        XCTAssertEqual(tinyHit?.url.path, legacyTiny.path)
        XCTAssertEqual(tinyHit?.ownerFolder, "DepthStereo")

        // 1 クリック削除で共有/旧フォルダから安全に除去されること
        let removed = try StudioAuxiliaryModel.ddColorTiny.removeInstalledModels(preferredAppFolder: "2DtoStereo", overrideAppSupportBaseURL: tmpBase)
        XCTAssertEqual(removed.count, 1)
        XCTAssertFalse(StudioAuxiliaryModel.ddColorTiny.isInstalled(preferredAppFolder: "2DtoStereo", overrideAppSupportBaseURL: tmpBase))
    }

    func testAuxiliaryDownloaderVerifiesSHA256AndRejectsCorruptedZipCleanly() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("StudioAuxZipTest-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        // ダミーの StereoColorizer.mlpackage を作成して ditto で ZIP 化
        let srcPkg = tmpRoot.appendingPathComponent("StereoColorizer.mlpackage", isDirectory: true)
        try fm.createDirectory(at: srcPkg, withIntermediateDirectories: true)
        try Data("manifest-test".utf8).write(to: srcPkg.appendingPathComponent("Manifest.json"))

        let goodZip = tmpRoot.appendingPathComponent("good.zip")
        let dittoProc = Process()
        dittoProc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        dittoProc.arguments = ["-c", "-k", "--keepParent", srcPkg.path, goodZip.path]
        try dittoProc.run()
        dittoProc.waitUntilExit()
        XCTAssertEqual(dittoProc.terminationStatus, 0)

        let expectedSHA = try StudioAuxiliaryModelDownloader.computeSHA256(of: goodZip)
        XCTAssertEqual(expectedSHA.count, 64)

        let destRoot = tmpRoot.appendingPathComponent("StereoStudio/Models", isDirectory: true)

        // 1. SHA-256 不一致時は sha256Mismatch を投げ、ZIP を破棄し、共有フォルダを汚染しないこと
        let badZip = tmpRoot.appendingPathComponent("bad.zip")
        try fm.copyItem(at: goodZip, to: badZip)
        let wrongSHA = String(repeating: "0", count: 64)
        XCTAssertThrowsError(
            try StudioAuxiliaryModelDownloader.installVerifiedZipArchive(
                zipURL: badZip,
                expectedSHA256: wrongSHA,
                targetPackageName: "StereoColorizer.mlpackage",
                destinationRoot: destRoot,
                removeSourceZipOnFinish: true
            )
        ) { err in
            guard case StudioAuxiliaryDownloadError.sha256Mismatch(let exp, let act) = err else {
                return XCTFail("Expected sha256Mismatch, got \(err)")
            }
            XCTAssertEqual(exp, wrongSHA)
            XCTAssertEqual(act, expectedSHA)
        }
        XCTAssertFalse(fm.fileExists(atPath: badZip.path), "Corrupted temp ZIP must be deleted on mismatch")
        XCTAssertFalse(fm.fileExists(atPath: destRoot.appendingPathComponent("StereoColorizer.mlpackage").path), "Destination must remain clean on mismatch")

        // 2. 正しい SHA-256 のときは検証→展開→共有フォルダへ原子配置されること
        let installedURL = try StudioAuxiliaryModelDownloader.installVerifiedZipArchive(
            zipURL: goodZip,
            expectedSHA256: expectedSHA,
            targetPackageName: "StereoColorizer.mlpackage",
            destinationRoot: destRoot,
            removeSourceZipOnFinish: true
        )
        XCTAssertEqual(installedURL.path, destRoot.appendingPathComponent("StereoColorizer.mlpackage").path)
        XCTAssertTrue(fm.fileExists(atPath: installedURL.appendingPathComponent("Manifest.json").path))
        XCTAssertFalse(fm.fileExists(atPath: goodZip.path), "Temp ZIP must be cleaned up after install")
    }

    func testStudioDocumentationSupportLanguageAndManualURLs() throws {
        // 1. 優先UI言語判定（en-JP のような英語UI＋日本地域でも正しく false になること）
        XCTAssertTrue(StudioDocumentationSupport.prefersJapanese(preferredLanguages: ["ja-JP", "en-US"]))
        XCTAssertTrue(StudioDocumentationSupport.prefersJapanese(preferredLanguages: ["ja"]))
        XCTAssertFalse(StudioDocumentationSupport.prefersJapanese(preferredLanguages: ["en-JP", "ja-JP"]))
        XCTAssertFalse(StudioDocumentationSupport.prefersJapanese(preferredLanguages: ["en-US"]))
        XCTAssertTrue(StudioDocumentationSupport.prefersJapanese(preferredLanguages: []))

        // 2. 全5アプリ × 日英（10通り）の公式オンラインマニュアルURL解決
        let cases: [(String, String)] = [
            ("ViewStereo", "viewstereo"),
            ("2DtoStereo", "2dtostereo"),
            ("TwoDToStereo", "2dtostereo"),
            ("SplatStereo", "splatstereo"),
            ("DepthStereo", "depthstereo"),
            ("PanorStereo", "panorstereo")
        ]
        for (appName, subdomain) in cases {
            XCTAssertEqual(
                StudioDocumentationSupport.onlineManualURL(forAppName: appName, isJapanese: true)?.absoluteString,
                "https://\(subdomain).p-media.jp/docs.html?lang=ja"
            )
            XCTAssertEqual(
                StudioDocumentationSupport.onlineManualURL(forAppName: appName, isJapanese: false)?.absoluteString,
                "https://\(subdomain).p-media.jp/docs_en.html?lang=en"
            )
        }
        XCTAssertNil(StudioDocumentationSupport.onlineManualURL(forAppName: "UnknownApp", isJapanese: true))

        // 3. SwiftPM サブバンドルからの help_ja.html / help_en.html 解決
        let fm = FileManager.default
        let tmpBundleDir = fm.temporaryDirectory.appendingPathComponent("DocSupportTest-\(UUID().uuidString).bundle", isDirectory: true)
        try fm.createDirectory(at: tmpBundleDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpBundleDir) }

        let jaHTML = tmpBundleDir.appendingPathComponent("help_ja.html")
        let enHTML = tmpBundleDir.appendingPathComponent("help_en.html")
        try Data("<html>ja</html>".utf8).write(to: jaHTML)
        try Data("<html>en</html>".utf8).write(to: enHTML)

        let customBundle = try XCTUnwrap(Bundle(url: tmpBundleDir))
        XCTAssertEqual(
            StudioDocumentationSupport.resolveHelpFileURL(helpFileName: "help_ja", preferredBundle: customBundle)?.standardizedFileURL,
            jaHTML.standardizedFileURL
        )
        XCTAssertEqual(
            StudioDocumentationSupport.resolveHelpFileURL(helpFileName: "help_en", preferredBundle: customBundle)?.standardizedFileURL,
            enHTML.standardizedFileURL
        )
    }

    // MARK: - StudioUpdateManager minimum_macos_version & 404 Silent Tests

    func testUpdateMinimumMacOSVersionTupleParsingAndCompatibility() {
        // 省略表記の 0 補完正規化
        let t1 = StudioUpdateManager.parseStrictOSVersionTuple("27")
        XCTAssertEqual(t1?.major, 27)
        XCTAssertEqual(t1?.minor, 0)
        XCTAssertEqual(t1?.patch, 0)

        let t2 = StudioUpdateManager.parseStrictOSVersionTuple(" 27.0 ")
        XCTAssertEqual(t2?.major, 27)
        XCTAssertEqual(t2?.minor, 0)
        XCTAssertEqual(t2?.patch, 0)

        let t3 = StudioUpdateManager.parseStrictOSVersionTuple("27.10.2")
        XCTAssertEqual(t3?.major, 27)
        XCTAssertEqual(t3?.minor, 10)
        XCTAssertEqual(t3?.patch, 2)

        // 数値タプル比較（文字列比較なら "27.2" > "27.10" と誤判定する境界も正確に判定）
        let os26_9_9 = OperatingSystemVersion(majorVersion: 26, minorVersion: 9, patchVersion: 9)
        let os27_0_0 = OperatingSystemVersion(majorVersion: 27, minorVersion: 0, patchVersion: 0)
        let os27_2_1 = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 1)
        let os28_0_0 = OperatingSystemVersion(majorVersion: 28, minorVersion: 0, patchVersion: 0)

        // nil（未指定）は後方互換として通過
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: nil, currentOSVersion: os26_9_9))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: nil, currentOSVersion: os27_2_1))

        // 正常境界値
        XCTAssertFalse(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27", currentOSVersion: os26_9_9))
        XCTAssertFalse(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.0", currentOSVersion: os26_9_9))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27", currentOSVersion: os27_0_0))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.0", currentOSVersion: os27_0_0))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.0.0", currentOSVersion: os27_0_0))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.2", currentOSVersion: os27_2_1))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.2.1", currentOSVersion: os27_2_1))
        XCTAssertFalse(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.2.2", currentOSVersion: os27_2_1))
        XCTAssertFalse(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.10.0", currentOSVersion: os27_2_1))
        XCTAssertFalse(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "28.0", currentOSVersion: os27_2_1))
        XCTAssertTrue(StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: "27.9.9", currentOSVersion: os28_0_0))

        // 不正文字列はすべて安全側（更新通知抑止: false）
        let malformedInputs = [
            "", "   ", "-1", "-27.0", "27.-1", "27.0.-1",
            "abc", "v27.0", "27.", ".27", "27..1", "27.0.0.1",
            "27.0-beta", "２７.０", "27.0a"
        ]
        for bad in malformedInputs {
            XCTAssertNil(StudioUpdateManager.parseStrictOSVersionTuple(bad), "Expected nil for malformed '\(bad)'")
            XCTAssertFalse(
                StudioUpdateManager.isMacOSVersionCompatible(minimumMacOSVersion: bad, currentOSVersion: os28_0_0),
                "Expected false (suppress) for malformed '\(bad)'"
            )
        }
    }

    func testUpdateManagerValidateVersionEnforcesMinimumMacOSVersion() {
        let manager = StudioUpdateManager(brand: .viewStereo)
        let os27_2_1 = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 1)

        // 1. OS 要件未達（macOS 28.0 要求）では自動チェック時に更新通知を抑止し latestMetadata も残さない
        let futureOSMeta = StudioUpdateMetadata(
            latestVersion: "9.9.9",
            releaseDate: "2027-12-01",
            downloadUrl: "https://viewstereo.p-media.jp/ViewStereo.dmg",
            changelog: ["ja": "将来版", "en": "Future"],
            minimumSupportedVersion: "0.1.0",
            minimumMacOSVersion: "28.0"
        )
        manager.validateVersion(metadata: futureOSMeta, isUserInitiated: false, currentOSVersion: os27_2_1)
        XCTAssertFalse(manager.updateAvailable)
        XCTAssertFalse(manager.isUpToDateAlert)
        XCTAssertNil(manager.latestMetadata)

        // 手動チェック時も更新通知は抑止し、既存 UI 契約どおり最新扱いアラートで安全終了
        manager.validateVersion(metadata: futureOSMeta, isUserInitiated: true, currentOSVersion: os27_2_1)
        XCTAssertFalse(manager.updateAvailable)
        XCTAssertTrue(manager.isUpToDateAlert)
        XCTAssertNil(manager.latestMetadata)

        // 2. 不正な minimum_macos_version も安全側で抑止
        let malformedMeta = StudioUpdateMetadata(
            latestVersion: "9.9.9",
            releaseDate: "2027-12-01",
            downloadUrl: "https://viewstereo.p-media.jp/ViewStereo.dmg",
            changelog: ["ja": "不正"],
            minimumSupportedVersion: "0.1.0",
            minimumMacOSVersion: "invalid-os"
        )
        manager.isUpToDateAlert = false
        manager.validateVersion(metadata: malformedMeta, isUserInitiated: false, currentOSVersion: os27_2_1)
        XCTAssertFalse(manager.updateAvailable)
        XCTAssertNil(manager.latestMetadata)

        // 3. OS 要件を満たす（macOS 27.0 要求）場合は正常にアップデート利用可能となる
        // （xctest ホストバンドルの CFBundleShortVersionString が 27.x になり得るため十分に大きい版を使用）
        let compatibleMeta = StudioUpdateMetadata(
            latestVersion: "999.0.0",
            releaseDate: "2027-12-01",
            downloadUrl: "https://viewstereo.p-media.jp/ViewStereo.dmg",
            changelog: ["ja": "対応版", "en": "Compatible"],
            minimumSupportedVersion: "0.1.0",
            minimumMacOSVersion: "27.0"
        )
        manager.validateVersion(metadata: compatibleMeta, isUserInitiated: false, currentOSVersion: os27_2_1)
        XCTAssertTrue(manager.updateAvailable)
        XCTAssertEqual(manager.latestMetadata?.latestVersion, "999.0.0")
    }

    func testUpdateManagerBackground404IsSilent() {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Mock404UpdateURLProtocol.self]
        let session = URLSession(configuration: config)
        let manager = StudioUpdateManager(brand: .viewStereo, metadataSession: session)

        let exp = expectation(description: "Background 404 update check completes silently")
        var cancellable: AnyCancellable?
        cancellable = manager.$isChecking
            .dropFirst()
            .filter { !$0 }
            .sink { _ in
                exp.fulfill()
            }

        manager.checkForUpdates(isUserInitiated: false)
        wait(for: [exp], timeout: 5.0)
        _ = cancellable

        XCTAssertFalse(manager.isChecking)
        XCTAssertFalse(manager.updateAvailable)
        XCTAssertFalse(manager.isUpToDateAlert)
        XCTAssertNil(manager.errorMessage)
        XCTAssertNil(manager.latestMetadata)
    }
}

private final class Mock404UpdateURLProtocol: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let url = request.url ?? URL(string: "https://viewstereo.p-media.jp/update-macos27.json")!
        let response = HTTPURLResponse(
            url: url,
            statusCode: 404,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/html; charset=utf-8"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data("<html><body>404 Not Found</body></html>".utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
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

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

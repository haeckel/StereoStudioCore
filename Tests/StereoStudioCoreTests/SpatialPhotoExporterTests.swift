import CoreGraphics
import Foundation
import ImageIO
import XCTest
@testable import StereoStudioCore

final class SpatialPhotoExporterTests: XCTestCase {

    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("SpatialPhotoExporterTests_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    private func makeTestCGImage(width: Int = 64, height: Int = 48, red: UInt8, green: UInt8, blue: UInt8) -> CGImage {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        context.setFillColor(
            red: CGFloat(red) / 255.0,
            green: CGFloat(green) / 255.0,
            blue: CGFloat(blue) / 255.0,
            alpha: 1.0
        )
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()!
    }

    /// 1. additionalMetadata == nil の従来互換テスト
    func testExportWithoutAdditionalMetadataPreservesSpatialStructure() throws {
        let left = makeTestCGImage(red: 200, green: 60, blue: 40)
        let right = makeTestCGImage(red: 40, green: 120, blue: 210)
        let outURL = tempDir.appendingPathComponent("compat_spatial.heic")

        let ok = SpatialPhotoExporter.export(
            leftImage: left,
            rightImage: right,
            to: outURL,
            fovHorizontalDegrees: 60.0,
            baselineMM: 63.0,
            disparityAdjustment: 0.0,
            projectionKind: .rectilinear
        )
        XCTAssertTrue(ok)

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(outURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(source), 2)

        let fileProps = try XCTUnwrap(CGImageSourceCopyProperties(source, nil) as? [CFString: Any])
        let groups = try XCTUnwrap(fileProps[kCGImagePropertyGroups] as? [[CFString: Any]])
        let stereoGroup = try XCTUnwrap(groups.first { grp in
            (grp[kCGImagePropertyGroupType] as? String) == (kCGImagePropertyGroupTypeStereoPair as String)
        })
        XCTAssertEqual(stereoGroup[kCGImagePropertyGroupImageIndexLeft] as? Int, 0)
        XCTAssertEqual(stereoGroup[kCGImagePropertyGroupImageIndexRight] as? Int, 1)

        // 左右それぞれの CameraExtrinsics / CameraModel 保持を確認
        for idx in 0...1 {
            let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, idx, nil) as? [CFString: Any])
            let heif = try XCTUnwrap(props[kCGImagePropertyHEIFDictionary] as? [CFString: Any])
            let extrinsics = try XCTUnwrap(heif[kIIOMetadata_CameraExtrinsicsKey] as? [CFString: Any])
            let model = try XCTUnwrap(heif[kIIOMetadata_CameraModelKey] as? [CFString: Any])
            let position = try XCTUnwrap(extrinsics[kIIOCameraExtrinsics_Position] as? [Double])
            let intrinsics = try XCTUnwrap(model[kIIOCameraModel_Intrinsics] as? [Double])

            XCTAssertEqual(position.count, 3)
            XCTAssertEqual(intrinsics.count, 9)
            if idx == 0 {
                XCTAssertEqual(position[0], 0.0, accuracy: 1e-6)
            } else {
                XCTAssertEqual(position[0], 0.063, accuracy: 1e-6)
            }
            XCTAssertNil(props[kCGImagePropertyIPTCDictionary])
        }
    }

    /// 2. IPTC / EXIF / TIFF（日本語 UTF-8・DateCreated・DateTimeOriginal 含む）の HEIC 実書き出し＆読み戻しテスト
    func testExportEmbedsIPTCExifTIFFMetadataOnPrimaryImage() throws {
        let left = makeTestCGImage(red: 180, green: 140, blue: 90)
        let right = makeTestCGImage(red: 170, green: 130, blue: 85)
        let outURL = tempDir.appendingPathComponent("metadata_spatial.heic")

        let additional: [CFString: Any] = [
            kCGImagePropertyTIFFDictionary: [
                kCGImagePropertyTIFFImageDescription: "Kiyomizu-dera Temple, Kyoto / 京都・清水寺の古写真",
                kCGImagePropertyTIFFSoftware: "ViewStereo"
            ] as [CFString: Any],
            kCGImagePropertyIPTCDictionary: [
                kCGImagePropertyIPTCObjectName: "Kiyomizu-dera Temple, Kyoto",
                kCGImagePropertyIPTCCaptionAbstract: "Kiyomizu-dera Temple, Kyoto / 京都・清水寺の古写真",
                kCGImagePropertyIPTCCredit: "Underwood & Underwood",
                kCGImagePropertyIPTCSource: "Underwood & Underwood",
                kCGImagePropertyIPTCKeywords: ["清水寺", "京都", "明治時代"],
                kCGImagePropertyIPTCSubLocation: "Kyoto, Japan",
                kCGImagePropertyIPTCCountryPrimaryLocationCode: "JP",
                kCGImagePropertyIPTCDateCreated: "19040101"
            ] as [CFString: Any],
            kCGImagePropertyExifDictionary: [
                kCGImagePropertyExifUserComment: "Kiyomizu-dera Temple, Kyoto - Underwood & Underwood",
                kCGImagePropertyExifDateTimeOriginal: "1904:01:01 00:00:00"
            ] as [CFString: Any]
        ]

        let ok = SpatialPhotoExporter.export(
            leftImage: left,
            rightImage: right,
            to: outURL,
            fovHorizontalDegrees: 60.0,
            baselineMM: 63.0,
            disparityAdjustment: 0.0,
            projectionKind: .rectilinear,
            additionalMetadata: additional
        )
        XCTAssertTrue(ok)

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(outURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(source), 2)

        // StereoPair グループが維持されていること
        let fileProps = try XCTUnwrap(CGImageSourceCopyProperties(source, nil) as? [CFString: Any])
        let groups = try XCTUnwrap(fileProps[kCGImagePropertyGroups] as? [[CFString: Any]])
        XCTAssertTrue(groups.contains { ($0[kCGImagePropertyGroupType] as? String) == (kCGImagePropertyGroupTypeStereoPair as String) })

        // index 0（Primary Image）のメタデータ読み戻し検証
        let props0 = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
        let iptc = try XCTUnwrap(props0[kCGImagePropertyIPTCDictionary] as? [CFString: Any])
        let tiff = try XCTUnwrap(props0[kCGImagePropertyTIFFDictionary] as? [CFString: Any])
        let exif = try XCTUnwrap(props0[kCGImagePropertyExifDictionary] as? [CFString: Any])

        XCTAssertEqual(iptc[kCGImagePropertyIPTCObjectName] as? String, "Kiyomizu-dera Temple, Kyoto")
        XCTAssertEqual(iptc[kCGImagePropertyIPTCCaptionAbstract] as? String, "Kiyomizu-dera Temple, Kyoto / 京都・清水寺の古写真")
        XCTAssertEqual(iptc[kCGImagePropertyIPTCCredit] as? String, "Underwood & Underwood")
        XCTAssertEqual(iptc[kCGImagePropertyIPTCSource] as? String, "Underwood & Underwood")
        XCTAssertEqual(iptc[kCGImagePropertyIPTCKeywords] as? [String], ["清水寺", "京都", "明治時代"])
        XCTAssertEqual(iptc[kCGImagePropertyIPTCSubLocation] as? String, "Kyoto, Japan")
        XCTAssertEqual(iptc[kCGImagePropertyIPTCCountryPrimaryLocationCode] as? String, "JP")

        // HEIC では IPTC DateCreated は XMP photoshop:DateCreated ("1904-01-01") と EXIF DateTimeOriginal に書き出される
        let xmpMeta = try XCTUnwrap(CGImageSourceCopyMetadataAtIndex(source, 0, nil))
        let xmpDateCreated = CGImageMetadataCopyStringValueWithPath(xmpMeta, nil, "photoshop:DateCreated" as CFString) as String?
        XCTAssertEqual(xmpDateCreated, "1904-01-01")

        XCTAssertEqual(tiff[kCGImagePropertyTIFFImageDescription] as? String, "Kiyomizu-dera Temple, Kyoto / 京都・清水寺の古写真")
        XCTAssertEqual(tiff[kCGImagePropertyTIFFSoftware] as? String, "ViewStereo")

        XCTAssertEqual(exif[kCGImagePropertyExifUserComment] as? String, "Kiyomizu-dera Temple, Kyoto - Underwood & Underwood")
        XCTAssertEqual(exif[kCGImagePropertyExifDateTimeOriginal] as? String, "1904:01:01 00:00:00")

        // 4. index 1（右目）に IPTC が重複付与されない非汚染検証
        let props1 = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 1, nil) as? [CFString: Any])
        XCTAssertNil(props1[kCGImagePropertyIPTCDictionary])
    }

    /// 3. 非破壊保護キー防御テスト（偽の Groups / HEIFDictionary / HasAlpha / Orientation 混入でも無傷）
    func testExportProtectsRequiredSpatialKeysAgainstConflictingAdditionalMetadata() throws {
        let left = makeTestCGImage(red: 90, green: 180, blue: 120)
        let right = makeTestCGImage(red: 80, green: 170, blue: 110)
        let outURL = tempDir.appendingPathComponent("protected_spatial.heic")

        let hostileAdditional: [CFString: Any] = [
            kCGImagePropertyGroups: [
                kCGImagePropertyGroupIndex: 99,
                kCGImagePropertyGroupType: "InvalidGroupType"
            ] as [CFString: Any],
            kCGImagePropertyHEIFDictionary: [
                kIIOMetadata_CameraExtrinsicsKey: [
                    kIIOCameraExtrinsics_Position: [999.0, 999.0, 999.0]
                ]
            ] as [CFString: Any],
            kCGImagePropertyHasAlpha: true,
            kCGImagePropertyOrientation: 6,
            kCGImagePropertyPrimaryImage: 1,
            kCGImagePropertyIPTCDictionary: [
                kCGImagePropertyIPTCObjectName: "Protected Stereo Card"
            ] as [CFString: Any]
        ]

        // まず mergeImageProperties 単体での保護検証
        let required: [CFString: Any] = [
            kCGImagePropertyGroups: [kCGImagePropertyGroupIndex: 0],
            kCGImagePropertyHEIFDictionary: [kIIOMetadata_CameraModelKey: ["ok": true]],
            kCGImagePropertyHasAlpha: false
        ]
        let merged = SpatialPhotoExporter.mergeImageProperties(required: required, additional: hostileAdditional)
        XCTAssertEqual((merged[kCGImagePropertyGroups] as? [CFString: Any])?[kCGImagePropertyGroupIndex] as? Int, 0)
        XCTAssertEqual(merged[kCGImagePropertyHasAlpha] as? Bool, false)
        XCTAssertNil(merged[kCGImagePropertyOrientation])
        XCTAssertNil(merged[kCGImagePropertyPrimaryImage])
        XCTAssertEqual(
            (merged[kCGImagePropertyIPTCDictionary] as? [CFString: Any])?[kCGImagePropertyIPTCObjectName] as? String,
            "Protected Stereo Card"
        )

        // 実ファイル書き出しでも StereoPair と CameraExtrinsics / CameraModel が無傷であること
        let ok = SpatialPhotoExporter.export(
            leftImage: left,
            rightImage: right,
            to: outURL,
            fovHorizontalDegrees: 60.0,
            baselineMM: 65.0,
            disparityAdjustment: 0.0,
            projectionKind: .rectilinear,
            additionalMetadata: hostileAdditional
        )
        XCTAssertTrue(ok)

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(outURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(source), 2)

        let fileProps = try XCTUnwrap(CGImageSourceCopyProperties(source, nil) as? [CFString: Any])
        let groups = try XCTUnwrap(fileProps[kCGImagePropertyGroups] as? [[CFString: Any]])
        let stereoGroup = try XCTUnwrap(groups.first { grp in
            (grp[kCGImagePropertyGroupType] as? String) == (kCGImagePropertyGroupTypeStereoPair as String)
        })
        XCTAssertEqual(stereoGroup[kCGImagePropertyGroupImageIndexLeft] as? Int, 0)
        XCTAssertEqual(stereoGroup[kCGImagePropertyGroupImageIndexRight] as? Int, 1)

        let props0 = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
        let heif0 = try XCTUnwrap(props0[kCGImagePropertyHEIFDictionary] as? [CFString: Any])
        let extrinsics0 = try XCTUnwrap(heif0[kIIOMetadata_CameraExtrinsicsKey] as? [CFString: Any])
        let pos0 = try XCTUnwrap(extrinsics0[kIIOCameraExtrinsics_Position] as? [Double])
        XCTAssertEqual(pos0[0], 0.0, accuracy: 1e-6)
        XCTAssertNotEqual(props0[kCGImagePropertyOrientation] as? Int, 6)

        let iptc0 = try XCTUnwrap(props0[kCGImagePropertyIPTCDictionary] as? [CFString: Any])
        XCTAssertEqual(iptc0[kCGImagePropertyIPTCObjectName] as? String, "Protected Stereo Card")
    }
}

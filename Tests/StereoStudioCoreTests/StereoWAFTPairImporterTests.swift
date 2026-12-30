import XCTest
@testable import StereoStudioCore

final class StereoWAFTPairImporterTests: XCTestCase {

    func testLikelySBSFilenameAndRGBDExclusion() {
        XCTAssertTrue(StereoWAFTPairImporter.isLikelySBSFilename("photo_sbs"))
        XCTAssertTrue(StereoWAFTPairImporter.isLikelySBSFilename("card-sbs"))
        XCTAssertTrue(StereoWAFTPairImporter.isLikelySBSFilename("scene_halfsbs"))
        XCTAssertTrue(StereoWAFTPairImporter.isLikelySBSFilename("sample_lr"))
        XCTAssertFalse(StereoWAFTPairImporter.isLikelySBSFilename("photo_rgbd"))
        XCTAssertFalse(StereoWAFTPairImporter.isLikelySBSFilename("photo_depth"))
        XCTAssertFalse(StereoWAFTPairImporter.isLikelySBSFilename("normal_portrait"))
    }

    func testNormalizeDisparityRobustClampsOutliers() {
        var vals = (0..<1000).map { Float($0) }
        vals[0] = -10000.0
        vals[999] = 10000.0
        let norm = StereoWAFTPairImporter.normalizeDisparityRobust(vals)
        XCTAssertEqual(norm.count, 1000)
        XCTAssertEqual(norm[0], 0.0, accuracy: 1e-5)
        XCTAssertEqual(norm[999], 1.0, accuracy: 1e-5)
        XCTAssertGreaterThan(norm[500], 0.45)
        XCTAssertLessThan(norm[500], 0.55)
    }
}

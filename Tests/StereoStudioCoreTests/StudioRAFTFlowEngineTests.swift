import CoreML
import Foundation
import Metal
import XCTest
@testable import StereoStudioCore

final class StudioRAFTFlowEngineTests: XCTestCase {

    // MARK: - Resampling Geometry Tests (r <= 1.6 stretch vs r > 1.6 letterbox)

    func testResamplingGeometryAspectStretchWhenWithinThreshold() {
        // 1:1 square vintage stereo card -> stretch to full 768x768
        let sq = StudioRAFTResamplingGeometry(sourceWidth: 1587, sourceHeight: 1606, bucketWidth: 768, bucketHeight: 768)
        XCTAssertFalse(sq.usedLetterbox)
        XCTAssertEqual(sq.validWidth, 768)
        XCTAssertEqual(sq.validHeight, 768)
        XCTAssertEqual(sq.flowScaleX, Float(1587) / 768.0, accuracy: 1e-5)
        XCTAssertEqual(sq.flowScaleY, Float(1606) / 768.0, accuracy: 1e-5)

        // 3:2 modern photo (ratio 1.5 <= 1.6) -> stretch to full 768x768
        let r32 = StudioRAFTResamplingGeometry(sourceWidth: 1500, sourceHeight: 1000, bucketWidth: 768, bucketHeight: 768)
        XCTAssertFalse(r32.usedLetterbox)
        XCTAssertEqual(r32.validWidth, 768)
        XCTAssertEqual(r32.validHeight, 768)
        XCTAssertEqual(r32.flowScaleX, Float(1500) / 768.0, accuracy: 1e-5)
        XCTAssertEqual(r32.flowScaleY, Float(1000) / 768.0, accuracy: 1e-5)
    }

    func testResamplingGeometryLetterboxWhenWideOrTallExceedsThreshold() {
        // 16:9 wide (ratio 1.778 > 1.6) -> isotropic fit + clamp-to-edge letterbox
        let wide = StudioRAFTResamplingGeometry(sourceWidth: 1920, sourceHeight: 1080, bucketWidth: 768, bucketHeight: 768)
        XCTAssertTrue(wide.usedLetterbox)
        XCTAssertEqual(wide.validWidth, 768)
        XCTAssertEqual(wide.validHeight, 432) // 768 * 1080/1920 = 432 (multiple of 8)
        XCTAssertEqual(wide.validHeight % 8, 0)
        XCTAssertEqual(wide.flowScaleX, 1920.0 / 768.0, accuracy: 1e-5)
        XCTAssertEqual(wide.flowScaleY, 1080.0 / 432.0, accuracy: 1e-5)

        // 9:16 portrait (ratio 1.778 > 1.6) -> isotropic fit on height
        let tall = StudioRAFTResamplingGeometry(sourceWidth: 1080, sourceHeight: 1920, bucketWidth: 768, bucketHeight: 768)
        XCTAssertTrue(tall.usedLetterbox)
        XCTAssertEqual(tall.validWidth, 432)
        XCTAssertEqual(tall.validHeight, 768)
        XCTAssertEqual(tall.validWidth % 8, 0)
        XCTAssertEqual(tall.flowScaleX, 1080.0 / 432.0, accuracy: 1e-5)
        XCTAssertEqual(tall.flowScaleY, 1920.0 / 768.0, accuracy: 1e-5)
    }

    func testExtractScaledFlowAndClampToEdgeTensor() throws {
        // 16:9 source (320x180) into 128x128 bucket -> valid 128x72
        let geom = StudioRAFTResamplingGeometry(sourceWidth: 320, sourceHeight: 180, bucketWidth: 128, bucketHeight: 128)
        XCTAssertTrue(geom.usedLetterbox)
        XCTAssertEqual(geom.validWidth, 128)
        XCTAssertEqual(geom.validHeight, 72)

        // Create constant-color horizontal gradient RGB8 image
        var rgb = [UInt8](repeating: 0, count: 320 * 180 * 3)
        for y in 0..<180 {
            for x in 0..<320 {
                let i = (y * 320 + x) * 3
                rgb[i] = UInt8(min(255, x * 255 / 319))
                rgb[i + 1] = UInt8(min(255, y * 255 / 179))
                rgb[i + 2] = 128
            }
        }
        let tensor = try StudioRAFTFlowEngine.shared.makeInputTensor(rgb: rgb, geometry: geom)
        let floats = StudioRAFTTensorUtils.extractContiguousFloats(tensor)
        let plane = 128 * 128
        // Verify bottom letterbox rows replicate row 71 (clamp-to-edge)
        for x in [0, 32, 64, 127] {
            let refG = floats[plane + 71 * 128 + x]
            let padG = floats[plane + 120 * 128 + x]
            XCTAssertEqual(padG, refG, accuracy: 1e-6, "Bottom letterbox row must replicate valid edge pixel")
        }

        // Verify flow scaling & cropping
        let bucketX = [Float](repeating: -4.0, count: 128 * 128)
        let bucketY = [Float](repeating: 2.0, count: 128 * 128)
        let scaled = bucketX.withUnsafeBufferPointer { px in
            bucketY.withUnsafeBufferPointer { py in
                geom.extractScaledFlow(bucketFlowX: px.baseAddress!, bucketFlowY: py.baseAddress!)
            }
        }
        XCTAssertEqual(scaled.x.count, 128 * 72)
        XCTAssertEqual(scaled.y.count, 128 * 72)
        // -4.0 * (320 / 128) = -10.0, 2.0 * (180 / 72) = 5.0
        XCTAssertEqual(scaled.x[0], -10.0, accuracy: 1e-5)
        XCTAssertEqual(scaled.y[0], 5.0, accuracy: 1e-5)
    }

    func testForwardBackwardConsistencyErrorMath() {
        let geom = StudioRAFTResamplingGeometry(sourceWidth: 640, sourceHeight: 360, bucketWidth: 64, bucketHeight: 64)
        let w = geom.validWidth   // 64
        let h = geom.validHeight  // 32 (64*360/640 = 36 -> 32)
        let n = w * h
        // Constant horizontal disparity dx = -20 px (source coords), dy = 0
        let fwdX = [Float](repeating: -20.0, count: n)
        let fwdY = [Float](repeating: 0.0, count: n)
        var bwdX = [Float](repeating: 20.0, count: n)
        let bwdY = [Float](repeating: 0.0, count: n)
        // Inject an outlier in backward flow at (10, 10)
        bwdX[10 * w + 10] = 5.0

        let err = geom.computeForwardBackwardError(forwardX: fwdX, forwardY: fwdY, backwardX: bwdX, backwardY: bwdY)
        // Interior consistent point (x = 30, y = 15): tx = 30 - 20/(640/64) = 28 -> in bounds, error == 0
        XCTAssertEqual(err[15 * w + 30], 0.0, accuracy: 1e-4)
        // Out-of-bounds left border (x = 0): tx = -2 < 0 -> large sentinel error
        XCTAssertGreaterThan(err[15 * w + 0], 100.0)
        // Point pointing at the outlier (x = 12, y = 10 -> tx = 10): residual = |-20 + 5| = 15 px
        XCTAssertEqual(err[10 * w + 12], 15.0, accuracy: 1e-3)
    }

    // MARK: - Zero-Copy Buffer & CPU Correlation Equivalence Tests

    func testCPUCorrelationMatchesExactReferenceDotProduct() {
        let w8 = 16, h8 = 16, hw = w8 * h8
        var fNHWC = [Float](repeating: 0, count: hw * 256)
        var g0 = [Float](repeating: 0, count: hw * 256)
        var g1 = [Float](repeating: 0, count: (w8 / 2) * (h8 / 2) * 256)
        var g2 = [Float](repeating: 0, count: (w8 / 4) * (h8 / 4) * 256)
        var g3 = [Float](repeating: 0, count: (w8 / 8) * (h8 / 8) * 256)

        // Deterministic signal
        for i in 0..<fNHWC.count { fNHWC[i] = sin(Float(i % 97) * 0.13) * 0.2 }
        for i in 0..<g0.count { g0[i] = cos(Float(i % 89) * 0.17) * 0.2 }
        for i in 0..<g1.count { g1[i] = sin(Float(i % 53) * 0.21) * 0.2 }
        for i in 0..<g2.count { g2[i] = cos(Float(i % 41) * 0.19) * 0.2 }
        for i in 0..<g3.count { g3[i] = sin(Float(i % 29) * 0.23) * 0.2 }

        var flow = [Float](repeating: 0, count: 2 * hw)
        for i in 0..<hw {
            flow[i] = 1.25      // fractional x offset
            flow[hw + i] = -0.5 // fractional y offset
        }

        var outCorr = [Float](repeating: 0, count: 324 * hw)
        outCorr.withUnsafeMutableBufferPointer { dst in
            StudioRAFTCPUCorrelation.lookup(
                fNHWC: fNHWC,
                gNHWCs: [(g0, w8, h8), (g1, w8 / 2, h8 / 2), (g2, w8 / 4, h8 / 4), (g3, w8 / 8, h8 / 8)],
                flow: flow,
                outCorr: dst.baseAddress!,
                w8: w8,
                h8: h8
            )
        }

        // Verify center pixel (8, 8) at level 0, offset (dx=0 -> q=4, dy=0 -> r=4) -> channel 4*9+4 = 40
        // cx = 8 + 1.25 = 9.25 (lx=9, ax=0.25), cy = 8 - 0.5 = 7.5 (ly=7, ay=0.5)
        func dot(_ fx: Int, _ fy: Int, _ gx: Int, _ gy: Int) -> Float {
            var s: Float = 0
            let fb = (fy * w8 + fx) * 256
            let gb = (gy * w8 + gx) * 256
            for c in 0..<256 { s += fNHWC[fb + c] * g0[gb + c] }
            return s
        }
        let v00 = dot(8, 8, 9, 7)
        let v10 = dot(8, 8, 10, 7)
        let v01 = dot(8, 8, 9, 8)
        let v11 = dot(8, 8, 10, 8)
        let expected = (v00 * 0.75 + v10 * 0.25) * 0.5 + (v01 * 0.75 + v11 * 0.25) * 0.5
        let actual = outCorr[40 * hw + (8 * w8 + 8)]
        XCTAssertEqual(actual, expected, accuracy: 1e-5)
    }

    func testMetalZeroCopyBufferIntegrityWhenMetalAvailable() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            // Headless / sandboxed test runner without Metal device: skip gracefully
            return
        }
        let zc = try StudioRAFTZeroCopyCorrelationBuffer(device: device, w8: 16, h8: 12)
        XCTAssertEqual(zc.multiArray.shape.map(\.intValue), [1, 324, 12, 16])
        // Write through MTLBuffer and observe identical values via MLMultiArray without copy
        let raw = zc.buffer.contents().assumingMemoryBound(to: Float.self)
        raw[0] = 3.14159
        raw[324 * 12 * 16 - 1] = -2.71828
        let mlPtr = zc.multiArray.dataPointer.assumingMemoryBound(to: Float.self)
        XCTAssertEqual(mlPtr[0], 3.14159, accuracy: 1e-6)
        XCTAssertEqual(mlPtr[324 * 12 * 16 - 1], -2.71828, accuracy: 1e-6)
    }

    // MARK: - Error Handling & Lifecycle Tests

    func testMissingModelFilesThrowsExpectedError() {
        let missingDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nonexistent_raft_\(UUID().uuidString)", isDirectory: true)
        XCTAssertFalse(StudioRAFTFlowEngine.isAvailable(in: missingDir))
        XCTAssertFalse(StudioRAFTFlowEngine.isAvailable(in: nil))

        let dummy = [UInt8](repeating: 128, count: 64 * 64 * 3)
        XCTAssertThrowsError(
            try StudioRAFTFlowEngine.shared.estimateFlow(
                leftRGB: dummy,
                rightRGB: dummy,
                width: 64,
                height: 64,
                modelsDirectory: missingDir
            )
        ) { error in
            guard case StudioRAFTFlowError.missingModelFiles(_, let missing) = error else {
                XCTFail("Expected missingModelFiles error, got \(error)")
                return
            }
            XCTAssertEqual(missing.count, 4)
        }
    }

    func testInvalidInputDimensionsAndBufferSizeRejected() {
        let dir = FileManager.default.temporaryDirectory
        XCTAssertThrowsError(
            try StudioRAFTFlowEngine.shared.estimateFlow(
                leftRGB: [],
                rightRGB: [],
                width: 8,
                height: 8,
                modelsDirectory: dir
            )
        ) { error in
            XCTAssertEqual(error as? StudioRAFTFlowError, .invalidInputDimensions(width: 8, height: 8))
        }

        let shortBuf = [UInt8](repeating: 0, count: 10)
        XCTAssertThrowsError(
            try StudioRAFTFlowEngine.shared.estimateFlow(
                leftRGB: shortBuf,
                rightRGB: shortBuf,
                width: 32,
                height: 32,
                modelsDirectory: dir
            )
        ) { error in
            XCTAssertEqual(error as? StudioRAFTFlowError, .invalidRGBBufferSize(expected: 32 * 32 * 3, actual: 10))
        }
    }

    func testReleaseCachedModelsAndReloadLifecycle() throws {
        // Locate bundled RAFT768 if present in sibling ViewStereo checkout
        let siblingRAFT = URL(fileURLWithPath: "/Users/okano/マイドライブ/DEV/ViewStereo/Sources/ViewStereo/Resources/RAFT768", isDirectory: true)
        guard StudioRAFTFlowEngine.isAvailable(in: siblingRAFT) else {
            return
        }

        // Create tiny synthetic stereo pair with known horizontal shift (dx = -6 px)
        let w = 128, h = 128
        var left = [UInt8](repeating: 0, count: w * h * 3)
        var right = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let patL = UInt8(((x * 7 + y * 5) ^ (x * 3)) & 0xFF)
                let xr = min(w - 1, max(0, x + 6))
                let patR = UInt8(((xr * 7 + y * 5) ^ (xr * 3)) & 0xFF)
                for c in 0..<3 {
                    left[(y * w + x) * 3 + c] = patL
                    right[(y * w + x) * 3 + c] = patR
                }
            }
        }

        // Run with CPU correlation forced so it works cleanly even in headless sandbox
        let opts = StudioRAFTFlowOptions(
            iterations: 4,
            computeUnits: .cpuOnly,
            bidirectional: false,
            releaseAfterInference: false,
            forceCPUCorrelation: true
        )
        let res1 = try StudioRAFTFlowEngine.shared.estimateFlow(
            leftRGB: left,
            rightRGB: right,
            width: w,
            height: h,
            modelsDirectory: siblingRAFT,
            options: opts
        )
        XCTAssertFalse(res1.usedMetalCorrelation)
        XCTAssertTrue(StudioRAFTFlowEngine.shared.hasCachedModels)
        XCTAssertEqual(res1.flowWidth, 768)
        XCTAssertEqual(res1.flowHeight, 768)

        // Release and verify cache cleared
        StudioRAFTFlowEngine.shared.releaseCachedModels()
        XCTAssertFalse(StudioRAFTFlowEngine.shared.hasCachedModels)

        // Reload and verify deterministic repeat run works cleanly
        var optsRelease = opts
        optsRelease.releaseAfterInference = true
        let res2 = try StudioRAFTFlowEngine.shared.estimateFlow(
            leftRGB: left,
            rightRGB: right,
            width: w,
            height: h,
            modelsDirectory: siblingRAFT,
            options: optsRelease
        )
        XCTAssertFalse(StudioRAFTFlowEngine.shared.hasCachedModels)
        XCTAssertEqual(res1.forwardX[384 * 768 + 384], res2.forwardX[384 * 768 + 384], accuracy: 1e-4)
    }
}

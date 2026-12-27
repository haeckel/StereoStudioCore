import CoreGraphics
import CoreML
import Foundation

/// Apple Silicon 向けハイブリッド RAFT-Large 密オプティカルフロー推定エンジン。
///
/// - Core ML FP16 純 CNN 4 モジュール（`raft_features`, `raft_context`, `raft_update`, `raft_finish`）を
///   ANE 優先（`MLComputeUnits.all`）で実行し、
/// - 4 レベル × 9×9 相関ルックアップを Metal ゼロコピーカーネル（FP32 座標・FP32 累積内積）で
///   オンザフライ計算する（Metal 不可時は CPU Accelerate `vDSP_dotpr` へ自動フォールバック）。
/// - モデルディレクトリ URL を外部注入する疎結合設計で、他アプリへの影響（Blast Radius）ゼロ。
public final class StudioRAFTFlowEngine: @unchecked Sendable {
    public static let shared = StudioRAFTFlowEngine()

    public static let requiredModuleNames: [String] = [
        "raft_features.mlmodelc",
        "raft_context.mlmodelc",
        "raft_update.mlmodelc",
        "raft_finish.mlmodelc"
    ]

    private struct LoadedBundle {
        let directory: URL
        let computeUnits: MLComputeUnits
        let bucketWidth: Int
        let bucketHeight: Int
        let features: MLModel
        let context: MLModel
        let update: MLModel
        let finish: MLModel
    }

    private let inferenceLock = NSLock()
    private var cachedBundle: LoadedBundle? = nil
    private var cachedMetal: StudioRAFTMetalCorrelation? = nil
    private var didAttemptMetalInit: Bool = false

    private init() {}

    // MARK: - Availability & Lifecycle

    /// 指定ディレクトリに 4 つの `.mlmodelc` モジュールがすべて存在するか判定する
    public static func isAvailable(in modelsDirectory: URL?) -> Bool {
        guard let dir = modelsDirectory else { return false }
        let fm = FileManager.default
        return requiredModuleNames.allSatisfy { name in
            var isDir: ObjCBool = false
            let url = dir.appendingPathComponent(name, isDirectory: true)
            return fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
        }
    }

    /// キャッシュ中の Core ML 4 モジュールおよび Re-baselining スクラッチバッファをメモリから同期解放する（常駐メモリ 0 MB へリセット）
    public func releaseCachedModels() {
        inferenceLock.lock()
        cachedBundle = nil
        inferenceLock.unlock()
        StudioRAFTRebaseliner.releaseCachedBuffers()
    }

    /// テスト・診断用: 現在キャッシュ済みモデルを保持しているか
    public var hasCachedModels: Bool {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        return cachedBundle != nil
    }

    // MARK: - Public Estimation API

    /// RGB8 (`width * height * 3`) の左右画像ペアから密オプティカルフローを推定する
    public func estimateFlow(
        leftRGB: [UInt8],
        rightRGB: [UInt8],
        width: Int,
        height: Int,
        modelsDirectory: URL,
        options: StudioRAFTFlowOptions = .init()
    ) throws -> StudioRAFTFlowResult {
        guard width >= 16, height >= 16 else {
            throw StudioRAFTFlowError.invalidInputDimensions(width: width, height: height)
        }
        let expectedBytes = width * height * 3
        guard leftRGB.count == expectedBytes else {
            throw StudioRAFTFlowError.invalidRGBBufferSize(expected: expectedBytes, actual: leftRGB.count)
        }
        guard rightRGB.count == expectedBytes else {
            throw StudioRAFTFlowError.invalidRGBBufferSize(expected: expectedBytes, actual: rightRGB.count)
        }

        inferenceLock.lock()
        defer {
            if options.releaseAfterInference {
                cachedBundle = nil
            }
            inferenceLock.unlock()
        }

        let tStart = CFAbsoluteTimeGetCurrent()
        let bundle = try loadBundleLocked(directory: modelsDirectory, computeUnits: options.computeUnits)
        let geom = StudioRAFTResamplingGeometry(
            sourceWidth: width,
            sourceHeight: height,
            bucketWidth: bundle.bucketWidth,
            bucketHeight: bundle.bucketHeight
        )

        let leftTensor = try makeInputTensor(rgb: leftRGB, geometry: geom)
        let rightTensor = try makeInputTensor(rgb: rightRGB, geometry: geom)

        // 1. Feature extraction (L と R 各 1 回のみ実行し、双方向で再利用)
        let featL = try runFeatures(bundle.features, input: leftTensor)
        let featR = try runFeatures(bundle.features, input: rightTensor)

        // Metal 相関エンジンを準備（不可または forceCPUCorrelation 時は CPU Accelerate フォールバック）
        let metalEngine: StudioRAFTMetalCorrelation?
        if options.forceCPUCorrelation {
            metalEngine = nil
        } else {
            if !didAttemptMetalInit {
                cachedMetal = StudioRAFTMetalCorrelation()
                didAttemptMetalInit = true
            }
            metalEngine = cachedMetal
        }

        let w8 = bundle.bucketWidth / 8
        let h8 = bundle.bucketHeight / 8

        let forwardRaw: (x: [Float], y: [Float])
        let backwardRaw: (x: [Float], y: [Float])?
        let usedMetal: Bool

        if let metal = metalEngine {
            usedMetal = true
            let pyrL = try metal.preparePyramid(f: featL.f, g0: featL.g0, g1: featL.g1, g2: featL.g2, g3: featL.g3)
            let pyrR = try metal.preparePyramid(f: featR.f, g0: featR.g0, g1: featR.g1, g2: featR.g2, g3: featR.g3)
            let flowBuf = try metal.makeFlowBuffer(w8: w8, h8: h8)
            let zeroCopyCorr = try StudioRAFTZeroCopyCorrelationBuffer(device: metal.device, w8: w8, h8: h8)

            forwardRaw = try runDirectionMetal(
                bundle: bundle,
                sourceTensor: leftTensor,
                fBuf: pyrL.fBuf,
                gBufs: pyrR.gBufs,
                flowBuf: flowBuf,
                zeroCopyCorr: zeroCopyCorr,
                metal: metal,
                geometry: geom,
                iterations: options.iterations
            )

            if options.bidirectional {
                backwardRaw = try runDirectionMetal(
                    bundle: bundle,
                    sourceTensor: rightTensor,
                    fBuf: pyrR.fBuf,
                    gBufs: pyrL.gBufs,
                    flowBuf: flowBuf,
                    zeroCopyCorr: zeroCopyCorr,
                    metal: metal,
                    geometry: geom,
                    iterations: options.iterations
                )
            } else {
                backwardRaw = nil
            }
        } else {
            usedMetal = false
            let pyrL = StudioRAFTCPUCorrelation.preparePyramid(f: featL.f, g0: featL.g0, g1: featL.g1, g2: featL.g2, g3: featL.g3)
            let pyrR = StudioRAFTCPUCorrelation.preparePyramid(f: featR.f, g0: featR.g0, g1: featR.g1, g2: featR.g2, g3: featR.g3)
            let corrArr = try MLMultiArray(shape: [1, 324, NSNumber(value: h8), NSNumber(value: w8)], dataType: .float32)

            forwardRaw = try runDirectionCPU(
                bundle: bundle,
                sourceTensor: leftTensor,
                fNHWC: pyrL.fNHWC,
                gNHWCs: pyrR.gNHWCs,
                corrArr: corrArr,
                geometry: geom,
                iterations: options.iterations
            )

            if options.bidirectional {
                backwardRaw = try runDirectionCPU(
                    bundle: bundle,
                    sourceTensor: rightTensor,
                    fNHWC: pyrR.fNHWC,
                    gNHWCs: pyrL.gNHWCs,
                    corrArr: corrArr,
                    geometry: geom,
                    iterations: options.iterations
                )
            } else {
                backwardRaw = nil
            }
        }

        let fbError: [Float]? = backwardRaw.map { back in
            geom.computeForwardBackwardError(
                forwardX: forwardRaw.x,
                forwardY: forwardRaw.y,
                backwardX: back.x,
                backwardY: back.y
            )
        }

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
        return StudioRAFTFlowResult(
            flowWidth: geom.validWidth,
            flowHeight: geom.validHeight,
            sourceWidth: width,
            sourceHeight: height,
            geometry: geom,
            forwardX: forwardRaw.x,
            forwardY: forwardRaw.y,
            backwardX: backwardRaw?.x,
            backwardY: backwardRaw?.y,
            fbConsistencyError: fbError,
            usedMetalCorrelation: usedMetal,
            elapsedMs: elapsedMs
        )
    }

    /// `CGImage` 左右ペアから密オプティカルフローを推定するコンビニエンスオーバーロード
    public func estimateFlow(
        leftImage: CGImage,
        rightImage: CGImage,
        modelsDirectory: URL,
        options: StudioRAFTFlowOptions = .init()
    ) throws -> StudioRAFTFlowResult {
        let w = leftImage.width
        let h = leftImage.height
        guard w == rightImage.width, h == rightImage.height, w >= 16, h >= 16 else {
            throw StudioRAFTFlowError.invalidInputDimensions(width: w, height: h)
        }
        let lRGB = try extractRGB8(from: leftImage, width: w, height: h)
        let rRGB = try extractRGB8(from: rightImage, width: w, height: h)
        return try estimateFlow(
            leftRGB: lRGB,
            rightRGB: rRGB,
            width: w,
            height: h,
            modelsDirectory: modelsDirectory,
            options: options
        )
    }

    // MARK: - Internal Pipeline Helpers

    private func loadBundleLocked(directory: URL, computeUnits: MLComputeUnits) throws -> LoadedBundle {
        let stdDir = directory.standardizedFileURL
        if let cached = cachedBundle,
           cached.directory == stdDir,
           cached.computeUnits == computeUnits {
            return cached
        }

        let fm = FileManager.default
        let missing = Self.requiredModuleNames.filter { name in
            var isDir: ObjCBool = false
            let p = stdDir.appendingPathComponent(name, isDirectory: true).path
            return !(fm.fileExists(atPath: p, isDirectory: &isDir) && isDir.boolValue)
        }
        if !missing.isEmpty {
            throw StudioRAFTFlowError.missingModelFiles(directory: stdDir.path, missing: missing)
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits

        func loadOne(_ name: String) throws -> MLModel {
            let url = stdDir.appendingPathComponent(name, isDirectory: true)
            do {
                return try MLModel(contentsOf: url, configuration: cfg)
            } catch {
                throw StudioRAFTFlowError.modelLoadFailed("\(name): \(error.localizedDescription)")
            }
        }

        let features = try loadOne("raft_features.mlmodelc")
        let context = try loadOne("raft_context.mlmodelc")
        let update = try loadOne("raft_update.mlmodelc")
        let finish = try loadOne("raft_finish.mlmodelc")

        guard let aDesc = features.modelDescription.inputDescriptionsByName["a"],
              let constraint = aDesc.multiArrayConstraint,
              constraint.shape.count == 4 else {
            throw StudioRAFTFlowError.unsupportedModelShape("raft_features missing 4D input 'a'")
        }
        let bucketH = constraint.shape[2].intValue
        let bucketW = constraint.shape[3].intValue
        guard bucketH >= 128, bucketW >= 128, bucketH % 8 == 0, bucketW % 8 == 0 else {
            throw StudioRAFTFlowError.unsupportedModelShape("Invalid bucket \(bucketW)x\(bucketH)")
        }

        let loaded = LoadedBundle(
            directory: stdDir,
            computeUnits: computeUnits,
            bucketWidth: bucketW,
            bucketHeight: bucketH,
            features: features,
            context: context,
            update: update,
            finish: finish
        )
        cachedBundle = loaded
        return loaded
    }

    private struct FeatureOutputs {
        let f: MLMultiArray
        let g0: MLMultiArray
        let g1: MLMultiArray
        let g2: MLMultiArray
        let g3: MLMultiArray
    }

    private func runFeatures(_ model: MLModel, input: MLMultiArray) throws -> FeatureOutputs {
        let out: MLFeatureProvider
        do {
            out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["a": input]))
        } catch {
            throw StudioRAFTFlowError.predictionFailed("raft_features: \(error.localizedDescription)")
        }
        guard let f = out.featureValue(for: "f")?.multiArrayValue,
              let g0 = out.featureValue(for: "g0")?.multiArrayValue,
              let g1 = out.featureValue(for: "g1")?.multiArrayValue,
              let g2 = out.featureValue(for: "g2")?.multiArrayValue,
              let g3 = out.featureValue(for: "g3")?.multiArrayValue else {
            throw StudioRAFTFlowError.predictionFailed("raft_features missing expected outputs")
        }
        return FeatureOutputs(f: f, g0: g0, g1: g1, g2: g2, g3: g3)
    }

    private func runContext(_ model: MLModel, input: MLMultiArray) throws -> (hidden: MLMultiArray, context: MLMultiArray) {
        let out: MLFeatureProvider
        do {
            out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["a": input]))
        } catch {
            throw StudioRAFTFlowError.predictionFailed("raft_context: \(error.localizedDescription)")
        }
        guard let hidden = out.featureValue(for: "hidden")?.multiArrayValue,
              let context = out.featureValue(for: "context")?.multiArrayValue else {
            throw StudioRAFTFlowError.predictionFailed("raft_context missing expected outputs")
        }
        return (hidden, context)
    }

    private func runFinish(
        _ model: MLModel,
        hidden: MLMultiArray,
        flow: MLMultiArray,
        geometry: StudioRAFTResamplingGeometry
    ) throws -> (x: [Float], y: [Float]) {
        let out: MLFeatureProvider
        do {
            out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "hidden": hidden,
                "flow": flow
            ]))
        } catch {
            throw StudioRAFTFlowError.predictionFailed("raft_finish: \(error.localizedDescription)")
        }
        guard let full = out.featureValue(for: "full")?.multiArrayValue else {
            throw StudioRAFTFlowError.predictionFailed("raft_finish missing output 'full'")
        }
        let floats = StudioRAFTTensorUtils.extractContiguousFloats(full)
        let hw = geometry.bucketWidth * geometry.bucketHeight
        guard floats.count >= hw * 2 else {
            throw StudioRAFTFlowError.predictionFailed("raft_finish output size mismatch")
        }
        return floats.withUnsafeBufferPointer { ptr in
            let base = ptr.baseAddress!
            return geometry.extractScaledFlow(bucketFlowX: base, bucketFlowY: base + hw)
        }
    }

    private func runDirectionMetal(
        bundle: LoadedBundle,
        sourceTensor: MLMultiArray,
        fBuf: MTLBuffer,
        gBufs: [(buffer: MTLBuffer, width: Int, height: Int)],
        flowBuf: MTLBuffer,
        zeroCopyCorr: StudioRAFTZeroCopyCorrelationBuffer,
        metal: StudioRAFTMetalCorrelation,
        geometry: StudioRAFTResamplingGeometry,
        iterations: Int
    ) throws -> (x: [Float], y: [Float]) {
        let ctx = try runContext(bundle.context, input: sourceTensor)
        var hidden = ctx.hidden
        let context = ctx.context

        let w8 = bundle.bucketWidth / 8
        let h8 = bundle.bucketHeight / 8
        var flow = try MLMultiArray(shape: [1, 2, NSNumber(value: h8), NSNumber(value: w8)], dataType: .float32)
        memset(flow.dataPointer, 0, 2 * h8 * w8 * MemoryLayout<Float>.stride)

        for _ in 0..<iterations {
            let stepResult: (MLMultiArray, MLMultiArray) = try autoreleasepool {
                try metal.lookup(
                    fBuf: fBuf,
                    gBufs: gBufs,
                    flow: flow,
                    flowBuf: flowBuf,
                    outZeroCopy: zeroCopyCorr
                )
                let updOut: MLFeatureProvider
                do {
                    updOut = try bundle.update.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "hidden": hidden,
                        "context": context,
                        "similar": zeroCopyCorr.multiArray,
                        "flow": flow
                    ]))
                } catch {
                    throw StudioRAFTFlowError.predictionFailed("raft_update: \(error.localizedDescription)")
                }
                guard let nextHidden = updOut.featureValue(for: "new_hidden")?.multiArrayValue,
                      let nextFlow = updOut.featureValue(for: "new_flow")?.multiArrayValue else {
                    throw StudioRAFTFlowError.predictionFailed("raft_update missing expected outputs")
                }
                return (nextHidden, nextFlow)
            }
            hidden = stepResult.0
            flow = stepResult.1
        }

        return try runFinish(bundle.finish, hidden: hidden, flow: flow, geometry: geometry)
    }

    private func runDirectionCPU(
        bundle: LoadedBundle,
        sourceTensor: MLMultiArray,
        fNHWC: [Float],
        gNHWCs: [(data: [Float], width: Int, height: Int)],
        corrArr: MLMultiArray,
        geometry: StudioRAFTResamplingGeometry,
        iterations: Int
    ) throws -> (x: [Float], y: [Float]) {
        let ctx = try runContext(bundle.context, input: sourceTensor)
        var hidden = ctx.hidden
        let context = ctx.context

        let w8 = bundle.bucketWidth / 8
        let h8 = bundle.bucketHeight / 8
        var flow = try MLMultiArray(shape: [1, 2, NSNumber(value: h8), NSNumber(value: w8)], dataType: .float32)
        memset(flow.dataPointer, 0, 2 * h8 * w8 * MemoryLayout<Float>.stride)

        let corrPtr = corrArr.dataPointer.assumingMemoryBound(to: Float.self)
        for _ in 0..<iterations {
            let stepResult: (MLMultiArray, MLMultiArray) = try autoreleasepool {
                let flowFloats = StudioRAFTTensorUtils.extractContiguousFloats(flow)
                StudioRAFTCPUCorrelation.lookup(
                    fNHWC: fNHWC,
                    gNHWCs: gNHWCs,
                    flow: flowFloats,
                    outCorr: corrPtr,
                    w8: w8,
                    h8: h8
                )
                let updOut: MLFeatureProvider
                do {
                    updOut = try bundle.update.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "hidden": hidden,
                        "context": context,
                        "similar": corrArr,
                        "flow": flow
                    ]))
                } catch {
                    throw StudioRAFTFlowError.predictionFailed("raft_update (CPU corr): \(error.localizedDescription)")
                }
                guard let nextHidden = updOut.featureValue(for: "new_hidden")?.multiArrayValue,
                      let nextFlow = updOut.featureValue(for: "new_flow")?.multiArrayValue else {
                    throw StudioRAFTFlowError.predictionFailed("raft_update missing expected outputs")
                }
                return (nextHidden, nextFlow)
            }
            hidden = stepResult.0
            flow = stepResult.1
        }

        return try runFinish(bundle.finish, hidden: hidden, flow: flow, geometry: geometry)
    }

    // MARK: - Input Resampling (Bilinear / Area + Clamp-to-Edge Letterbox)

    internal func makeInputTensor(rgb: [UInt8], geometry: StudioRAFTResamplingGeometry) throws -> MLMultiArray {
        let bw = geometry.bucketWidth
        let bh = geometry.bucketHeight
        let vw = geometry.validWidth
        let vh = geometry.validHeight
        let sw = geometry.sourceWidth
        let sh = geometry.sourceHeight

        let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: bh), NSNumber(value: bw)], dataType: .float32)
        let dst = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let planeStride = bw * bh

        // 1. 有効領域 (vw x vh) を双線形リサンプリングして [-1, 1] 正規化
        let scaleX = Float(sw) / Float(vw)
        let scaleY = Float(sh) / Float(vh)
        rgb.withUnsafeBufferPointer { srcBuf in
            guard let src = srcBuf.baseAddress else { return }
            DispatchQueue.concurrentPerform(iterations: vh) { y in
                let fy = min(max((Float(y) + 0.5) * scaleY - 0.5, 0), Float(sh - 1))
                let y0 = Int(fy)
                let y1 = min(y0 + 1, sh - 1)
                let ay = fy - Float(y0)
                let iay = 1.0 - ay
                let dstRow = y * bw
                for x in 0..<vw {
                    let fx = min(max((Float(x) + 0.5) * scaleX - 0.5, 0), Float(sw - 1))
                    let x0 = Int(fx)
                    let x1 = min(x0 + 1, sw - 1)
                    let ax = fx - Float(x0)
                    let iax = 1.0 - ax

                    let i00 = (y0 * sw + x0) * 3
                    let i10 = (y0 * sw + x1) * 3
                    let i01 = (y1 * sw + x0) * 3
                    let i11 = (y1 * sw + x1) * 3

                    let w00 = iax * iay
                    let w10 = ax * iay
                    let w01 = iax * ay
                    let w11 = ax * ay

                    let r = Float(src[i00]) * w00 + Float(src[i10]) * w10 + Float(src[i01]) * w01 + Float(src[i11]) * w11
                    let g = Float(src[i00 + 1]) * w00 + Float(src[i10 + 1]) * w10 + Float(src[i01 + 1]) * w01 + Float(src[i11 + 1]) * w11
                    let b = Float(src[i00 + 2]) * w00 + Float(src[i10 + 2]) * w10 + Float(src[i01 + 2]) * w01 + Float(src[i11 + 2]) * w11

                    let outIdx = dstRow + x
                    dst[outIdx] = r / 127.5 - 1.0
                    dst[planeStride + outIdx] = g / 127.5 - 1.0
                    dst[2 * planeStride + outIdx] = b / 127.5 - 1.0
                }
                // 右側パディング（clamp-to-edge）
                if vw < bw {
                    let edgeIdx = dstRow + (vw - 1)
                    let er = dst[edgeIdx]
                    let eg = dst[planeStride + edgeIdx]
                    let eb = dst[2 * planeStride + edgeIdx]
                    for x in vw..<bw {
                        let outIdx = dstRow + x
                        dst[outIdx] = er
                        dst[planeStride + outIdx] = eg
                        dst[2 * planeStride + outIdx] = eb
                    }
                }
            }
            // 下側パディング（clamp-to-edge）
            if vh < bh {
                let lastRow = (vh - 1) * bw
                for c in 0..<3 {
                    let cBase = c * planeStride
                    for y in vh..<bh {
                        memcpy(dst + cBase + y * bw, dst + cBase + lastRow, bw * MemoryLayout<Float>.stride)
                    }
                }
            }
        }
        return arr
    }

    private func extractRGB8(from image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw StudioRAFTFlowError.imageConversionFailed
        }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        let n = width * height
        for i in 0..<n {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return rgb
    }
}

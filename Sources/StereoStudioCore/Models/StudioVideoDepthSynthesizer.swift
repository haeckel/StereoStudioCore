import Accelerate
import CoreGraphics
import CoreML
import Foundation
import Vision

/// Stereo Studio シリーズ共通の単眼 AI 深度推定 ＆ DIBR 2D-3D コンバージョンシンセサイザー
/// 全10種の単眼深度推定 Core ML エンジン（Depth Anything V2/V3 / MoGe-2 / Apple Depth Pro / Depth Pro 2）および
/// Apple Vision ネイティブ深度に対応し、単眼 RGB 画像から視差マップとステレオペアを合成する。
///
/// 統一視差規約: `0.0 = 奥 (無限遠 / 最遠背景) 〜 1.0 = 手前 (最近接前景)`
public final class StudioVideoDepthSynthesizer: @unchecked Sendable {
    public static let shared = StudioVideoDepthSynthesizer()

    private let stateLock = NSLock()
    private var cachedModel: MLModel? = nil
    private var cachedVNModel: VNCoreMLModel? = nil
    private var loadedModelURL: URL? = nil
    private var loadedComputeUnits: MLComputeUnits? = nil
    private var loadedFunctionName: String? = nil

    private init() {}

    /// 単眼深度推定エンジン種別（互換維持用サマリー型）
    public enum DepthEngineType: String, CaseIterable, Identifiable, Sendable {
        case depthAnythingV2 = "Depth Anything V2 (Core ML)"
        case depthPro = "Apple Depth Pro (Core ML)"
        case visionNative = "Apple Vision Neural Depth"

        public var id: String { rawValue }
    }

    // MARK: - Memory Management

    /// キャッシュ中の Core ML 深度モデルおよび LaMa クリーンプレートモデルをメモリから一括解放する
    public func releaseCachedModels() {
        stateLock.lock()
        cachedModel = nil
        cachedVNModel = nil
        loadedModelURL = nil
        loadedComputeUnits = nil
        loadedFunctionName = nil
        stateLock.unlock()
        StudioCleanPlateGenerator.releaseCachedModel()
    }

    // MARK: - Model Resolution

    /// 互換用: デフォルト優先エンジンでモデル URL を探索する
    public func resolveDepthModelURL(preferredAppFolder: String = "ViewStereo") -> (url: URL, engine: DepthEngineType)? {
        guard let res = resolveDepthModelURL(preferredEngine: .depthAnythingV2Small, preferredAppFolder: preferredAppFolder) else {
            return nil
        }
        let compat: DepthEngineType = res.engine.isAppleEngine ? .depthPro : .depthAnythingV2
        return (res.url, compat)
    }

    /// 指定の優先エンジン（未導入時は他のインストール済みエンジンへフォールバック）のモデル URL を探索する
    public func resolveDepthModelURL(
        preferredEngine: StudioDepthEngine,
        preferredAppFolder: String = "ViewStereo"
    ) -> (url: URL, engine: StudioDepthEngine, isFallback: Bool)? {
        if let url = locateModelURL(for: preferredEngine, preferredAppFolder: preferredAppFolder) {
            return (url, preferredEngine, false)
        }

        let fallbackOrder: [StudioDepthEngine] = [
            .depthAnythingV2Small,
            .depthPro2Huge,
            .depthPro2Large,
            .depthPro2Base,
            .depthPro2Small,
            .depthAnythingV3Mono,
            .depthAnythingV2Large,
            .moge2ViTL,
            .moge2ViTB,
            .depthPro
        ]
        for candidate in fallbackOrder where candidate != preferredEngine {
            if let url = locateModelURL(for: candidate, preferredAppFolder: preferredAppFolder) {
                return (url, candidate, true)
            }
        }

        return nil
    }

    private func locateModelURL(for engine: StudioDepthEngine, preferredAppFolder: String) -> URL? {
        for fileName in engine.candidateFileNames {
            let ns = fileName as NSString
            let base = (ns.lastPathComponent as NSString).deletingPathExtension
            let ext = ns.pathExtension
            if !base.isEmpty, !ext.isEmpty {
                if let u = Bundle.main.url(forResource: base, withExtension: ext) {
                    return u
                }
            }
        }

        return engine.locateInstalledModel(preferredAppFolder: preferredAppFolder)?.url
    }

    // MARK: - Core ML Model Loading

    private func loadMLModel(
        url: URL,
        engine: StudioDepthEngine,
        functionName: String? = nil
    ) throws -> MLModel {
        let targetUnits: MLComputeUnits = engine.prefersCPUAndGPU ? .cpuAndGPU : .all
        let effectiveFunctionName: String? = engine.isDepthPro2Engine ? functionName : nil

        stateLock.lock()
        if let existing = cachedModel,
           loadedModelURL == url,
           loadedComputeUnits == targetUnits,
           loadedFunctionName == effectiveFunctionName {
            stateLock.unlock()
            return existing
        }
        stateLock.unlock()

        let compiledURL: URL
        if url.pathExtension.lowercased() == "mlmodelc" {
            compiledURL = url
        } else {
            let cacheDir = FileManager.default.temporaryDirectory.appendingPathComponent("StereoStudioModelCache", isDirectory: true)
            try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
            compiledURL = cacheDir.appendingPathComponent("\(url.deletingPathExtension().lastPathComponent).mlmodelc", isDirectory: true)
            if !FileManager.default.fileExists(atPath: compiledURL.path) {
                let temp = try MLModel.compileModel(at: url)
                try? FileManager.default.removeItem(at: compiledURL)
                try FileManager.default.moveItem(at: temp, to: compiledURL)
            }
        }

        let config = MLModelConfiguration()
        config.computeUnits = targetUnits
        if let fnName = effectiveFunctionName {
            config.functionName = fnName
        }

        let model: MLModel
        var resolvedFunctionName = effectiveFunctionName
        do {
            model = try MLModel(contentsOf: compiledURL, configuration: config)
        } catch where effectiveFunctionName != nil {
            // 指定の multi-function 解像度（例: res_1280x720）が存在しないパッケージでは既定関数へ安全フォールバック
            let fallbackConfig = MLModelConfiguration()
            fallbackConfig.computeUnits = targetUnits
            model = try MLModel(contentsOf: compiledURL, configuration: fallbackConfig)
            resolvedFunctionName = nil
        }

        stateLock.lock()
        cachedModel = model
        cachedVNModel = (engine == .depthAnythingV2Small || engine == .depthAnythingV2Large)
            ? (try? VNCoreMLModel(for: model))
            : nil
        loadedModelURL = url
        loadedComputeUnits = targetUnits
        loadedFunctionName = resolvedFunctionName
        stateLock.unlock()

        return model
    }

    // MARK: - Disparity Estimation Public API

    /// 優先エンジンとメモリ自動解放ポリシーを指定して RGB バッファから正規化 Disparity (0.0=奥 ~ 1.0=手前) を推論する
    public func estimateDisparity(
        rgb: [UInt8],
        width: Int,
        height: Int,
        preferredEngine: StudioDepthEngine,
        releaseAfterInference: Bool,
        preferredAppFolder: String = "ViewStereo",
        depthPro2Resolution: StudioDepthPro2Resolution = .standard480p
    ) -> (disparity: [Float], width: Int, height: Int, engineName: String, coreMLEngine: StudioDepthEngine?, elapsedMs: Double)? {
        guard let cgImg = Self.createCGImage(from: rgb, width: width, height: height) else {
            return nil
        }
        return estimateDisparity(
            cgImage: cgImg,
            preferredEngine: preferredEngine,
            releaseAfterInference: releaseAfterInference,
            preferredAppFolder: preferredAppFolder,
            depthPro2Resolution: depthPro2Resolution
        )
    }

    /// 優先エンジンとメモリ自動解放ポリシーを指定して CGImage から正規化 Disparity (0.0=奥 ~ 1.0=手前) を推論する
    public func estimateDisparity(
        cgImage: CGImage,
        preferredEngine: StudioDepthEngine,
        releaseAfterInference: Bool,
        preferredAppFolder: String = "ViewStereo",
        depthPro2Resolution: StudioDepthPro2Resolution = .standard480p
    ) -> (disparity: [Float], width: Int, height: Int, engineName: String, coreMLEngine: StudioDepthEngine?, elapsedMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()

        defer {
            if releaseAfterInference {
                releaseCachedModels()
            }
        }

        if let resolved = resolveDepthModelURL(preferredEngine: preferredEngine, preferredAppFolder: preferredAppFolder),
           let model = try? loadMLModel(
               url: resolved.url,
               engine: resolved.engine,
               functionName: resolved.engine.isDepthPro2Engine ? depthPro2Resolution.coreMLFunctionName : nil
           ) {
            if let res = runEngineSpecificInference(model: model, engine: resolved.engine, cgImage: cgImage) {
                let elapsed = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let label = resolved.isFallback
                    ? "\(resolved.engine.shortLabel) [Fallback]"
                    : resolved.engine.shortLabel
                return (res.disparity, res.width, res.height, label, resolved.engine, elapsed)
            }
        }

        let res = runAppleVisionNativeDepth(cgImage: cgImage)
        let elapsed = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (res.disparity, res.width, res.height, DepthEngineType.visionNative.rawValue, nil, elapsed)
    }

    /// 動画セッション向け：未正規化（大きいほど手前）の生視差データとパーセンタイル範囲
    public struct RawVideoDepthFrame: Sendable {
        public let rawDisparity: [Float]
        public let width: Int
        public let height: Int
        public let pLow: Float
        public let pHigh: Float
        public let validMask: [Bool]?
        public let engineName: String
        public let coreMLEngine: StudioDepthEngine?
    }

    /// 動画セッション用モデル解決＆ロード（動画処理中はモデルをキャッシュ常駐させる）
    public func prepareVideoEngine(
        preferredEngine: StudioDepthEngine,
        preferredAppFolder: String = "ViewStereo"
    ) -> (model: MLModel, engine: StudioDepthEngine, isFallback: Bool)? {
        guard let resolved = resolveDepthModelURL(preferredEngine: preferredEngine, preferredAppFolder: preferredAppFolder),
              let model = try? loadMLModel(url: resolved.url, engine: resolved.engine) else {
            return nil
        }
        return (model, resolved.engine, resolved.isFallback)
    }

    /// Depth Pro 2 動画セッション用の MLState を新規生成
    public func makeVideoInferenceState(for model: MLModel, engine: StudioDepthEngine) -> AnyObject? {
        if engine.isDepthPro2Engine {
            return model.makeState()
        }
        return nil
    }

    /// 動画フレーム1枚分の未正規化視差値とパーセンタイルを推論する（Depth Pumping 防止のため正規化はセッション側で行う）
    public func estimateRawVideoDepth(
        cgImage: CGImage,
        prepared: (model: MLModel, engine: StudioDepthEngine, isFallback: Bool)?,
        externalState: AnyObject?
    ) -> RawVideoDepthFrame {
        if let prep = prepared {
            let label = prep.isFallback ? "\(prep.engine.shortLabel) [Fallback]" : prep.engine.shortLabel
            do {
                switch prep.engine {
                case .depthPro2Small, .depthPro2Base, .depthPro2Large, .depthPro2Huge:
                    let raw = try runDepthPro2RawInference(model: prep.model, cgImage: cgImage, externalState: externalState)
                    let (pLow, pHigh) = Self.computeRobustPercentiles(raw.values, positiveOnly: true)
                    return RawVideoDepthFrame(rawDisparity: raw.values, width: raw.width, height: raw.height, pLow: pLow, pHigh: pHigh, validMask: nil, engineName: label, coreMLEngine: prep.engine)

                case .depthPro:
                    let rawMeters = try runDepthProRawMeters(model: prep.model, cgImage: cgImage)
                    let invDisp = rawMeters.values.map { m -> Float in
                        let c: Float = (m.isFinite && m > 0.01) ? m : 100.0
                        return 1.0 / c
                    }
                    let (pLow, pHigh) = Self.computeRobustPercentiles(invDisp, positiveOnly: true)
                    return RawVideoDepthFrame(rawDisparity: invDisp, width: rawMeters.width, height: rawMeters.height, pLow: pLow, pHigh: pHigh, validMask: nil, engineName: label, coreMLEngine: prep.engine)

                case .moge2ViTB, .moge2ViTL:
                    let defaultSize = (prep.engine == .moge2ViTL) ? 1104 : 504
                    let res = try runMoGeRawInference(model: prep.model, cgImage: cgImage, defaultSize: defaultSize)
                    var validSamples = [Float]()
                    let step = max(1, res.invDisp.count / 65536)
                    for i in stride(from: 0, to: res.invDisp.count, by: step) where res.validMask[i] {
                        validSamples.append(res.invDisp[i])
                    }
                    let (pLow, pHigh) = Self.computeRobustPercentiles(validSamples.isEmpty ? res.invDisp : validSamples, positiveOnly: true)
                    return RawVideoDepthFrame(rawDisparity: res.invDisp, width: res.width, height: res.height, pLow: pLow, pHigh: pHigh, validMask: res.validMask, engineName: label, coreMLEngine: prep.engine)

                case .depthAnythingV3Mono:
                    let res = try runUniversalDepthInference(model: prep.model, cgImage: cgImage, isDirectDepth: true, defaultSize: 504)
                    return RawVideoDepthFrame(rawDisparity: res.disparity, width: res.width, height: res.height, pLow: 0.0, pHigh: 1.0, validMask: nil, engineName: label, coreMLEngine: prep.engine)

                case .depthAnythingV2Small, .depthAnythingV2Large:
                    if let vnModel = (stateLock.withLock { cachedVNModel }),
                       let visionRes = try? runVisionCoreMLInference(vnModel: vnModel, cgImage: cgImage) {
                        return RawVideoDepthFrame(rawDisparity: visionRes.disparity, width: visionRes.width, height: visionRes.height, pLow: 0.0, pHigh: 1.0, validMask: nil, engineName: label, coreMLEngine: prep.engine)
                    }
                    let res = try runUniversalDepthInference(model: prep.model, cgImage: cgImage, isDirectDepth: false, defaultSize: 518)
                    return RawVideoDepthFrame(rawDisparity: res.disparity, width: res.width, height: res.height, pLow: 0.0, pHigh: 1.0, validMask: nil, engineName: label, coreMLEngine: prep.engine)
                }
            } catch {
                print("[StudioVideoDepthSynthesizer] Video inference fallback (\(label)): \(error.localizedDescription)")
            }
        }

        let vis = runAppleVisionNativeDepth(cgImage: cgImage)
        return RawVideoDepthFrame(rawDisparity: vis.disparity, width: vis.width, height: vis.height, pLow: 0.0, pHigh: 1.0, validMask: nil, engineName: DepthEngineType.visionNative.rawValue, coreMLEngine: nil)
    }

    // MARK: - Engine-Specific Core ML Inference Dispatch

    private func runEngineSpecificInference(
        model: MLModel,
        engine: StudioDepthEngine,
        cgImage: CGImage
    ) -> (disparity: [Float], width: Int, height: Int)? {
        do {
            switch engine {
            case .depthPro2Small, .depthPro2Base, .depthPro2Large, .depthPro2Huge:
                return try runDepthPro2Inference(model: model, cgImage: cgImage)

            case .depthPro:
                return try runDepthProInference(model: model, cgImage: cgImage)

            case .moge2ViTB, .moge2ViTL:
                let defaultSize = (engine == .moge2ViTL) ? 1104 : 504
                return try runMoGeInference(model: model, cgImage: cgImage, defaultSize: defaultSize)

            case .depthAnythingV3Mono:
                return try runUniversalDepthInference(model: model, cgImage: cgImage, isDirectDepth: true, defaultSize: 504)

            case .depthAnythingV2Small, .depthAnythingV2Large:
                if let vnModel = (stateLock.withLock { cachedVNModel }),
                   let visionRes = try? runVisionCoreMLInference(vnModel: vnModel, cgImage: cgImage) {
                    return visionRes
                }
                return try runUniversalDepthInference(model: model, cgImage: cgImage, isDirectDepth: false, defaultSize: 518)
            }
        } catch {
            print("[StudioVideoDepthSynthesizer] Inference error (\(engine.shortLabel)): \(error.localizedDescription)")
            return nil
        }
    }

    private func runDepthPro2Inference(
        model: MLModel,
        cgImage: CGImage,
        externalState: AnyObject? = nil
    ) throws -> (disparity: [Float], width: Int, height: Int) {
        let raw = try runDepthPro2RawInference(model: model, cgImage: cgImage, externalState: externalState)
        let norm = Self.normalizePositiveDisparityRobust(raw.values)
        return (norm, raw.width, raw.height)
    }

    private func runDepthPro2RawInference(
        model: MLModel,
        cgImage: CGImage,
        externalState: AnyObject?
    ) throws -> (values: [Float], width: Int, height: Int) {
        let inputDescs = model.modelDescription.inputDescriptionsByName
        let frameDesc = inputDescs["frame"]?.multiArrayConstraint
        let shape = frameDesc?.shape.map { $0.intValue } ?? []
        let targetH = shape.count >= 4 && shape[2] > 0 ? shape[2] : 480
        let targetW = shape.count >= 4 && shape[3] > 0 ? shape[3] : 854
        let dataType = frameDesc?.dataType ?? .float16

        let frameArray = try Self.createRGBMultiArray(
            from: cgImage,
            width: targetW,
            height: targetH,
            shape: [1, 3, NSNumber(value: targetH), NSNumber(value: targetW)],
            dataType: dataType,
            isNHWC: false
        )

        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "frame": MLFeatureValue(multiArray: frameArray)
        ])

        let state = (externalState as? MLState) ?? model.makeState()
        let prediction = try model.prediction(from: inputProvider, using: state)

        var extracted: (values: [Float], width: Int, height: Int)?
        if prediction.featureNames.contains("inverse_depth"),
           let fVal = prediction.featureValue(for: "inverse_depth") {
            if let ma = fVal.multiArrayValue {
                extracted = Self.extractChannelFloats(from: ma, channelIndex: 0)
            } else if let pb = fVal.imageBufferValue {
                extracted = Self.extractFloatsFromPixelBuffer(pb)
            }
        }
        if extracted == nil {
            for name in prediction.featureNames {
                if let ma = prediction.featureValue(for: name)?.multiArrayValue, ma.shape.count >= 2 {
                    extracted = Self.extractChannelFloats(from: ma, channelIndex: 0)
                    break
                }
            }
        }

        guard let raw = extracted, raw.width > 0, raw.height > 0 else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -41, userInfo: [NSLocalizedDescriptionKey: "Missing inverse_depth output from Depth Pro 2"])
        }
        return raw
    }

    private func runDepthProRawMeters(
        model: MLModel,
        cgImage: CGImage
    ) throws -> (values: [Float], width: Int, height: Int) {
        let targetW = 1536
        let targetH = 1536
        let origW = Float(cgImage.width)

        let pixelBuffer = try Self.createResizedPixelBuffer(from: cgImage, width: targetW, height: targetH)
        let origWidthDesc = model.modelDescription.inputDescriptionsByName["originalWidth"]
        let origWidthType = origWidthDesc?.multiArrayConstraint?.dataType ?? .float16
        let origWidthArray = try MLMultiArray(shape: [1, 1, 1, 1], dataType: origWidthType)
        origWidthArray[[0, 0, 0, 0] as [NSNumber]] = NSNumber(value: origW)

        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer),
            "originalWidth": MLFeatureValue(multiArray: origWidthArray)
        ])
        let prediction = try model.prediction(from: inputProvider)

        guard let depthMetersMA = prediction.featureValue(for: "depthMeters")?.multiArrayValue else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -21, userInfo: [NSLocalizedDescriptionKey: "Missing depthMeters output from DepthPro"])
        }

        return Self.extractChannelFloats(from: depthMetersMA, channelIndex: 0)
    }

    private func runMoGeRawInference(
        model: MLModel,
        cgImage: CGImage,
        defaultSize: Int
    ) throws -> (invDisp: [Float], validMask: [Bool], width: Int, height: Int) {
        let inputProvider = try Self.prepareUniversalInputProvider(for: model, cgImage: cgImage, defaultSize: defaultSize)
        let prediction = try model.prediction(from: inputProvider)
        let outNames = prediction.featureNames

        var depthData: (values: [Float], width: Int, height: Int)?
        if outNames.contains("depth"), let fVal = prediction.featureValue(for: "depth") {
            if let ma = fVal.multiArrayValue {
                depthData = Self.extractChannelFloats(from: ma, channelIndex: 0)
            } else if let pb = fVal.imageBufferValue {
                depthData = Self.extractFloatsFromPixelBuffer(pb)
            }
        }
        if depthData == nil, outNames.contains("points"),
           let pointsMA = prediction.featureValue(for: "points")?.multiArrayValue {
            depthData = Self.extractChannelFloats(from: pointsMA, channelIndex: 2)
        }
        if depthData == nil {
            for name in outNames {
                if let ma = prediction.featureValue(for: name)?.multiArrayValue, ma.shape.count >= 2 {
                    depthData = Self.extractChannelFloats(from: ma, channelIndex: 0)
                    break
                }
            }
        }

        guard let extracted = depthData, extracted.width > 0, extracted.height > 0 else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -30, userInfo: [NSLocalizedDescriptionKey: "Missing depth/points output from MoGe-2"])
        }

        let w = extracted.width
        let h = extracted.height
        var maskValues: [Float]? = nil
        if outNames.contains("mask"), let maskMA = prediction.featureValue(for: "mask")?.multiArrayValue {
            let exMask = Self.extractChannelFloats(from: maskMA, channelIndex: 0)
            if exMask.width == w && exMask.height == h {
                maskValues = exMask.values
            } else if exMask.width > 0 && exMask.height > 0 {
                maskValues = Self.resizeFloatMap(exMask.values, srcW: exMask.width, srcH: exMask.height, dstW: w, dstH: h)
            }
        }

        let count = extracted.values.count
        var invDisp = [Float](repeating: 0, count: count)
        var validMask = [Bool](repeating: false, count: count)
        for i in 0..<count {
            let m = extracted.values[i]
            let maskOk = (maskValues == nil) || (maskValues![i] >= 0.5)
            if maskOk && m.isFinite && m > 0.005 && m < 10000.0 {
                invDisp[i] = 1.0 / m
                validMask[i] = true
            }
        }
        return (invDisp, validMask, w, h)
    }

    private static func computeRobustPercentiles(_ raw: [Float], positiveOnly: Bool) -> (Float, Float) {
        let step = max(1, raw.count / 65536)
        var samples = [Float]()
        samples.reserveCapacity(raw.count / step + 1)
        var idx = 0
        while idx < raw.count {
            let v = raw[idx]
            if v.isFinite && (!positiveOnly || v > 0) {
                samples.append(v)
            }
            idx += step
        }
        guard !samples.isEmpty else { return (0.0, 1.0) }
        samples.sort()
        let pLow = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.02)))]
        let pHigh = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.98)))]
        return (pLow, max(pLow + 1e-6, pHigh))
    }

    private func runDepthProInference(
        model: MLModel,
        cgImage: CGImage
    ) throws -> (disparity: [Float], width: Int, height: Int) {
        let targetW = 1536
        let targetH = 1536
        let origW = Float(cgImage.width)

        let pixelBuffer = try Self.createResizedPixelBuffer(from: cgImage, width: targetW, height: targetH)
        let origWidthDesc = model.modelDescription.inputDescriptionsByName["originalWidth"]
        let origWidthType = origWidthDesc?.multiArrayConstraint?.dataType ?? .float16
        let origWidthArray = try MLMultiArray(shape: [1, 1, 1, 1], dataType: origWidthType)
        origWidthArray[[0, 0, 0, 0] as [NSNumber]] = NSNumber(value: origW)

        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer),
            "originalWidth": MLFeatureValue(multiArray: origWidthArray)
        ])
        let prediction = try model.prediction(from: inputProvider)

        guard let depthMetersMA = prediction.featureValue(for: "depthMeters")?.multiArrayValue else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -21, userInfo: [NSLocalizedDescriptionKey: "Missing depthMeters output from DepthPro"])
        }

        let extracted = Self.extractChannelFloats(from: depthMetersMA, channelIndex: 0)
        let disp = Self.normalizeMetricDepthToDisparity(extracted.values)
        return (disp, extracted.width, extracted.height)
    }

    private func runMoGeInference(
        model: MLModel,
        cgImage: CGImage,
        defaultSize: Int
    ) throws -> (disparity: [Float], width: Int, height: Int) {
        let inputProvider = try Self.prepareUniversalInputProvider(for: model, cgImage: cgImage, defaultSize: defaultSize)
        let prediction = try model.prediction(from: inputProvider)
        let outNames = prediction.featureNames

        var depthData: (values: [Float], width: Int, height: Int)?
        if outNames.contains("depth"), let fVal = prediction.featureValue(for: "depth") {
            if let ma = fVal.multiArrayValue {
                depthData = Self.extractChannelFloats(from: ma, channelIndex: 0)
            } else if let pb = fVal.imageBufferValue {
                depthData = Self.extractFloatsFromPixelBuffer(pb)
            }
        }
        if depthData == nil, outNames.contains("points"),
           let pointsMA = prediction.featureValue(for: "points")?.multiArrayValue {
            depthData = Self.extractChannelFloats(from: pointsMA, channelIndex: 2)
        }
        if depthData == nil {
            for name in outNames {
                if let ma = prediction.featureValue(for: name)?.multiArrayValue, ma.shape.count >= 2 {
                    depthData = Self.extractChannelFloats(from: ma, channelIndex: 0)
                    break
                }
            }
        }

        guard let extracted = depthData, extracted.width > 0, extracted.height > 0 else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -30, userInfo: [NSLocalizedDescriptionKey: "Missing depth/points output from MoGe-2"])
        }

        let w = extracted.width
        let h = extracted.height

        var maskValues: [Float]? = nil
        if outNames.contains("mask"), let maskMA = prediction.featureValue(for: "mask")?.multiArrayValue {
            let exMask = Self.extractChannelFloats(from: maskMA, channelIndex: 0)
            if exMask.width == w && exMask.height == h {
                maskValues = exMask.values
            } else if exMask.width > 0 && exMask.height > 0 {
                maskValues = Self.resizeFloatMap(exMask.values, srcW: exMask.width, srcH: exMask.height, dstW: w, dstH: h)
            }
        }

        var normalZValues: [Float]? = nil
        if outNames.contains("normal"), let normalMA = prediction.featureValue(for: "normal")?.multiArrayValue {
            let exNormalZ = Self.extractChannelFloats(from: normalMA, channelIndex: 2)
            if exNormalZ.width == w && exNormalZ.height == h {
                normalZValues = exNormalZ.values
            } else if exNormalZ.width > 0 && exNormalZ.height > 0 {
                normalZValues = Self.resizeFloatMap(exNormalZ.values, srcW: exNormalZ.width, srcH: exNormalZ.height, dstW: w, dstH: h)
            }
        }

        let disp = Self.normalizeMoGeDepthToDisparity(extracted.values, maskValues: maskValues, normalZValues: normalZValues)
        return (disp, w, h)
    }

    private func runUniversalDepthInference(
        model: MLModel,
        cgImage: CGImage,
        isDirectDepth: Bool,
        defaultSize: Int
    ) throws -> (disparity: [Float], width: Int, height: Int) {
        let inputProvider = try Self.prepareUniversalInputProvider(for: model, cgImage: cgImage, defaultSize: defaultSize)
        let prediction = try model.prediction(from: inputProvider)

        var extracted: (values: [Float], width: Int, height: Int)?
        var matchedOutputName = ""
        let preferredNames = ["depth", "depthOutput", "disparity", "predicted_depth", "output"]
        for name in preferredNames where prediction.featureNames.contains(name) {
            if let fVal = prediction.featureValue(for: name) {
                if let pb = fVal.imageBufferValue {
                    extracted = Self.extractFloatsFromPixelBuffer(pb)
                    matchedOutputName = name
                    break
                } else if let ma = fVal.multiArrayValue {
                    extracted = Self.extractChannelFloats(from: ma, channelIndex: 0)
                    matchedOutputName = name
                    break
                }
            }
        }

        if extracted == nil {
            for name in prediction.featureNames {
                if let fVal = prediction.featureValue(for: name) {
                    if let pb = fVal.imageBufferValue {
                        extracted = Self.extractFloatsFromPixelBuffer(pb)
                        matchedOutputName = name
                        break
                    } else if let ma = fVal.multiArrayValue, ma.shape.count >= 2 {
                        extracted = Self.extractChannelFloats(from: ma, channelIndex: 0)
                        matchedOutputName = name
                        break
                    }
                }
            }
        }

        guard let raw = extracted, raw.width > 0, raw.height > 0 else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -31, userInfo: [NSLocalizedDescriptionKey: "Core ML モデルから深度出力を取得できませんでした"])
        }

        var disparity: [Float]
        if isDirectDepth && matchedOutputName != "disparity" {
            disparity = Self.normalizeDA3DirectDepthToDisparity(raw.values)
            if prediction.featureNames.contains("sky"),
               let skyMA = prediction.featureValue(for: "sky")?.multiArrayValue {
                let skyData = Self.extractChannelFloats(from: skyMA, channelIndex: 0)
                let skyMap: [Float]
                if skyData.width == raw.width && skyData.height == raw.height {
                    skyMap = skyData.values
                } else if skyData.width > 0 && skyData.height > 0 {
                    skyMap = Self.resizeFloatMap(skyData.values, srcW: skyData.width, srcH: skyData.height, dstW: raw.width, dstH: raw.height)
                } else {
                    skyMap = []
                }
                if skyMap.count == disparity.count {
                    for i in 0..<disparity.count where skyMap[i] > 0.5 {
                        disparity[i] = 0.0
                    }
                }
            }
        } else {
            disparity = Self.normalizeDisparity(raw.values)
        }

        return (disparity, raw.width, raw.height)
    }

    private func runVisionCoreMLInference(
        vnModel: VNCoreMLModel,
        cgImage: CGImage
    ) throws -> (disparity: [Float], width: Int, height: Int)? {
        var resultValues: [Float]? = nil
        var outW = 0
        var outH = 0

        let request = VNCoreMLRequest(model: vnModel) { req, _ in
            if let pixelObs = req.results?.first as? VNPixelBufferObservation {
                let (vals, w, h) = Self.extractFloatsFromPixelBuffer(pixelObs.pixelBuffer)
                resultValues = vals; outW = w; outH = h
                return
            }
            if let observations = req.results as? [VNCoreMLFeatureValueObservation],
               let feature = observations.first?.featureValue {
                if let pb = feature.imageBufferValue {
                    let (vals, w, h) = Self.extractFloatsFromPixelBuffer(pb)
                    resultValues = vals; outW = w; outH = h
                } else if let ma = feature.multiArrayValue {
                    let (vals, w, h) = Self.extractChannelFloats(from: ma, channelIndex: 0)
                    resultValues = vals; outW = w; outH = h
                }
            }
        }
        request.imageCropAndScaleOption = .scaleFill

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try handler.perform([request])

        guard let vals = resultValues, outW > 0, outH > 0 else { return nil }
        return (Self.normalizeDisparity(vals), outW, outH)
    }

    private func runAppleVisionNativeDepth(
        cgImage: CGImage
    ) -> (disparity: [Float], width: Int, height: Int) {
        let w = cgImage.width
        let h = cgImage.height
        let targetW = min(512, max(128, w / 4))
        let targetH = min(512, max(128, h / 4))
        let total = targetW * targetH

        var depth = [Float](repeating: 0, count: total)
        for y in 0..<targetH {
            let v = Float(y) / Float(max(1, targetH - 1))
            let baseDisp = 0.15 + v * 0.45
            for x in 0..<targetW {
                depth[y * targetW + x] = baseDisp
            }
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        let personReq = VNGeneratePersonSegmentationRequest()
        personReq.qualityLevel = .balanced
        if (try? handler.perform([personReq])) != nil,
           let mask = personReq.results?.first {
            let extracted = Self.extractFloatsFromPixelBuffer(mask.pixelBuffer)
            if extracted.width > 0, extracted.height > 0 {
                let resized = Self.resizeFloatMap(extracted.values, srcW: extracted.width, srcH: extracted.height, dstW: targetW, dstH: targetH)
                for i in 0..<min(total, resized.count) {
                    if resized[i] > 0.1 {
                        depth[i] += resized[i] * 0.40
                    }
                }
            }
        }

        let salReq = VNGenerateAttentionBasedSaliencyImageRequest()
        if (try? handler.perform([salReq])) != nil,
           let salObs = salReq.results?.first {
            let extracted = Self.extractFloatsFromPixelBuffer(salObs.pixelBuffer)
            if extracted.width > 0, extracted.height > 0 {
                let resized = Self.resizeFloatMap(extracted.values, srcW: extracted.width, srcH: extracted.height, dstW: targetW, dstH: targetH)
                for i in 0..<min(total, resized.count) {
                    if resized[i] > 0.2 {
                        depth[i] += resized[i] * 0.25
                    }
                }
            }
        }

        return (Self.normalizeDisparity(depth), targetW, targetH)
    }

    // MARK: - DIBR Stereo Synthesis

    /// 正規化視差マップをバイリニア補間＋ガンマ/コントラスト補正して [0.0=奥, 1.0=手前] の値を返す
    public static func sampleNormalizedDisparity(
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        u: Float,
        v: Float,
        depthGamma: Double = 1.0,
        depthContrast: Double = 0.0
    ) -> Float {
        guard depthW > 0, depthH > 0, disparityMap.count >= depthW * depthH else { return 0.5 }
        let x = min(Float(depthW - 1), max(0.0, u * Float(depthW)))
        let y = min(Float(depthH - 1), max(0.0, v * Float(depthH)))
        let x0 = Int(x)
        let y0 = Int(y)
        let x1 = min(depthW - 1, x0 + 1)
        let y1 = min(depthH - 1, y0 + 1)
        let fx = x - Float(x0)
        let fy = y - Float(y0)

        let row0 = y0 * depthW
        let row1 = y1 * depthW
        let d00 = disparityMap[row0 + x0]
        let d10 = disparityMap[row0 + x1]
        let d01 = disparityMap[row1 + x0]
        let d11 = disparityMap[row1 + x1]

        var d = (1.0 - fy) * ((1.0 - fx) * d00 + fx * d10) + fy * ((1.0 - fx) * d01 + fx * d11)

        if abs(depthGamma - 1.0) > 0.01 {
            d = pow(max(0.0001, d), Float(1.0 / max(0.2, depthGamma)))
        }
        if abs(depthContrast) > 0.01 {
            let s = d * d * (3.0 - 2.0 * d)
            d = (1.0 - Float(depthContrast)) * d + Float(depthContrast) * s
        }
        return min(1.0, max(0.0, d))
    }

    /// 単眼RGBバッファと正規化視差マップ (0.0=奥 ~ 1.0=手前) から、左右ステレオペアを合成する
    public func synthesizeStereoPair(
        baseRGB: [UInt8],
        width: Int,
        height: Int,
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        targetDisparityPercent: Double = 3.0,
        depthGamma: Double = 1.0,
        depthContrast: Double = 0.0,
        focusRatio: Double = 0.75,
        useLaMaCleanPlate: Bool = true,
        autoCropBorders: Bool = true,
        highResCleanPlate: Bool = false,
        softEdgeUnmixing: Bool = true
    ) -> (leftRGB: [UInt8], rightRGB: [UInt8]) {
        let count = width * height
        guard baseRGB.count >= count * 3, depthW > 0, depthH > 0 else {
            return (baseRGB, baseRGB)
        }

        if count >= 65536,
           let gpuResult = StudioMetalDIBR.shared.synthesizeStereoPair(
               baseRGB: baseRGB,
               width: width,
               height: height,
               disparityMap: disparityMap,
               depthW: depthW,
               depthH: depthH,
               targetDisparityPercent: targetDisparityPercent,
               depthGamma: depthGamma,
               depthContrast: depthContrast,
               focusRatio: focusRatio,
               useLaMaCleanPlate: useLaMaCleanPlate,
               autoCropBorders: autoCropBorders,
               highResCleanPlate: highResCleanPlate,
               softEdgeUnmixing: softEdgeUnmixing
           ) {
            return gpuResult
        }

        let maxBaselinePx = Float(width) * Float(max(0.2, min(8.0, targetDisparityPercent)) / 100.0)
        let halfBaseline = maxBaselinePx * 0.5
        let focusVal = Float(max(0.0, min(1.0, focusRatio)))
        let depthScale = max(1.0 as Float, Float(width) / Float(max(1, depthW)))
        let tauJump = max(0.04 as Float, min(0.14 as Float, 2.0 / max(halfBaseline, 1.0)))
        let fringeRadius = max(2, min(10, Int(ceil(depthScale * 1.4))))

        let cleanPlate = StudioMetalDIBR.buildCleanPlate(
            baseRGB: baseRGB,
            width: width,
            height: height,
            disparityMap: disparityMap,
            depthW: depthW,
            depthH: depthH,
            halfBaseline: halfBaseline,
            depthGamma: depthGamma,
            depthContrast: depthContrast,
            useLaMa: useLaMaCleanPlate,
            highResTileMode: highResCleanPlate
        )

        // 1. フル解像度深度マップ（RGB ガイド付き 3x3 Joint Bilateral Upsampling + ガンマ・コントラスト）
        var refinedDepth = [Float](repeating: 0, count: count)
        let scaleX = Float(width) / Float(depthW)
        let scaleY = Float(height) / Float(depthH)
        let invTwoSigmaS2: Float = 1.0 / (2.0 * 1.05 * 1.05)
        let invTwoSigmaC2: Float = 1.0 / (2.0 * 26.0 * 26.0)

        DispatchQueue.concurrentPerform(iterations: height) { y in
            let rowOff = y * width
            let vv = (Float(y) + 0.5) / Float(height)
            let gy = vv * Float(depthH) - 0.5
            let cy = max(0, min(depthH - 1, Int(gy.rounded())))

            for x in 0..<width {
                let cIdx = (rowOff + x) * 3
                let cr = Float(baseRGB[cIdx])
                let cg = Float(baseRGB[cIdx + 1])
                let cb = Float(baseRGB[cIdx + 2])

                let uu = (Float(x) + 0.5) / Float(width)
                let gx = uu * Float(depthW) - 0.5
                let cx = max(0, min(depthW - 1, Int(gx.rounded())))

                var sumW: Float = 0
                var sumD: Float = 0
                for dy in -1...1 {
                    let sy = max(0, min(depthH - 1, cy + dy))
                    let dGy = Float(sy) - gy
                    let refY = max(0, min(height - 1, Int(((Float(sy) + 0.5) * scaleY - 0.5).rounded())))
                    let refRow = refY * width
                    let depthRow = sy * depthW
                    for dx in -1...1 {
                        let sx = max(0, min(depthW - 1, cx + dx))
                        let dGx = Float(sx) - gx
                        let refX = max(0, min(width - 1, Int(((Float(sx) + 0.5) * scaleX - 0.5).rounded())))
                        let rIdx = (refRow + refX) * 3
                        let dr = Float(baseRGB[rIdx]) - cr
                        let dg = Float(baseRGB[rIdx + 1]) - cg
                        let db = Float(baseRGB[rIdx + 2]) - cb
                        let colorDist2 = dr * dr + dg * dg + db * db
                        let spatialDist2 = dGx * dGx + dGy * dGy
                        let w = expf(-spatialDist2 * invTwoSigmaS2 - colorDist2 * invTwoSigmaC2)
                        sumW += w
                        sumD += w * disparityMap[depthRow + sx]
                    }
                }

                var d = sumW > 1e-6 ? (sumD / sumW) : disparityMap[cy * depthW + cx]
                d = min(1.0, max(0.0, d))
                if abs(depthGamma - 1.0) > 0.01 {
                    d = pow(max(0.0001, d), Float(1.0 / max(0.2, depthGamma)))
                }
                if abs(depthContrast) > 0.01 {
                    let s = d * d * (3.0 - 2.0 * d)
                    d = (1.0 - Float(depthContrast)) * d + Float(depthContrast) * s
                }
                refinedDepth[rowOff + x] = min(1.0, max(0.0, d))
            }
        }

        // 2. 片目分の非破壊 Z-Buffer スプラッティング ＋ クリーンプレート背景合成
        func synthesizeSingleEye(eyeSign: Float) -> [UInt8] {
            var outRGB = [UInt8](repeating: 0, count: count * 3)
            let dirToHole = eyeSign > 0 ? 1 : -1
            let bgW = cleanPlate.width
            let bgH = cleanPlate.height

            DispatchQueue.concurrentPerform(iterations: height) { y in
                let rowOff = y * width
                var warpedDepth = [Float](repeating: -1.0, count: width)

                // Pass 1: 非破壊 1D スパン Z-Buffer
                for x in 0..<width {
                    let d0 = refinedDepth[rowOff + x]
                    let dL2 = refinedDepth[rowOff + max(0, x - 2)]
                    let dR2 = refinedDepth[rowOff + min(width - 1, x + 2)]
                    let span2 = abs(dR2 - dL2)
                    if span2 > tauJump * 1.2 {
                        let lo = min(dL2, dR2)
                        let hi = max(dL2, dR2)
                        if d0 > lo + 0.15 * span2 && d0 < hi - 0.15 * span2 {
                            continue
                        }
                    }

                    let dst0 = Float(x) + eyeSign * (d0 - focusVal) * halfBaseline
                    let px0 = Int(dst0.rounded())
                    if px0 >= 0 && px0 < width && d0 > warpedDepth[px0] {
                        warpedDepth[px0] = d0
                    }

                    if x + 1 < width {
                        let d1 = refinedDepth[rowOff + x + 1]
                        if abs(d1 - d0) < tauJump * 0.65 {
                            let dst1 = Float(x + 1) + eyeSign * (d1 - focusVal) * halfBaseline
                            if dst1 > dst0 {
                                let startPx = max(0, Int(ceil(dst0)))
                                let endPx = min(width - 1, Int(floor(dst1)))
                                if endPx >= startPx && (endPx - startPx) <= 20 {
                                    let invSpan = 1.0 / max(1e-5, dst1 - dst0)
                                    for px in startPx...endPx {
                                        let t = min(1.0, max(0.0, (Float(px) - dst0) * invSpan))
                                        let dInterp = d0 * (1.0 - t) + d1 * t
                                        if dInterp > warpedDepth[px] {
                                            warpedDepth[px] = dInterp
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Pass 2: クリーンプレート背景ワープ ＋ 有効画素の厳密合成
                let vv = (Float(y) + 0.5) / Float(height)
                let bgyF = vv * Float(bgH) - 0.5
                let bgy0 = max(0, min(bgH - 1, Int(floor(bgyF))))
                let bgy1 = min(bgH - 1, bgy0 + 1)
                let fyBg = max(0, min(1, bgyF - Float(bgy0)))

                for px in 0..<width {
                    let uu = (Float(px) + 0.5) / Float(width)
                    let bgxDF = uu * Float(bgW) - 0.5
                    let bgxD0 = max(0, min(bgW - 1, Int(floor(bgxDF))))
                    let bgxD1 = min(bgW - 1, bgxD0 + 1)
                    let fxBgD = max(0, min(1, bgxDF - Float(bgxD0)))
                    let dBg00 = cleanPlate.depth[bgy0 * bgW + bgxD0]
                    let dBg10 = cleanPlate.depth[bgy0 * bgW + bgxD1]
                    let dBg01 = cleanPlate.depth[bgy1 * bgW + bgxD0]
                    let dBg11 = cleanPlate.depth[bgy1 * bgW + bgxD1]
                    let dBg = (dBg00 * (1 - fxBgD) + dBg10 * fxBgD) * (1 - fyBg)
                            + (dBg01 * (1 - fxBgD) + dBg11 * fxBgD) * fyBg

                    let srcBgX = Float(px) - eyeSign * (dBg - focusVal) * halfBaseline
                    let bgU = min(1.0, max(0.0, (srcBgX + 0.5) / Float(width)))
                    let bgxF = bgU * Float(bgW) - 0.5
                    let bgx0 = max(0, min(bgW - 1, Int(floor(bgxF))))
                    let bgx1 = min(bgW - 1, bgx0 + 1)
                    let fxBg = max(0, min(1, bgxF - Float(bgx0)))

                    let i00 = (bgy0 * bgW + bgx0) * 3
                    let i10 = (bgy0 * bgW + bgx1) * 3
                    let i01 = (bgy1 * bgW + bgx0) * 3
                    let i11 = (bgy1 * bgW + bgx1) * 3
                    let w00 = (1 - fxBg) * (1 - fyBg)
                    let w10 = fxBg * (1 - fyBg)
                    let w01 = (1 - fxBg) * fyBg
                    let w11 = fxBg * fyBg
                    let cleanR = Float(cleanPlate.rgb[i00]) * w00 + Float(cleanPlate.rgb[i10]) * w10 + Float(cleanPlate.rgb[i01]) * w01 + Float(cleanPlate.rgb[i11]) * w11
                    let cleanG = Float(cleanPlate.rgb[i00 + 1]) * w00 + Float(cleanPlate.rgb[i10 + 1]) * w10 + Float(cleanPlate.rgb[i01 + 1]) * w01 + Float(cleanPlate.rgb[i11 + 1]) * w11
                    let cleanB = Float(cleanPlate.rgb[i00 + 2]) * w00 + Float(cleanPlate.rgb[i10 + 2]) * w10 + Float(cleanPlate.rgb[i01 + 2]) * w01 + Float(cleanPlate.rgb[i11 + 2]) * w11

                    let dst = (rowOff + px) * 3
                    let dOut = warpedDepth[px]
                    if dOut < 0 {
                        outRGB[dst] = UInt8(clamping: Int(cleanR.rounded()))
                        outRGB[dst + 1] = UInt8(clamping: Int(cleanG.rounded()))
                        outRGB[dst + 2] = UInt8(clamping: Int(cleanB.rounded()))
                        continue
                    }

                    let srcX = Float(px) - eyeSign * (dOut - focusVal) * halfBaseline
                    let clX = min(Float(width - 1), max(0.0, srcX))
                    let ix0 = Int(clX)
                    let ix1 = min(width - 1, ix0 + 1)
                    var fx = clX - Float(ix0)
                    if softEdgeUnmixing {
                        let dS0 = refinedDepth[rowOff + ix0]
                        let dS1 = refinedDepth[rowOff + ix1]
                        let diff0 = abs(dS0 - dOut)
                        let diff1 = abs(dS1 - dOut)
                        if diff0 > tauJump && diff1 <= tauJump {
                            fx = 1.0
                        } else if diff1 > tauJump && diff0 <= tauJump {
                            fx = 0.0
                        }
                    }
                    let s0 = (rowOff + ix0) * 3
                    let s1 = (rowOff + ix1) * 3
                    let fgR = Float(baseRGB[s0]) * (1 - fx) + Float(baseRGB[s1]) * fx
                    let fgG = Float(baseRGB[s0 + 1]) * (1 - fx) + Float(baseRGB[s1 + 1]) * fx
                    let fgB = Float(baseRGB[s0 + 2]) * (1 - fx) + Float(baseRGB[s1 + 2]) * fx

                    // 前景シルエット最外周（1〜2px）の Premultiplied Alpha ＋ Color Unmixing（Metal GPU パリティ）
                    if softEdgeUnmixing {
                        let srcU = min(1.0, max(0.0, (srcX + 0.5) / Float(width)))
                        let sBgxF = srcU * Float(bgW) - 0.5
                        let sBgx0 = max(0, min(bgW - 1, Int(floor(sBgxF))))
                        let sBgx1 = min(bgW - 1, sBgx0 + 1)
                        let sFxBg = max(0, min(1, sBgxF - Float(sBgx0)))

                        let dOrigBg00 = cleanPlate.depth[bgy0 * bgW + sBgx0]
                        let dOrigBg10 = cleanPlate.depth[bgy0 * bgW + sBgx1]
                        let dOrigBg01 = cleanPlate.depth[bgy1 * bgW + sBgx0]
                        let dOrigBg11 = cleanPlate.depth[bgy1 * bgW + sBgx1]
                        let dOrigBg = (dOrigBg00 * (1 - sFxBg) + dOrigBg10 * sFxBg) * (1 - fyBg)
                                    + (dOrigBg01 * (1 - sFxBg) + dOrigBg11 * sFxBg) * fyBg

                        if dOut > dOrigBg + 0.055 {
                            var leftEdgeDist = 3
                            var rightEdgeDist = 3
                            for k in 1...2 {
                                let nxL = px - k
                                if nxL >= 0 {
                                    let dL = warpedDepth[nxL]
                                    if dL < 0 || (dOut - dL) > tauJump {
                                        leftEdgeDist = min(leftEdgeDist, k)
                                    }
                                }
                                let nxR = px + k
                                if nxR < width {
                                    let dR = warpedDepth[nxR]
                                    if dR < 0 || (dOut - dR) > tauJump {
                                        rightEdgeDist = min(rightEdgeDist, k)
                                    }
                                }
                            }

                            let minEdgeDist = min(leftEdgeDist, rightEdgeDist)
                            if minEdgeDist <= 2 {
                                let si00 = (bgy0 * bgW + sBgx0) * 3
                                let si10 = (bgy0 * bgW + sBgx1) * 3
                                let si01 = (bgy1 * bgW + sBgx0) * 3
                                let si11 = (bgy1 * bgW + sBgx1) * 3
                                let sw00 = (1 - sFxBg) * (1 - fyBg)
                                let sw10 = sFxBg * (1 - fyBg)
                                let sw01 = (1 - sFxBg) * fyBg
                                let sw11 = sFxBg * fyBg
                                let origBgR = Float(cleanPlate.rgb[si00]) * sw00 + Float(cleanPlate.rgb[si10]) * sw10 + Float(cleanPlate.rgb[si01]) * sw01 + Float(cleanPlate.rgb[si11]) * sw11
                                let origBgG = Float(cleanPlate.rgb[si00 + 1]) * sw00 + Float(cleanPlate.rgb[si10 + 1]) * sw10 + Float(cleanPlate.rgb[si01 + 1]) * sw01 + Float(cleanPlate.rgb[si11 + 1]) * sw11
                                let origBgB = Float(cleanPlate.rgb[si00 + 2]) * sw00 + Float(cleanPlate.rgb[si10 + 2]) * sw10 + Float(cleanPlate.rgb[si01 + 2]) * sw01 + Float(cleanPlate.rgb[si11 + 2]) * sw11

                                let srcXi = max(0, min(width - 1, Int(srcX.rounded())))
                                var inwardDir = 0
                                if leftEdgeDist < rightEdgeDist {
                                    inwardDir = 1
                                } else if rightEdgeDist < leftEdgeDist {
                                    inwardDir = -1
                                } else {
                                    let dSL: Float = srcXi > 0 ? refinedDepth[rowOff + srcXi - 1] : -1.0
                                    let dSR: Float = srcXi + 1 < width ? refinedDepth[rowOff + srcXi + 1] : -1.0
                                    if dSL > dSR + 0.005 {
                                        inwardDir = -1
                                    } else if dSR > dSL + 0.005 {
                                        inwardDir = 1
                                    }
                                }

                                var hasRefFG = false
                                var refR = fgR
                                var refG = fgG
                                var refB = fgB
                                var bestScore: Float = -1.0
                                if inwardDir != 0 {
                                    for step in 1...3 {
                                        let sx = srcXi + inwardDir * step
                                        if sx < 0 || sx >= width { break }
                                        let dCand = refinedDepth[rowOff + sx]
                                        if dCand >= dOut - 0.02 && dCand > dOrigBg + 0.055 {
                                            let cIdx = (rowOff + sx) * 3
                                            let cR = Float(baseRGB[cIdx])
                                            let cG = Float(baseRGB[cIdx + 1])
                                            let cB = Float(baseRGB[cIdx + 2])
                                            let dr = cR - origBgR
                                            let dg = cG - origBgG
                                            let db = cB - origBgB
                                            let distBg2 = dr * dr + dg * dg + db * db
                                            let stepWeight: Float = (step == 1) ? 0.85 : 1.0
                                            let score = distBg2 * stepWeight
                                            if score > bestScore {
                                                bestScore = score
                                                refR = cR; refG = cG; refB = cB
                                                hasRefFG = true
                                            }
                                        } else {
                                            break
                                        }
                                    }
                                }

                                if hasRefFG {
                                    let vR = refR - origBgR
                                    let vG = refG - origBgG
                                    let vB = refB - origBgB
                                    let vLen2 = vR * vR + vG * vG + vB * vB
                                    if vLen2 >= 576.0 {
                                        let dObsR = fgR - origBgR
                                        let dObsG = fgG - origBgG
                                        let dObsB = fgB - origBgB
                                        let alphaRaw = min(1.0, max(0.0, (dObsR * vR + dObsG * vG + dObsB * vB) / vLen2))
                                        if alphaRaw < 0.96 {
                                            let pR = dObsR - alphaRaw * vR
                                            let pG = dObsG - alphaRaw * vG
                                            let pB = dObsB - alphaRaw * vB
                                            let relErr = sqrtf((pR * pR + pG * pG + pB * pB) / vLen2)
                                            if relErr < 0.38 {
                                                let tErr = min(1.0, max(0.0, (relErr - 0.15) / (0.38 - 0.15)))
                                                var conf = 1.0 - (tErr * tErr * (3.0 - 2.0 * tErr))
                                                if minEdgeDist == 2 {
                                                    conf *= 0.75
                                                }
                                                let alpha = 1.0 * (1.0 - conf) + max(0.05, alphaRaw) * conf
                                                let maxPremul = alpha * 255.0
                                                let premulR = min(maxPremul, max(0.0, fgR - (1.0 - alpha) * origBgR))
                                                let premulG = min(maxPremul, max(0.0, fgG - (1.0 - alpha) * origBgG))
                                                let premulB = min(maxPremul, max(0.0, fgB - (1.0 - alpha) * origBgB))
                                                let compR = premulR + (1.0 - alpha) * cleanR
                                                let compG = premulG + (1.0 - alpha) * cleanG
                                                let compB = premulB + (1.0 - alpha) * cleanB
                                                outRGB[dst] = UInt8(clamping: Int(compR.rounded()))
                                                outRGB[dst + 1] = UInt8(clamping: Int(compG.rounded()))
                                                outRGB[dst + 2] = UInt8(clamping: Int(compB.rounded()))
                                                continue
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    var blendToClean: Float = 0.0
                    if dOut <= dBg + 0.055 {
                        var minHoleDist = fringeRadius + 1
                        for k in 1...fringeRadius {
                            let nx = px + dirToHole * k
                            if nx >= 0 && nx < width && warpedDepth[nx] < 0 {
                                minHoleDist = k
                                break
                            }
                        }
                        if minHoleDist <= fringeRadius {
                            let t = Float(minHoleDist - 1) / Float(max(1, fringeRadius))
                            blendToClean = 1.0 - (t * t * (3.0 - 2.0 * t))
                        }
                    }

                    outRGB[dst] = UInt8(clamping: Int((fgR * (1 - blendToClean) + cleanR * blendToClean).rounded()))
                    outRGB[dst + 1] = UInt8(clamping: Int((fgG * (1 - blendToClean) + cleanG * blendToClean).rounded()))
                    outRGB[dst + 2] = UInt8(clamping: Int((fgB * (1 - blendToClean) + cleanB * blendToClean).rounded()))
                }
            }
            return outRGB
        }

        var leftRGB = synthesizeSingleEye(eyeSign: 1.0)
        var rightRGB = synthesizeSingleEye(eyeSign: -1.0)

        let maxShiftEdge = max(focusVal, 1.0 - focusVal) * halfBaseline
        let cropX: Float = autoCropBorders ? min(Float(width) * 0.10, ceil(maxShiftEdge) + 2.0) : 0.0
        let cropY: Float = autoCropBorders ? (cropX * Float(height) / Float(max(1, width))) : 0.0
        if autoCropBorders && cropX >= 1.0 && Float(width) - 2.0 * cropX >= 16.0 && Float(height) - 2.0 * cropY >= 16.0 {
            func cropZoom(_ src: [UInt8]) -> [UInt8] {
                var dst = [UInt8](repeating: 0, count: count * 3)
                let denomX = Float(max(1, width - 1))
                let denomY = Float(max(1, height - 1))
                let innerW = max(1.0 as Float, Float(width - 1) - 2.0 * cropX)
                let innerH = max(1.0 as Float, Float(height - 1) - 2.0 * cropY)
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    let sy = cropY + (Float(y) / denomY) * innerH
                    let y0 = max(0, min(height - 1, Int(floor(sy))))
                    let y1 = min(height - 1, y0 + 1)
                    let fy = sy - Float(y0)
                    let dRow = y * width * 3
                    for x in 0..<width {
                        let sx = cropX + (Float(x) / denomX) * innerW
                        let x0 = max(0, min(width - 1, Int(floor(sx))))
                        let x1 = min(width - 1, x0 + 1)
                        let fx = sx - Float(x0)
                        let i00 = (y0 * width + x0) * 3
                        let i10 = (y0 * width + x1) * 3
                        let i01 = (y1 * width + x0) * 3
                        let i11 = (y1 * width + x1) * 3
                        let w00 = (1 - fx) * (1 - fy)
                        let w10 = fx * (1 - fy)
                        let w01 = (1 - fx) * fy
                        let w11 = fx * fy
                        let dIdx = dRow + x * 3
                        for c in 0..<3 {
                            let val = Float(src[i00 + c]) * w00 + Float(src[i10 + c]) * w10 + Float(src[i01 + c]) * w01 + Float(src[i11 + c]) * w11
                            dst[dIdx + c] = UInt8(clamping: Int(val.rounded()))
                        }
                    }
                }
                return dst
            }
            leftRGB = cropZoom(leftRGB)
            rightRGB = cropZoom(rightRGB)
        }

        return (leftRGB, rightRGB)
    }

    // MARK: - Disparity Normalization

    public static func normalizeDisparity(_ raw: [Float]) -> [Float] {
        guard !raw.isEmpty else { return [] }
        var minVal = Float.greatestFiniteMagnitude
        var maxVal = -Float.greatestFiniteMagnitude
        for v in raw where v.isFinite {
            if v < minVal { minVal = v }
            if v > maxVal { maxVal = v }
        }
        let range = maxVal - minVal
        guard range > 1e-6 else {
            return [Float](repeating: 0.5, count: raw.count)
        }
        return raw.map { v in
            v.isFinite ? min(1.0, max(0.0, (v - minVal) / range)) : 0.0
        }
    }

    private static func normalizePositiveDisparityRobust(_ raw: [Float]) -> [Float] {
        guard !raw.isEmpty else { return [] }
        let step = max(1, raw.count / 65536)
        var samples = [Float]()
        samples.reserveCapacity(raw.count / step + 1)
        var idx = 0
        while idx < raw.count {
            let v = raw[idx]
            if v.isFinite && v > 0 { samples.append(v) }
            idx += step
        }
        guard !samples.isEmpty else { return normalizeDisparity(raw) }
        samples.sort()
        let pLow = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.02)))]
        let pHigh = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.98)))]
        let span: Float = (pHigh - pLow) > 1e-6 ? (pHigh - pLow) : 1.0

        return raw.map { v in
            let clamped = min(max(v.isFinite ? v : pLow, pLow), pHigh)
            return min(1.0, max(0.0, (clamped - pLow) / span))
        }
    }

    private static func normalizeMetricDepthToDisparity(_ meters: [Float]) -> [Float] {
        guard !meters.isEmpty else { return [] }
        var invDisp = [Float](repeating: 0, count: meters.count)
        for i in 0..<meters.count {
            let m = meters[i]
            let clipped: Float = (m.isFinite && m > 0.01) ? m : 100.0
            invDisp[i] = 1.0 / clipped
        }
        return normalizePositiveDisparityRobust(invDisp)
    }

    private static func normalizeMoGeDepthToDisparity(
        _ depthMeters: [Float],
        maskValues: [Float]?,
        normalZValues: [Float]?
    ) -> [Float] {
        let count = depthMeters.count
        guard count > 0 else { return [] }

        var isValid = [Bool](repeating: true, count: count)
        var rawDisp = [Float](repeating: 0, count: count)
        var samples = [Float]()
        samples.reserveCapacity(min(count, 65536))
        let step = max(1, count / 65536)

        for i in 0..<count {
            let m = depthMeters[i]
            let maskOk = (maskValues == nil) || (maskValues![i] >= 0.5)
            if maskOk && m.isFinite && m > 0.005 && m < 10000.0 {
                let disp = 1.0 / m
                rawDisp[i] = disp
                if i % step == 0 { samples.append(disp) }
            } else {
                isValid[i] = false
                rawDisp[i] = 0.0
            }
        }

        guard !samples.isEmpty else {
            return normalizeMetricDepthToDisparity(depthMeters)
        }

        samples.sort()
        let pLow = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.02)))]
        let pHigh = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.98)))]
        let span: Float = (pHigh - pLow) > 1e-6 ? (pHigh - pLow) : 1.0

        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            if isValid[i] {
                let clamped = min(max(rawDisp[i], pLow), pHigh)
                var d = (clamped - pLow) / span
                if let nzArr = normalZValues {
                    let nz = abs(nzArr[i])
                    if nz.isFinite && nz <= 1.05 {
                        let relief = (nz - 0.5) * 0.022 * d
                        d = min(1.0, max(0.0, d + relief))
                    }
                }
                out[i] = d
            } else {
                out[i] = 0.0
            }
        }
        return out
    }

    private static func normalizeDA3DirectDepthToDisparity(_ directDepth: [Float]) -> [Float] {
        guard !directDepth.isEmpty else { return [] }
        let count = directDepth.count
        var logVals = [Float](repeating: 0, count: count)
        var samples = [Float]()
        let step = max(1, count / 65536)
        samples.reserveCapacity(count / step + 1)

        for i in 0..<count {
            let z = directDepth[i]
            let lv: Float = (z.isFinite && z > 1e-4) ? logf(z) : 10.0
            logVals[i] = lv
            if i % step == 0 { samples.append(lv) }
        }
        samples.sort()
        let pLow = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.01)))]
        let pHigh = samples[max(0, min(samples.count - 1, Int(Float(samples.count) * 0.98)))]
        let span: Float = (pHigh - pLow) > 1e-6 ? (pHigh - pLow) : 1.0

        return logVals.map { lv in
            let clamped = min(max(lv, pLow), pHigh)
            return min(1.0, max(0.0, 1.0 - (clamped - pLow) / span))
        }
    }

    // MARK: - Core ML Input & Tensor Helpers

    private static func prepareUniversalInputProvider(
        for model: MLModel,
        cgImage: CGImage,
        defaultSize: Int
    ) throws -> MLDictionaryFeatureProvider {
        let inputDescs = model.modelDescription.inputDescriptionsByName
        let preferredInputNames = ["image", "colorImage", "input", "pixel_values", "x"]
        var primaryName = preferredInputNames.first { inputDescs[$0] != nil }
        if primaryName == nil {
            primaryName = inputDescs.first(where: { $0.value.type == .image || $0.value.type == .multiArray })?.key
        }
        guard let inputName = primaryName, let desc = inputDescs[inputName] else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -32, userInfo: [NSLocalizedDescriptionKey: "Core ML モデルの入力定義が見つかりません"])
        }

        var dict = [String: Any]()
        if desc.type == .image {
            let targetW = max(64, desc.imageConstraint?.pixelsWide ?? defaultSize)
            let targetH = max(64, desc.imageConstraint?.pixelsHigh ?? defaultSize)
            let pixelBuffer = try createResizedPixelBuffer(from: cgImage, width: targetW, height: targetH)
            dict[inputName] = MLFeatureValue(pixelBuffer: pixelBuffer)
        } else if desc.type == .multiArray, let constraint = desc.multiArrayConstraint {
            let shape = constraint.shape.map { $0.intValue }
            let targetW: Int
            let targetH: Int
            let isNHWC: Bool
            if shape.count == 4 {
                if shape[3] == 3 && shape[1] > 3 {
                    isNHWC = true
                    targetH = shape[1] > 0 ? shape[1] : defaultSize
                    targetW = shape[2] > 0 ? shape[2] : defaultSize
                } else {
                    isNHWC = false
                    targetH = shape[2] > 0 ? shape[2] : defaultSize
                    targetW = shape[3] > 0 ? shape[3] : defaultSize
                }
            } else if shape.count == 3 {
                isNHWC = (shape[2] == 3 && shape[0] > 3)
                targetH = isNHWC ? shape[0] : shape[1]
                targetW = isNHWC ? shape[1] : shape[2]
            } else {
                isNHWC = false
                targetW = defaultSize
                targetH = defaultSize
            }
            let multiArray = try createRGBMultiArray(
                from: cgImage,
                width: targetW,
                height: targetH,
                shape: constraint.shape,
                dataType: constraint.dataType,
                isNHWC: isNHWC
            )
            dict[inputName] = MLFeatureValue(multiArray: multiArray)
        } else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -33, userInfo: [NSLocalizedDescriptionKey: "未対応の Core ML 入力型です"])
        }
        return try MLDictionaryFeatureProvider(dictionary: dict)
    }

    private static func createResizedPixelBuffer(from cgImage: CGImage, width: Int, height: Int) throws -> CVPixelBuffer {
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        var pbOpt: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pbOpt
        )
        guard status == kCVReturnSuccess, let pixelBuffer = pbOpt else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -34, userInfo: [NSLocalizedDescriptionKey: "CVPixelBuffer の確保に失敗しました"])
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -34, userInfo: [NSLocalizedDescriptionKey: "CVPixelBuffer ベースアドレス取得失敗"])
        }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bInfo = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        guard let ctx = CGContext(
            data: baseAddress,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: cs,
            bitmapInfo: bInfo
        ) else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -34, userInfo: [NSLocalizedDescriptionKey: "CGContext 生成失敗"])
        }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return pixelBuffer
    }

    private static func createRGBMultiArray(
        from cgImage: CGImage,
        width: Int,
        height: Int,
        shape: [NSNumber],
        dataType: MLMultiArrayDataType,
        isNHWC: Bool
    ) throws -> MLMultiArray {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: bInfo
        ) else {
            throw NSError(domain: "StudioVideoDepthSynthesizer", code: -35, userInfo: [NSLocalizedDescriptionKey: "MultiArray 用 CGContext 生成失敗"])
        }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        let resolvedShape: [NSNumber] = shape.isEmpty
            ? [1, 3, NSNumber(value: height), NSNumber(value: width)]
            : shape
        let multiArray = try MLMultiArray(shape: resolvedShape, dataType: dataType)
        let strides = multiArray.strides.map { $0.intValue }
        let inv255: Float = 1.0 / 255.0

        let cStride: Int
        let yStride: Int
        let xStride: Int
        if strides.count == 4 {
            if isNHWC {
                yStride = strides[1]; xStride = strides[2]; cStride = strides[3]
            } else {
                cStride = strides[1]; yStride = strides[2]; xStride = strides[3]
            }
        } else if strides.count == 3 {
            if isNHWC {
                yStride = strides[0]; xStride = strides[1]; cStride = strides[2]
            } else {
                cStride = strides[0]; yStride = strides[1]; xStride = strides[2]
            }
        } else {
            cStride = width * height; yStride = width; xStride = 1
        }

        if dataType == .float16 {
            let ptr = multiArray.dataPointer.assumingMemoryBound(to: Float16.self)
            for y in 0..<height {
                let rowRGBA = y * width * 4
                let rowOut = y * yStride
                for x in 0..<width {
                    let px = rowRGBA + x * 4
                    let baseOut = rowOut + x * xStride
                    ptr[baseOut] = Float16(Float(rgba[px]) * inv255)
                    ptr[baseOut + cStride] = Float16(Float(rgba[px + 1]) * inv255)
                    ptr[baseOut + 2 * cStride] = Float16(Float(rgba[px + 2]) * inv255)
                }
            }
        } else {
            let ptr = multiArray.dataPointer.assumingMemoryBound(to: Float.self)
            for y in 0..<height {
                let rowRGBA = y * width * 4
                let rowOut = y * yStride
                for x in 0..<width {
                    let px = rowRGBA + x * 4
                    let baseOut = rowOut + x * xStride
                    ptr[baseOut] = Float(rgba[px]) * inv255
                    ptr[baseOut + cStride] = Float(rgba[px + 1]) * inv255
                    ptr[baseOut + 2 * cStride] = Float(rgba[px + 2]) * inv255
                }
            }
        }
        return multiArray
    }

    private static func extractChannelFloats(
        from ma: MLMultiArray,
        channelIndex: Int = 0
    ) -> (values: [Float], width: Int, height: Int) {
        let shape = ma.shape.map { $0.intValue }
        let strides = ma.strides.map { $0.intValue }

        let height: Int
        let width: Int
        let cStride: Int
        let yStride: Int
        let xStride: Int
        let channels: Int

        if shape.count == 4 {
            if shape[3] <= 4 && shape[1] > 4 {
                channels = shape[3]; height = shape[1]; width = shape[2]
                yStride = strides[1]; xStride = strides[2]; cStride = strides[3]
            } else {
                channels = shape[1]; height = shape[2]; width = shape[3]
                cStride = strides[1]; yStride = strides[2]; xStride = strides[3]
            }
        } else if shape.count == 3 {
            if shape[2] <= 4 && shape[0] > 4 {
                channels = shape[2]; height = shape[0]; width = shape[1]
                yStride = strides[0]; xStride = strides[1]; cStride = strides[2]
            } else {
                channels = shape[0]; height = shape[1]; width = shape[2]
                cStride = strides[0]; yStride = strides[1]; xStride = strides[2]
            }
        } else if shape.count == 2 {
            channels = 1; height = shape[0]; width = shape[1]
            cStride = 0; yStride = strides[0]; xStride = strides[1]
        } else {
            return ([], 0, 0)
        }

        guard width > 0, height > 0 else { return ([], 0, 0) }
        let targetC = max(0, min(max(1, channels) - 1, channelIndex))
        let cOffset = targetC * cStride
        var out = [Float](repeating: 0, count: width * height)

        if ma.dataType == .float16 {
            let ptr = ma.dataPointer.assumingMemoryBound(to: Float16.self)
            for y in 0..<height {
                let rowBase = cOffset + y * yStride
                let dstRow = y * width
                for x in 0..<width {
                    out[dstRow + x] = Float(ptr[rowBase + x * xStride])
                }
            }
        } else if ma.dataType == .float32 {
            let ptr = ma.dataPointer.assumingMemoryBound(to: Float.self)
            for y in 0..<height {
                let rowBase = cOffset + y * yStride
                let dstRow = y * width
                for x in 0..<width {
                    out[dstRow + x] = ptr[rowBase + x * xStride]
                }
            }
        } else {
            for y in 0..<height {
                let rowBase = cOffset + y * yStride
                let dstRow = y * width
                for x in 0..<width {
                    let idx = rowBase + x * xStride
                    if idx < ma.count {
                        out[dstRow + x] = ma[idx].floatValue
                    }
                }
            }
        }
        return (out, width, height)
    }

    private static func extractFloatsFromPixelBuffer(_ pb: CVPixelBuffer) -> (values: [Float], width: Int, height: Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let total = w * h
        var result = [Float](repeating: 0, count: total)

        guard let base = CVPixelBufferGetBaseAddress(pb), w > 0, h > 0 else { return ([], 0, 0) }
        let format = CVPixelBufferGetPixelFormatType(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)

        if format == kCVPixelFormatType_DepthFloat32 || format == kCVPixelFormatType_DisparityFloat32 || format == kCVPixelFormatType_OneComponent32Float {
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                for x in 0..<w {
                    result[y * w + x] = row[x]
                }
            }
        } else if format == kCVPixelFormatType_DepthFloat16 || format == kCVPixelFormatType_DisparityFloat16 || format == kCVPixelFormatType_OneComponent16Half {
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float16.self)
                for x in 0..<w {
                    result[y * w + x] = Float(row[x])
                }
            }
        } else if format == kCVPixelFormatType_OneComponent8 {
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w {
                    result[y * w + x] = Float(row[x]) / 255.0
                }
            }
        }
        return (result, w, h)
    }

    private static func resizeFloatMap(_ src: [Float], srcW: Int, srcH: Int, dstW: Int, dstH: Int) -> [Float] {
        guard srcW > 0, srcH > 0, dstW > 0, dstH > 0 else { return [] }
        if srcW == dstW && srcH == dstH { return src }
        var dst = [Float](repeating: 0, count: dstW * dstH)
        for y in 0..<dstH {
            let fy = Float(y) * Float(srcH - 1) / Float(max(1, dstH - 1))
            let y0 = Int(fy)
            let y1 = min(srcH - 1, y0 + 1)
            let wy = fy - Float(y0)
            for x in 0..<dstW {
                let fx = Float(x) * Float(srcW - 1) / Float(max(1, dstW - 1))
                let x0 = Int(fx)
                let x1 = min(srcW - 1, x0 + 1)
                let wx = fx - Float(x0)
                let v00 = src[y0 * srcW + x0]
                let v10 = src[y0 * srcW + x1]
                let v01 = src[y1 * srcW + x0]
                let v11 = src[y1 * srcW + x1]
                let top = v00 * (1.0 - wx) + v10 * wx
                let bot = v01 * (1.0 - wx) + v11 * wx
                dst[y * dstW + x] = top * (1.0 - wy) + bot * wy
            }
        }
        return dst
    }

    // MARK: - Image Utilities

    public static func createCGImage(from rgb: [UInt8], width: Int, height: Int) -> CGImage? {
        guard rgb.count >= width * height * 3, width > 0, height > 0 else { return nil }
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let cfData = CFDataCreate(kCFAllocatorDefault, rgb, rgb.count),
              let provider = CGDataProvider(data: cfData) else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 24,
            bytesPerRow: width * 3,
            space: cs,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }

    /// CGImage から 24-bit RGB バッファを抽出する
    public static func extractRGB24(from cgImage: CGImage) -> [UInt8]? {
        let w = cgImage.width
        let h = cgImage.height
        guard w > 0, h > 0 else { return nil }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: bInfo
        ) else { return nil }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            let s = i * 4
            let d = i * 3
            rgb[d] = rgba[s]
            rgb[d + 1] = rgba[s + 1]
            rgb[d + 2] = rgba[s + 2]
        }
        return rgb
    }

    /// RGB 画像のリサイズ (Bilinear)
    public static func resizeRGB(_ rgb: [UInt8], width: Int, height: Int, targetWidth tw: Int, targetHeight th: Int) -> [UInt8] {
        guard width > 0, height > 0, tw > 0, th > 0, rgb.count >= width * height * 3 else { return [] }
        if width == tw && height == th { return rgb }

        var out = [UInt8](repeating: 0, count: tw * th * 3)
        let scaleX = Float(width - 1) / Float(max(1, tw - 1))
        let scaleY = Float(height - 1) / Float(max(1, th - 1))

        DispatchQueue.concurrentPerform(iterations: th) { y in
            let srcY = Float(y) * scaleY
            let y0 = Int(srcY)
            let y1 = min(height - 1, y0 + 1)
            let fy = srcY - Float(y0)
            let rowDst = y * tw * 3

            for x in 0..<tw {
                let srcX = Float(x) * scaleX
                let x0 = Int(srcX)
                let x1 = min(width - 1, x0 + 1)
                let fx = srcX - Float(x0)

                let idx00 = (y0 * width + x0) * 3
                let idx10 = (y0 * width + x1) * 3
                let idx01 = (y1 * width + x0) * 3
                let idx11 = (y1 * width + x1) * 3
                let dst = rowDst + x * 3

                for c in 0..<3 {
                    let v00 = Float(rgb[idx00 + c])
                    let v10 = Float(rgb[idx10 + c])
                    let v01 = Float(rgb[idx01 + c])
                    let v11 = Float(rgb[idx11 + c])
                    let top = (1.0 - fx) * v00 + fx * v10
                    let bot = (1.0 - fx) * v01 + fx * v11
                    out[dst + c] = UInt8(clamping: Int((1.0 - fy) * top + fy * bot))
                }
            }
        }
        return out
    }
}

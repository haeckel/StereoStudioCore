import Foundation
import AVFoundation
import AppKit
import VideoToolbox
import CoreMedia

/// 書き出し動画の投影・空間メタデータ方式
public enum VideoProjectionMode: Sendable {
    case rectilinear
    case equirectangular360
    case equirectangular180
    case questTopBottom360
    case questSBS360
}

public class VideoExporter: ObservableObject {
    @Published public var isExporting = false
    @Published public var progress: Double = 0.0

    private var assetWriter: AVAssetWriter?
    private var assetWriterInput: AVAssetWriterInput?
    private var audioWriterInput: AVAssetWriterInput?
    private var pixelBufferAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var taggedBufferGroupAdaptor: AVAssetWriterInputTaggedPixelBufferGroupAdaptor?
    private var isPipelineMode: Bool = false
    private let sessionLock = NSLock()
    private var hasStartedSession: Bool = false

    private var frameCount: Int = 0
    private var totalFrames: Int = 0
    private var fps: Int = 60
    private var size: CGSize = CGSize(width: 1920, height: 1080)
    private var isSpatial: Bool = false
    private var projectionMode: VideoProjectionMode = .rectilinear

    private var completion: ((URL?) -> Void)?

    // Prevents finishExport() from being called more than once (e.g. if a late
    // FrameCaptured notification arrives while finishWriting is in-flight).
    private var isFinishing: Bool = false

    public init() {}

    public func startExport(to url: URL, size: CGSize, fps: Int, duration: Double, isSpatial: Bool = false, fov: Double = 35.0, projectionMode: VideoProjectionMode = .rectilinear, completion: @escaping (URL?) -> Void) {
        self.isPipelineMode = false
        self.isSpatial = isSpatial
        self.projectionMode = projectionMode
        self.fps = fps
        self.totalFrames = Int(duration * Double(fps))
        self.frameCount = 0
        self.completion = completion
        self.isExporting = true
        self.isFinishing = false
        self.progress = 0.0

        // HEVC hardware encoder requires width and height to be multiples of 16 for stability
        if isSpatial {
            let width16 = Int(size.width) - (Int(size.width) % 16)
            let height16 = Int(size.height) - (Int(size.height) % 16)
            self.size = CGSize(width: width16, height: height16)
        } else {
            self.size = size
        }

        do {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }

            let fileType: AVFileType = isSpatial ? .mov : .mp4
            assetWriter = try AVAssetWriter(outputURL: url, fileType: fileType)

            if isSpatial {
                // Add QuickTime metadata items to identify the file as Spatial Video
                let versionItem = AVMutableMetadataItem()
                versionItem.keySpace = .quickTimeMetadata
                versionItem.key = "com.apple.quicktime.spatial.format-version" as NSString
                versionItem.value = "1.0" as NSString

                let aggressorsItem = AVMutableMetadataItem()
                aggressorsItem.keySpace = .quickTimeMetadata
                aggressorsItem.key = "com.apple.quicktime.spatial.aggressors-seen" as NSString
                aggressorsItem.value = 0 as NSNumber

                assetWriter?.metadata = [versionItem, aggressorsItem]

                // Configure stereoscopic MV-HEVC compression properties
                // カメラベースライン（マイクロメートル単位: 65mm = 65,000）と水平視差調整値（0）を明示的に追加
                let effectiveFovMillidegrees: Int32
                switch projectionMode {
                case .equirectangular360:
                    effectiveFovMillidegrees = 360000
                case .equirectangular180:
                    effectiveFovMillidegrees = 180000
                default:
                    effectiveFovMillidegrees = Int32(fov * 1000)
                }

                var multiviewCompressionProperties: [String: Any] = [
                    kVTCompressionPropertyKey_MVHEVCVideoLayerIDs as String: [0, 1],
                    kVTCompressionPropertyKey_MVHEVCViewIDs as String: [0, 1],
                    kVTCompressionPropertyKey_MVHEVCLeftAndRightViewIDs as String: [0, 1],
                    kVTCompressionPropertyKey_HasLeftStereoEyeView as String: true,
                    kVTCompressionPropertyKey_HasRightStereoEyeView as String: true,
                    kVTCompressionPropertyKey_StereoCameraBaseline as String: 65000 as Int32,
                    kVTCompressionPropertyKey_HorizontalDisparityAdjustment as String: 0 as Int32,
                    kCMFormatDescriptionExtension_HorizontalFieldOfView as String: effectiveFovMillidegrees,
                    kCMFormatDescriptionExtension_HeroEye as String: kCMFormatDescriptionHeroEye_Left
                ]

                if projectionMode == .equirectangular360 {
                    if #available(macOS 26.0, *) {
                        multiviewCompressionProperties[kVTCompressionPropertyKey_ProjectionKind as String] = kVTProjectionKind_Equirectangular
                    } else if #available(macOS 15.0, *) {
                        multiviewCompressionProperties[kVTCompressionPropertyKey_ProjectionKind as String] = "Equirectangular"
                    }
                } else if projectionMode == .equirectangular180 {
                    if #available(macOS 26.0, *) {
                        multiviewCompressionProperties[kVTCompressionPropertyKey_ProjectionKind as String] = kVTProjectionKind_HalfEquirectangular
                    } else if #available(macOS 15.0, *) {
                        multiviewCompressionProperties[kVTCompressionPropertyKey_ProjectionKind as String] = "HalfEquirectangular"
                    }
                }

                let videoSettings: [String: Any] = [
                    AVVideoCodecKey: AVVideoCodecType.hevc,
                    AVVideoWidthKey: self.size.width,
                    AVVideoHeightKey: self.size.height,
                    AVVideoCompressionPropertiesKey: multiviewCompressionProperties
                ]

                assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
                assetWriterInput?.expectsMediaDataInRealTime = false

                let sourceBufferAttributes: [String: Any] = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
                    kCVPixelBufferWidthKey as String: self.size.width,
                    kCVPixelBufferHeightKey as String: self.size.height
                ]

                taggedBufferGroupAdaptor = AVAssetWriterInputTaggedPixelBufferGroupAdaptor(
                    assetWriterInput: assetWriterInput!,
                    sourcePixelBufferAttributes: sourceBufferAttributes
                )
            } else {
                let codec: AVVideoCodecType = (self.size.width > 4096 || self.size.height > 4096) ? .hevc : .h264
                let videoSettings: [String: Any] = [
                    AVVideoCodecKey: codec,
                    AVVideoWidthKey: self.size.width,
                    AVVideoHeightKey: self.size.height
                ]

                assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
                assetWriterInput?.expectsMediaDataInRealTime = false

                let sourceBufferAttributes: [String: Any] = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
                    kCVPixelBufferWidthKey as String: self.size.width,
                    kCVPixelBufferHeightKey as String: self.size.height
                ]

                pixelBufferAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                    assetWriterInput: assetWriterInput!,
                    sourcePixelBufferAttributes: sourceBufferAttributes
                )
            }

            if assetWriter!.canAdd(assetWriterInput!) {
                assetWriter!.add(assetWriterInput!)
            }

            assetWriter!.startWriting()
            assetWriter!.startSession(atSourceTime: .zero)

        } catch {
            print("VideoExporter: Error starting writer: \(error)")
            cleanUp(url: nil)
        }
    }

    public func appendFrame(image: NSImage) {
        // Guard against late-arriving frames after finishExport has been called.
        guard !isFinishing else { return }
        // Guard against a writer that ended up in a failed/unknown state.
        guard assetWriter?.status == .writing else {
            print("VideoExporter: Skipping frame – writer status is \(assetWriter?.status.rawValue ?? -1)")
            return
        }

        autoreleasepool {
            guard let assetWriterInput = assetWriterInput, assetWriterInput.isReadyForMoreMediaData else {
                print("VideoExporter: assetWriterInput is not ready for more media data at frame \(frameCount)")
                return
            }
            guard let pixelBufferAdaptor = pixelBufferAdaptor else { return }

            let frameTime = CMTime(value: CMTimeValue(frameCount), timescale: CMTimeScale(fps))

            if let pixelBuffer = pixelBufferFromImage(image: image, size: size) {
                pixelBufferAdaptor.append(pixelBuffer, withPresentationTime: frameTime)
                frameCount += 1
                progress = Double(frameCount) / Double(totalFrames)
                let pct = Int(progress * 100)
                if frameCount == 1 || frameCount >= totalFrames || pct % 10 == 0 {
                    print("[VideoExporter] Appended frame \(frameCount)/\(totalFrames) (\(pct)%)")
                }
            } else {
                print("VideoExporter ERROR: Failed to create pixel buffer for frame \(frameCount). Check dimensions: \(size.width)x\(size.height)")
            }
        }

        if frameCount >= totalFrames {
            finishExport()
        }
    }

    public func appendSpatialFrame(leftImage: NSImage, rightImage: NSImage) {
        guard !isFinishing else { return }
        guard assetWriter?.status == .writing else {
            print("VideoExporter: Skipping spatial frame – writer status is \(assetWriter?.status.rawValue ?? -1)")
            return
        }

        autoreleasepool {
            guard let assetWriterInput = assetWriterInput, assetWriterInput.isReadyForMoreMediaData else {
                print("VideoExporter: assetWriterInput is not ready for more spatial media data at frame \(frameCount)")
                return
            }
            guard let taggedBufferGroupAdaptor = taggedBufferGroupAdaptor else { return }

            let frameTime = CMTime(value: CMTimeValue(frameCount), timescale: CMTimeScale(fps))

            if let leftBuffer = pixelBufferFromImage(image: leftImage, size: size),
               let rightBuffer = pixelBufferFromImage(image: rightImage, size: size) {

                let leftTaggedBuffer = CMTaggedBuffer(tags: [.videoLayerID(0), .stereoView(.leftEye)], pixelBuffer: leftBuffer)
                let rightTaggedBuffer = CMTaggedBuffer(tags: [.videoLayerID(1), .stereoView(.rightEye)], pixelBuffer: rightBuffer)

                let success = taggedBufferGroupAdaptor.appendTaggedBuffers([leftTaggedBuffer, rightTaggedBuffer], withPresentationTime: frameTime)
                if success {
                    frameCount += 1
                    progress = Double(frameCount) / Double(totalFrames)
                    let pct = Int(progress * 100)
                    if frameCount == 1 || frameCount >= totalFrames || pct % 10 == 0 {
                        print("[VideoExporter] Appended spatial frame \(frameCount)/\(totalFrames) (\(pct)%)")
                    }
                } else {
                    print("VideoExporter ERROR: Failed to append tagged buffers at frame \(frameCount)")
                }
            } else {
                print("VideoExporter ERROR: Failed to create pixel buffers for spatial frame \(frameCount)")
            }
        }

        if frameCount >= totalFrames {
            finishExport()
        }
    }

    // MARK: - Video Pipeline API (VFR PTS / Direct CVPixelBuffer / Audio Passthrough)

    public var isVideoWriterReadyForMoreMediaData: Bool {
        assetWriterInput?.isReadyForMoreMediaData ?? false
    }

    public var isAudioWriterReadyForMoreMediaData: Bool {
        audioWriterInput?.isReadyForMoreMediaData ?? true
    }

    /// 動画 2D→3D パイプライン向け書き出し初期化（VFR PTS 維持・CVPixelBuffer 直接入力・音声トラック対応）
    public func startVideoPipelineExport(
        to url: URL,
        size: CGSize,
        expectedFrameCount: Int,
        isSpatial: Bool,
        codec: AVVideoCodecType = .hevc,
        fov: Double = 35.0,
        projectionMode: VideoProjectionMode = .rectilinear,
        hasAudio: Bool = false,
        preserveHDR: Bool = false,
        completion: @escaping (URL?) -> Void
    ) {
        self.isPipelineMode = true
        self.isSpatial = isSpatial
        self.projectionMode = projectionMode
        self.fps = 30
        self.totalFrames = max(1, expectedFrameCount)
        self.frameCount = 0
        self.completion = completion
        self.isExporting = true
        self.isFinishing = false
        self.progress = 0.0
        self.audioWriterInput = nil
        self.pixelBufferAdaptor = nil
        self.taggedBufferGroupAdaptor = nil

        // MV-HEVC および一般 H.264/HEVC で安定させるため偶数（空間ビデオは16の倍数）へ調整
        if isSpatial {
            let w16 = max(16, Int(size.width) - (Int(size.width) % 16))
            let h16 = max(16, Int(size.height) - (Int(size.height) % 16))
            self.size = CGSize(width: w16, height: h16)
        } else {
            let w2 = max(2, Int(size.width) - (Int(size.width) % 2))
            let h2 = max(2, Int(size.height) - (Int(size.height) % 2))
            self.size = CGSize(width: w2, height: h2)
        }

        do {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }

            let fileType: AVFileType = isSpatial ? .mov : .mp4
            assetWriter = try AVAssetWriter(outputURL: url, fileType: fileType)

            let hdrColorProperties: [String: Any]? = preserveHDR ? [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_2100_HLG,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020
            ] : nil

            if isSpatial {
                let versionItem = AVMutableMetadataItem()
                versionItem.keySpace = .quickTimeMetadata
                versionItem.key = "com.apple.quicktime.spatial.format-version" as NSString
                versionItem.value = "1.0" as NSString

                let aggressorsItem = AVMutableMetadataItem()
                aggressorsItem.keySpace = .quickTimeMetadata
                aggressorsItem.key = "com.apple.quicktime.spatial.aggressors-seen" as NSString
                aggressorsItem.value = 0 as NSNumber

                assetWriter?.metadata = [versionItem, aggressorsItem]

                let effectiveFovMillidegrees = Int32(fov * 1000)
                var multiviewCompressionProperties: [String: Any] = [
                    kVTCompressionPropertyKey_MVHEVCVideoLayerIDs as String: [0, 1],
                    kVTCompressionPropertyKey_MVHEVCViewIDs as String: [0, 1],
                    kVTCompressionPropertyKey_MVHEVCLeftAndRightViewIDs as String: [0, 1],
                    kVTCompressionPropertyKey_HasLeftStereoEyeView as String: true,
                    kVTCompressionPropertyKey_HasRightStereoEyeView as String: true,
                    kVTCompressionPropertyKey_StereoCameraBaseline as String: 65000 as Int32,
                    kVTCompressionPropertyKey_HorizontalDisparityAdjustment as String: 0 as Int32,
                    kCMFormatDescriptionExtension_HorizontalFieldOfView as String: effectiveFovMillidegrees,
                    kCMFormatDescriptionExtension_HeroEye as String: kCMFormatDescriptionHeroEye_Left
                ]
                if preserveHDR {
                    multiviewCompressionProperties[AVVideoProfileLevelKey] = kVTProfileLevel_HEVC_Main10_AutoLevel as String
                }

                var videoSettings: [String: Any] = [
                    AVVideoCodecKey: AVVideoCodecType.hevc,
                    AVVideoWidthKey: self.size.width,
                    AVVideoHeightKey: self.size.height,
                    AVVideoCompressionPropertiesKey: multiviewCompressionProperties
                ]
                if let hdrColorProperties {
                    videoSettings[AVVideoColorPropertiesKey] = hdrColorProperties
                }

                assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
                assetWriterInput?.expectsMediaDataInRealTime = false

                let sourceBufferAttributes: [String: Any] = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
                    kCVPixelBufferWidthKey as String: self.size.width,
                    kCVPixelBufferHeightKey as String: self.size.height
                ]

                taggedBufferGroupAdaptor = AVAssetWriterInputTaggedPixelBufferGroupAdaptor(
                    assetWriterInput: assetWriterInput!,
                    sourcePixelBufferAttributes: sourceBufferAttributes
                )
            } else {
                let effectiveCodec: AVVideoCodecType = (preserveHDR || self.size.width > 4096 || self.size.height > 4096) ? .hevc : codec
                var videoSettings: [String: Any] = [
                    AVVideoCodecKey: effectiveCodec,
                    AVVideoWidthKey: self.size.width,
                    AVVideoHeightKey: self.size.height
                ]
                if preserveHDR {
                    videoSettings[AVVideoCompressionPropertiesKey] = [
                        AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel as String
                    ]
                    if let hdrColorProperties {
                        videoSettings[AVVideoColorPropertiesKey] = hdrColorProperties
                    }
                }

                assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
                assetWriterInput?.expectsMediaDataInRealTime = false

                let sourceBufferAttributes: [String: Any] = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
                    kCVPixelBufferWidthKey as String: self.size.width,
                    kCVPixelBufferHeightKey as String: self.size.height
                ]

                pixelBufferAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                    assetWriterInput: assetWriterInput!,
                    sourcePixelBufferAttributes: sourceBufferAttributes
                )
            }

            if let videoInput = assetWriterInput, assetWriter!.canAdd(videoInput) {
                assetWriter!.add(videoInput)
            }

            if hasAudio {
                let audioSettings: [String: Any] = [
                    AVFormatIDKey: kAudioFormatMPEG4AAC,
                    AVSampleRateKey: 48000,
                    AVNumberOfChannelsKey: 2,
                    AVEncoderBitRateKey: 256_000
                ]
                let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
                aInput.expectsMediaDataInRealTime = false
                if assetWriter!.canAdd(aInput) {
                    assetWriter!.add(aInput)
                    self.audioWriterInput = aInput
                }
            }

            assetWriter!.startWriting()
            sessionLock.lock()
            hasStartedSession = false
            sessionLock.unlock()
        } catch {
            print("VideoExporter: Error starting pipeline writer: \(error)")
            cleanUp(url: nil)
        }
    }

    /// 映像・音声のうち早い方の先頭 PTS を基準に startSession を 1 回だけ実行する（先頭 PTS != 0 のトリミング動画対応）
    public func startSessionIfNeeded(at sourceTime: CMTime) {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        guard !hasStartedSession, assetWriter?.status == .writing else { return }
        let startTime = sourceTime.isValid ? sourceTime : .zero
        assetWriter?.startSession(atSourceTime: startTime)
        hasStartedSession = true
    }

    /// Adaptor が提供する CVPixelBufferPool からバッファを再利用して RGB24 を書き込む（メモリ断片化・スパイク防止）
    public func createPooledARGBPixelBuffer(
        fromRGB rgb: [UInt8],
        width srcW: Int,
        height srcH: Int
    ) -> CVPixelBuffer? {
        let pool: CVPixelBufferPool? = isSpatial ? taggedBufferGroupAdaptor?.pixelBufferPool : pixelBufferAdaptor?.pixelBufferPool
        if let pool {
            var pbOpt: CVPixelBuffer?
            let st = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOpt)
            if st == kCVReturnSuccess, let pb = pbOpt {
                Self.fillARGBPixelBuffer(pb, fromRGB: rgb, srcW: srcW, srcH: srcH)
                return pb
            }
        }
        return Self.createARGBPixelBuffer(fromRGB: rgb, width: srcW, height: srcH, targetSize: self.size)
    }

    /// 明示 PTS 付きで 2D / SBS / Anaglyph の CVPixelBuffer を直接書き込む
    public func appendPixelBuffer(_ pixelBuffer: CVPixelBuffer, at presentationTime: CMTime) -> Bool {
        guard !isFinishing, assetWriter?.status == .writing else { return false }
        startSessionIfNeeded(at: presentationTime)
        guard let input = assetWriterInput, input.isReadyForMoreMediaData,
              let adaptor = pixelBufferAdaptor else { return false }
        let ok = adaptor.append(pixelBuffer, withPresentationTime: presentationTime)
        if ok {
            frameCount += 1
            let denom = max(1, totalFrames)
            DispatchQueue.main.async {
                self.progress = min(1.0, Double(self.frameCount) / Double(denom))
            }
        }
        return ok
    }

    /// 明示 PTS 付きで Spatial Video (MV-HEVC) の左右 CVPixelBuffer を直接書き込む
    public func appendSpatialPixelBuffers(left: CVPixelBuffer, right: CVPixelBuffer, at presentationTime: CMTime) -> Bool {
        guard !isFinishing, assetWriter?.status == .writing else { return false }
        startSessionIfNeeded(at: presentationTime)
        guard let input = assetWriterInput, input.isReadyForMoreMediaData,
              let adaptor = taggedBufferGroupAdaptor else { return false }
        let leftTagged = CMTaggedBuffer(tags: [.videoLayerID(0), .stereoView(.leftEye)], pixelBuffer: left)
        let rightTagged = CMTaggedBuffer(tags: [.videoLayerID(1), .stereoView(.rightEye)], pixelBuffer: right)
        let ok = adaptor.appendTaggedBuffers([leftTagged, rightTagged], withPresentationTime: presentationTime)
        if ok {
            frameCount += 1
            let denom = max(1, totalFrames)
            DispatchQueue.main.async {
                self.progress = min(1.0, Double(self.frameCount) / Double(denom))
            }
        }
        return ok
    }

    /// 音声 CMSampleBuffer を書き込む
    public func appendAudioSampleBuffer(_ sampleBuffer: CMSampleBuffer) -> Bool {
        guard !isFinishing, assetWriter?.status == .writing else { return false }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        startSessionIfNeeded(at: pts)
        guard let aInput = audioWriterInput, aInput.isReadyForMoreMediaData else { return false }
        return aInput.append(sampleBuffer)
    }

    public func markAudioFinished() {
        audioWriterInput?.markAsFinished()
    }

    public func finishVideoPipelineExport() {
        finishExport()
    }

    /// 24-bit RGB バッファから kCVPixelFormatType_32ARGB の CVPixelBuffer を高速生成する
    public static func createARGBPixelBuffer(
        fromRGB rgb: [UInt8],
        width srcW: Int,
        height srcH: Int,
        targetSize: CGSize
    ) -> CVPixelBuffer? {
        let dstW = Int(targetSize.width)
        let dstH = Int(targetSize.height)
        guard srcW > 0, srcH > 0, dstW > 0, dstH > 0, rgb.count >= srcW * srcH * 3 else { return nil }

        var pixelBuffer: CVPixelBuffer?
        let options: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            dstW,
            dstH,
            kCVPixelFormatType_32ARGB,
            options as CFDictionary,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else { return nil }
        fillARGBPixelBuffer(buffer, fromRGB: rgb, srcW: srcW, srcH: srcH)
        return buffer
    }

    private static func fillARGBPixelBuffer(_ buffer: CVPixelBuffer, fromRGB rgb: [UInt8], srcW: Int, srcH: Int) {
        let dstW = CVPixelBufferGetWidth(buffer)
        let dstH = CVPixelBufferGetHeight(buffer)
        guard srcW > 0, srcH > 0, dstW > 0, dstH > 0, rgb.count >= srcW * srcH * 3 else { return }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(buffer)
        let dstPtr = base.assumingMemoryBound(to: UInt8.self)

        if srcW == dstW && srcH == dstH {
            for y in 0..<dstH {
                let srcRow = y * srcW * 3
                let dstRow = y * bpr
                for x in 0..<dstW {
                    let s = srcRow + x * 3
                    let d = dstRow + x * 4
                    dstPtr[d] = 255
                    dstPtr[d + 1] = rgb[s]
                    dstPtr[d + 2] = rgb[s + 1]
                    dstPtr[d + 3] = rgb[s + 2]
                }
            }
        } else {
            let scaleX = Float(srcW - 1) / Float(max(1, dstW - 1))
            let scaleY = Float(srcH - 1) / Float(max(1, dstH - 1))
            for y in 0..<dstH {
                let sy = Float(y) * scaleY
                let y0 = Int(sy)
                let y1 = min(srcH - 1, y0 + 1)
                let fy = sy - Float(y0)
                let dstRow = y * bpr
                for x in 0..<dstW {
                    let sx = Float(x) * scaleX
                    let x0 = Int(sx)
                    let x1 = min(srcW - 1, x0 + 1)
                    let fx = sx - Float(x0)

                    let i00 = (y0 * srcW + x0) * 3
                    let i10 = (y0 * srcW + x1) * 3
                    let i01 = (y1 * srcW + x0) * 3
                    let i11 = (y1 * srcW + x1) * 3
                    let d = dstRow + x * 4

                    dstPtr[d] = 255
                    for c in 0..<3 {
                        let top = (1.0 - fx) * Float(rgb[i00 + c]) + fx * Float(rgb[i10 + c])
                        let bot = (1.0 - fx) * Float(rgb[i01 + c]) + fx * Float(rgb[i11 + c])
                        dstPtr[d + 1 + c] = UInt8(clamping: Int((1.0 - fy) * top + fy * bot))
                    }
                }
            }
        }
    }

    private func finishExport() {
        // Prevent double-call: if finishWriting is already in-flight, bail out.
        guard !isFinishing else {
            print("VideoExporter: finishExport() called again while already finishing – ignored.")
            return
        }
        guard assetWriter?.status == .writing else {
            print("VideoExporter: Cannot finish – writer status is \(assetWriter?.status.rawValue ?? -1)")
            cleanUp(url: nil)
            return
        }
        isFinishing = true
        assetWriterInput?.markAsFinished()
        audioWriterInput?.markAsFinished()
        assetWriter?.finishWriting { [weak self] in
            guard let self = self else { return }
            let url = self.assetWriter?.outputURL
            if let url = url {
                if self.projectionMode == .questTopBottom360 {
                    _ = SpatialMediaMP4Injector.inject(into: url, stereoMode: .topBottom, isHalfSphere: false)
                } else if self.projectionMode == .questSBS360 {
                    _ = SpatialMediaMP4Injector.inject(into: url, stereoMode: .leftRight, isHalfSphere: false)
                }
            }
            DispatchQueue.main.async {
                self.isExporting = false
                self.completion?(url)
            }
        }
    }

    public func cancelExport() {
        guard isExporting && !isFinishing else { return }
        isFinishing = true
        assetWriter?.cancelWriting()
        isExporting = false

        DispatchQueue.main.async {
            self.completion?(nil)
            self.completion = nil
        }
    }

    private func cleanUp(url: URL?) {
        isExporting = false
        completion?(url)
    }

    private func pixelBufferFromImage(image: NSImage, size: CGSize) -> CVPixelBuffer? {
        var pixelBuffer: CVPixelBuffer?
        let options: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]

        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(size.width),
            Int(size.height),
            kCVPixelFormatType_32ARGB,
            options as CFDictionary,
            &pixelBuffer
        )

        guard status == kCVReturnSuccess, let buffer = pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(buffer, [])
        let pixelData = CVPixelBufferGetBaseAddress(buffer)

        let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
        let context = CGContext(
            data: pixelData,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: rgbColorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        )

        guard let cgContext = context else {
            CVPixelBufferUnlockBaseAddress(buffer, [])
            return nil
        }

        // Draw the NSImage into the context
        let graphicsContext = NSGraphicsContext(cgContext: cgContext, flipped: false)
        NSGraphicsContext.current = graphicsContext
        image.draw(in: NSRect(origin: .zero, size: size))
        NSGraphicsContext.current = nil

        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }
}

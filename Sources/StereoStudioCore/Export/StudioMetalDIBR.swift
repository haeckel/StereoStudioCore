import Foundation
import Metal

/// Metal GPU を用いた 2層 LDI（Clean-Plate Push-Pull ＋ 非破壊 Z-Buffer）DIBR エンジン。
///
/// 従来の単層 DIBR（視点別の 1D 穴埋め）では、細い枝葉の破壊や左右独立補完による視野闘争が
/// 避けられなかったため、以下のソース空間クリーンプレート方式を採用する：
/// 1. ソース空間のコンパクトグリッド（最大長辺 768px）上で局所最小深度から多層前景マスクを自動抽出し、
///    2D マルチスケール Push-Pull ピラミッドにより背景クリーンプレート（RGB + 深度）を 1 回だけ生成。
/// 2. Metal Pass 0 (`dibr_refine_depth`): RGB ガイド付き 3×3 Joint Bilateral Upsampling でフル解像度深度を生成。
/// 3. Metal Pass 1 (`dibr_forward_splat`): 細い枝も消さない非破壊 1D スパン Z-Buffer スプラッティング。
/// 4. Metal Pass 2 (`dibr_composite_cleanplate`): クリーンプレート背景を左右視点へ幾何学整合ワープして敷き、
///    その上に 4K 有効画素を厳密逆算で合成（オクルージョン穴と背景側ハローのみクリーンプレートで自然補完）。
public final class StudioMetalDIBR: @unchecked Sendable {
    public static let shared = StudioMetalDIBR()

    private struct DIBRUniforms {
        var width: Int32
        var height: Int32
        var depthW: Int32
        var depthH: Int32
        var bgW: Int32
        var bgH: Int32
        var halfBaseline: Float
        var focusVal: Float
        var depthGamma: Float
        var depthContrast: Float
        var eyeSign: Float
        var tauJump: Float
        var fringeRadius: Int32
        var cropX: Float
        var cropY: Float
        var softEdgeUnmixing: Int32
    }

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let refineDepthPipeline: MTLComputePipelineState?
    private let forwardSplatPipeline: MTLComputePipelineState?
    private let compositePipeline: MTLComputePipelineState?
    private let cropZoomPipeline: MTLComputePipelineState?


    public var isAvailable: Bool {
        refineDepthPipeline != nil
            && forwardSplatPipeline != nil
            && compositePipeline != nil
            && cropZoomPipeline != nil
            && commandQueue != nil
    }

    private init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            self.device = nil
            self.commandQueue = nil
            self.refineDepthPipeline = nil
            self.forwardSplatPipeline = nil
            self.compositePipeline = nil
            self.cropZoomPipeline = nil
            return
        }

        self.device = dev
        self.commandQueue = queue

        var pRefine: MTLComputePipelineState? = nil
        var pSplat: MTLComputePipelineState? = nil
        var pComp: MTLComputePipelineState? = nil
        var pCrop: MTLComputePipelineState? = nil
        do {
            let library = try dev.makeLibrary(source: Self.metalSource, options: nil)
            if let fnRefine = library.makeFunction(name: "dibr_refine_depth"),
               let fnSplat = library.makeFunction(name: "dibr_forward_splat"),
               let fnComp = library.makeFunction(name: "dibr_composite_cleanplate"),
               let fnCrop = library.makeFunction(name: "dibr_crop_zoom") {
                pRefine = try dev.makeComputePipelineState(function: fnRefine)
                pSplat = try dev.makeComputePipelineState(function: fnSplat)
                pComp = try dev.makeComputePipelineState(function: fnComp)
                pCrop = try dev.makeComputePipelineState(function: fnCrop)
            }
        } catch {
            print("[StudioMetalDIBR] Metal shader compile failed: \(error)")
            pRefine = nil
            pSplat = nil
            pComp = nil
            pCrop = nil
        }
        self.refineDepthPipeline = pRefine
        self.forwardSplatPipeline = pSplat
        self.compositePipeline = pComp
        self.cropZoomPipeline = pCrop
    }

    // MARK: - Source-Space Clean-Plate Delegation (StudioCleanPlateGenerator)

    internal static func buildCleanPlate(
        baseRGB: [UInt8],
        width: Int,
        height: Int,
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        halfBaseline: Float,
        depthGamma: Double,
        depthContrast: Double,
        useLaMa: Bool = true,
        highResTileMode: Bool = false
    ) -> (rgb: [UInt8], depth: [Float], width: Int, height: Int) {
        let res = StudioCleanPlateGenerator.generate(
            baseRGB: baseRGB,
            width: width,
            height: height,
            depthMap: disparityMap,
            depthW: depthW,
            depthH: depthH,
            options: StudioCleanPlateOptions(
                useLaMa: useLaMa,
                depthConvention: .nearIsOne,
                isEquirectangular: false,
                highResTileMode: highResTileMode,
                preferredAppFolder: "ViewStereo",
                halfBaselinePx: halfBaseline,
                depthGamma: depthGamma,
                depthContrast: depthContrast
            )
        )
        return (res.backgroundRGB, res.backgroundDepth, res.width, res.height)
    }

    /// 単眼 RGB バッファと正規化視差マップから、Metal GPU で左右ステレオペアを合成する。
    /// Metal が利用できない場合やバッファ生成に失敗した場合は nil を返す（呼び出し元で CPU フォールバック）。
    public func synthesizeStereoPair(
        baseRGB: [UInt8],
        width: Int,
        height: Int,
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        targetDisparityPercent: Double,
        depthGamma: Double,
        depthContrast: Double,
        focusRatio: Double,
        useLaMaCleanPlate: Bool = true,
        autoCropBorders: Bool = true,
        highResCleanPlate: Bool = false,
        softEdgeUnmixing: Bool = true
    ) -> (leftRGB: [UInt8], rightRGB: [UInt8])? {
        guard let device,
              let commandQueue,
              let refineDepthPipeline,
              let forwardSplatPipeline,
              let compositePipeline,
              let cropZoomPipeline else {
            return nil
        }

        let pixelCount = width * height
        let rgbByteCount = pixelCount * 3
        let depthCount = depthW * depthH
        guard pixelCount > 0,
              baseRGB.count >= rgbByteCount,
              depthW > 0, depthH > 0,
              disparityMap.count >= depthCount else {
            return nil
        }

        let maxBaselinePx = Float(width) * Float(max(0.2, min(8.0, targetDisparityPercent)) / 100.0)
        let halfBaseline = maxBaselinePx * 0.5
        let focusVal = Float(max(0.0, min(1.0, focusRatio)))
        let depthScale = max(1.0 as Float, Float(width) / Float(max(1, depthW)))
        let tauJump = max(0.04, min(0.14, 2.0 / max(halfBaseline, 1.0)))
        // 背景側ハロー除去半径（前景や細い枝は絶対に削らず、穴の背景側の縁だけ穏やかにクリーンプレートへ馴染ませる）
        let fringeRadius = Int32(max(2, min(10, Int(ceil(depthScale * 1.4)))))

        // 自動エッジクロップ幅（左右の背景シフト欠損帯を等倍アスペクト維持で切り落とし、端の横引き伸ばしを根絶）
        let maxShiftEdge = max(focusVal, 1.0 - focusVal) * halfBaseline
        let cropX: Float = autoCropBorders ? min(Float(width) * 0.10, ceil(maxShiftEdge) + 2.0) : 0.0
        let cropY: Float = autoCropBorders ? (cropX * Float(height) / Float(max(1, width))) : 0.0
        let shouldCrop = autoCropBorders && cropX >= 1.0 && Float(width) - 2.0 * cropX >= 16.0 && Float(height) - 2.0 * cropY >= 16.0

        // 1. ソース空間で背景クリーンプレート（RGB + 深度）を 1 回だけ生成
        let cleanPlate = Self.buildCleanPlate(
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

        var uniformsL = DIBRUniforms(
            width: Int32(width),
            height: Int32(height),
            depthW: Int32(depthW),
            depthH: Int32(depthH),
            bgW: Int32(cleanPlate.width),
            bgH: Int32(cleanPlate.height),
            halfBaseline: halfBaseline,
            focusVal: focusVal,
            depthGamma: Float(depthGamma),
            depthContrast: Float(depthContrast),
            eyeSign: 1.0,
            tauJump: tauJump,
            fringeRadius: fringeRadius,
            cropX: shouldCrop ? cropX : 0.0,
            cropY: shouldCrop ? cropY : 0.0,
            softEdgeUnmixing: softEdgeUnmixing ? 1 : 0
        )
        var uniformsR = uniformsL
        uniformsR.eyeSign = -1.0

        guard let inRGBBuf = baseRGB.withUnsafeBytes({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: rgbByteCount, options: .storageModeShared)
        }),
        let dispBuf = disparityMap.withUnsafeBytes({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: depthCount * MemoryLayout<Float>.size, options: .storageModeShared)
        }),
        let bgRGBBuf = cleanPlate.rgb.withUnsafeBytes({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: cleanPlate.rgb.count, options: .storageModeShared)
        }),
        let bgDepthBuf = cleanPlate.depth.withUnsafeBytes({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: cleanPlate.depth.count * MemoryLayout<Float>.size, options: .storageModeShared)
        }),
        let refinedDepthBuf = device.makeBuffer(length: pixelCount * MemoryLayout<Float>.size, options: .storageModePrivate),
        let warpedDepthLBuf = device.makeBuffer(length: pixelCount * MemoryLayout<UInt32>.size, options: .storageModePrivate),
        let warpedDepthRBuf = device.makeBuffer(length: pixelCount * MemoryLayout<UInt32>.size, options: .storageModePrivate),
        let outLeftBuf = device.makeBuffer(length: rgbByteCount, options: .storageModeShared),
        let outRightBuf = device.makeBuffer(length: rgbByteCount, options: .storageModeShared),
        let commandBuffer = commandQueue.makeCommandBuffer() else {
            return nil
        }

        let tempLeftBuf: MTLBuffer? = shouldCrop ? device.makeBuffer(length: rgbByteCount, options: .storageModePrivate) : nil
        let tempRightBuf: MTLBuffer? = shouldCrop ? device.makeBuffer(length: rgbByteCount, options: .storageModePrivate) : nil
        if shouldCrop && (tempLeftBuf == nil || tempRightBuf == nil) {
            return nil
        }
        let compDstL = tempLeftBuf ?? outLeftBuf
        let compDstR = tempRightBuf ?? outRightBuf

        // Z-Buffer を 0 クリア（0 = 未書き込み / オクルージョン穴）
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.fill(buffer: warpedDepthLBuf, range: 0..<(pixelCount * MemoryLayout<UInt32>.size), value: 0)
            blit.fill(buffer: warpedDepthRBuf, range: 0..<(pixelCount * MemoryLayout<UInt32>.size), value: 0)
            blit.endEncoding()
        } else {
            return nil
        }

        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)

        func dispatch2D(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState) {
            let w = min(16, pipeline.threadExecutionWidth)
            let h = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / max(1, w)))
            encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
        }

        // Pass 0: RGB エッジガイド付き 3x3 Joint Bilateral Upsampling
        guard let enc0 = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc0.setComputePipelineState(refineDepthPipeline)
        enc0.setBuffer(inRGBBuf, offset: 0, index: 0)
        enc0.setBuffer(dispBuf, offset: 0, index: 1)
        enc0.setBuffer(refinedDepthBuf, offset: 0, index: 2)
        enc0.setBytes(&uniformsL, length: MemoryLayout<DIBRUniforms>.size, index: 3)
        dispatch2D(enc0, pipeline: refineDepthPipeline)
        enc0.endEncoding()

        // Pass 1: 非破壊 1D スパン Z-Buffer スプラッティング（細い枝も消さずに保持）
        guard let enc1 = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc1.setComputePipelineState(forwardSplatPipeline)
        enc1.setBuffer(refinedDepthBuf, offset: 0, index: 0)
        enc1.setBuffer(warpedDepthLBuf, offset: 0, index: 1)
        enc1.setBytes(&uniformsL, length: MemoryLayout<DIBRUniforms>.size, index: 2)
        dispatch2D(enc1, pipeline: forwardSplatPipeline)

        enc1.setBuffer(refinedDepthBuf, offset: 0, index: 0)
        enc1.setBuffer(warpedDepthRBuf, offset: 0, index: 1)
        enc1.setBytes(&uniformsR, length: MemoryLayout<DIBRUniforms>.size, index: 2)
        dispatch2D(enc1, pipeline: forwardSplatPipeline)
        enc1.endEncoding()

        // Pass 2: クリーンプレート背景ワープ ＋ 4K 有効画素の精密合成（Premultiplied Alpha ＋ Color Unmixing）
        guard let enc2 = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc2.setComputePipelineState(compositePipeline)
        enc2.setBuffer(inRGBBuf, offset: 0, index: 0)
        enc2.setBuffer(warpedDepthLBuf, offset: 0, index: 1)
        enc2.setBuffer(bgRGBBuf, offset: 0, index: 2)
        enc2.setBuffer(bgDepthBuf, offset: 0, index: 3)
        enc2.setBuffer(compDstL, offset: 0, index: 4)
        enc2.setBytes(&uniformsL, length: MemoryLayout<DIBRUniforms>.size, index: 5)
        enc2.setBuffer(refinedDepthBuf, offset: 0, index: 6)
        dispatch2D(enc2, pipeline: compositePipeline)

        enc2.setBuffer(inRGBBuf, offset: 0, index: 0)
        enc2.setBuffer(warpedDepthRBuf, offset: 0, index: 1)
        enc2.setBuffer(bgRGBBuf, offset: 0, index: 2)
        enc2.setBuffer(bgDepthBuf, offset: 0, index: 3)
        enc2.setBuffer(compDstR, offset: 0, index: 4)
        enc2.setBytes(&uniformsR, length: MemoryLayout<DIBRUniforms>.size, index: 5)
        enc2.setBuffer(refinedDepthBuf, offset: 0, index: 6)
        dispatch2D(enc2, pipeline: compositePipeline)
        enc2.endEncoding()

        // Pass 3: 等倍アスペクト自動エッジクロップ（Catmull-Rom バイキュービックで鮮鋭度維持）
        if shouldCrop, let tL = tempLeftBuf, let tR = tempRightBuf {
            guard let enc3 = commandBuffer.makeComputeCommandEncoder() else { return nil }
            enc3.setComputePipelineState(cropZoomPipeline)
            enc3.setBuffer(tL, offset: 0, index: 0)
            enc3.setBuffer(outLeftBuf, offset: 0, index: 1)
            enc3.setBytes(&uniformsL, length: MemoryLayout<DIBRUniforms>.size, index: 2)
            dispatch2D(enc3, pipeline: cropZoomPipeline)

            enc3.setBuffer(tR, offset: 0, index: 0)
            enc3.setBuffer(outRightBuf, offset: 0, index: 1)
            enc3.setBytes(&uniformsR, length: MemoryLayout<DIBRUniforms>.size, index: 2)
            dispatch2D(enc3, pipeline: cropZoomPipeline)
            enc3.endEncoding()
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if commandBuffer.status != .completed {
            return nil
        }

        var leftRGB = [UInt8](repeating: 0, count: rgbByteCount)
        var rightRGB = [UInt8](repeating: 0, count: rgbByteCount)
        _ = leftRGB.withUnsafeMutableBytes { dst in
            memcpy(dst.baseAddress!, outLeftBuf.contents(), rgbByteCount)
        }
        _ = rightRGB.withUnsafeMutableBytes { dst in
            memcpy(dst.baseAddress!, outRightBuf.contents(), rgbByteCount)
        }
        return (leftRGB, rightRGB)
    }

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct DIBRUniforms {
        int width;
        int height;
        int depthW;
        int depthH;
        int bgW;
        int bgH;
        float halfBaseline;
        float focusVal;
        float depthGamma;
        float depthContrast;
        float eyeSign;
        float tauJump;
        int fringeRadius;
        float cropX;
        float cropY;
        int softEdgeUnmixing;
    };

    constant float DEPTH_SCALE = 16777214.0f;

    inline uint encodeDepth(float d) {
        return uint(clamp(d, 0.0f, 1.0f) * DEPTH_SCALE) + 1u;
    }

    inline float decodeDepth(uint enc) {
        return float(enc - 1u) / DEPTH_SCALE;
    }

    inline float3 loadRGB(device const uchar* rgb, int width, int x, int y) {
        int idx = (y * width + x) * 3;
        return float3(float(rgb[idx]), float(rgb[idx + 1]), float(rgb[idx + 2]));
    }

    inline float3 sampleRGBLinear(device const uchar* baseRGB, int width, int y, float srcX) {
        float clX = clamp(srcX, 0.0f, float(width - 1));
        int ix0 = int(clX);
        int ix1 = min(width - 1, ix0 + 1);
        float fx = clX - float(ix0);
        int idx0 = (y * width + ix0) * 3;
        int idx1 = (y * width + ix1) * 3;

        float3 c0 = float3(float(baseRGB[idx0]), float(baseRGB[idx0 + 1]), float(baseRGB[idx0 + 2]));
        float3 c1 = float3(float(baseRGB[idx1]), float(baseRGB[idx1 + 1]), float(baseRGB[idx1 + 2]));
        return mix(c0, c1, fx);
    }

    // 深度不連続エッジでの異深度画素（奥の背景色）の誤混入を防ぐ Depth-Aware 線形サンプリング
    inline float3 sampleRGBDepthAware(
        device const uchar* baseRGB,
        device const float* refinedDepth,
        int width,
        int y,
        float srcX,
        float dOut,
        float tauJump
    ) {
        float clX = clamp(srcX, 0.0f, float(width - 1));
        int ix0 = int(clX);
        int ix1 = min(width - 1, ix0 + 1);
        float fx = clX - float(ix0);
        int row = y * width;
        float d0 = refinedDepth[row + ix0];
        float d1 = refinedDepth[row + ix1];
        float diff0 = abs(d0 - dOut);
        float diff1 = abs(d1 - dOut);
        if (diff0 > tauJump && diff1 <= tauJump) {
            fx = 1.0f;
        } else if (diff1 > tauJump && diff0 <= tauJump) {
            fx = 0.0f;
        }
        int idx0 = (row + ix0) * 3;
        int idx1 = (row + ix1) * 3;
        float3 c0 = float3(float(baseRGB[idx0]), float(baseRGB[idx0 + 1]), float(baseRGB[idx0 + 2]));
        float3 c1 = float3(float(baseRGB[idx1]), float(baseRGB[idx1 + 1]), float(baseRGB[idx1 + 2]));
        return mix(c0, c1, fx);
    }

    inline float sampleFloatBilinear(device const float* map, int w, int h, float u, float v) {
        float gx = clamp(u, 0.0f, 1.0f) * float(w) - 0.5f;
        float gy = clamp(v, 0.0f, 1.0f) * float(h) - 0.5f;
        int x0 = clamp(int(floor(gx)), 0, w - 1);
        int y0 = clamp(int(floor(gy)), 0, h - 1);
        int x1 = min(w - 1, x0 + 1);
        int y1 = min(h - 1, y0 + 1);
        float fx = clamp(gx - float(x0), 0.0f, 1.0f);
        float fy = clamp(gy - float(y0), 0.0f, 1.0f);
        float v00 = map[y0 * w + x0];
        float v10 = map[y0 * w + x1];
        float v01 = map[y1 * w + x0];
        float v11 = map[y1 * w + x1];
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    inline float3 sampleRGBBilinear2D(device const uchar* rgb, int w, int h, float u, float v) {
        float gx = clamp(u, 0.0f, 1.0f) * float(w) - 0.5f;
        float gy = clamp(v, 0.0f, 1.0f) * float(h) - 0.5f;
        int x0 = clamp(int(floor(gx)), 0, w - 1);
        int y0 = clamp(int(floor(gy)), 0, h - 1);
        int x1 = min(w - 1, x0 + 1);
        int y1 = min(h - 1, y0 + 1);
        float fx = clamp(gx - float(x0), 0.0f, 1.0f);
        float fy = clamp(gy - float(y0), 0.0f, 1.0f);
        float3 c00 = loadRGB(rgb, w, x0, y0);
        float3 c10 = loadRGB(rgb, w, x1, y0);
        float3 c01 = loadRGB(rgb, w, x0, y1);
        float3 c11 = loadRGB(rgb, w, x1, y1);
        return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    }

    // Pass 0: RGB エッジガイド付き 3x3 Joint Bilateral Upsampling + ガンマ/コントラスト
    kernel void dibr_refine_depth(
        device const uchar* baseRGB [[buffer(0)]],
        device const float* disparityMap [[buffer(1)]],
        device float* refinedDepth [[buffer(2)]],
        constant DIBRUniforms& u [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = int(gid.x);
        int y = int(gid.y);
        if (x >= u.width || y >= u.height) {
            return;
        }

        float3 centerColor = loadRGB(baseRGB, u.width, x, y);

        float uu = (float(x) + 0.5f) / float(u.width);
        float vv = (float(y) + 0.5f) / float(u.height);
        float gx = uu * float(u.depthW) - 0.5f;
        float gy = vv * float(u.depthH) - 0.5f;
        int cx = clamp(int(round(gx)), 0, u.depthW - 1);
        int cy = clamp(int(round(gy)), 0, u.depthH - 1);

        float scaleX = float(u.width) / float(u.depthW);
        float scaleY = float(u.height) / float(u.depthH);

        const float invTwoSigmaS2 = 1.0f / (2.0f * 1.05f * 1.05f);
        const float invTwoSigmaC2 = 1.0f / (2.0f * 26.0f * 26.0f);

        float sumW = 0.0f;
        float sumD = 0.0f;

        for (int dy = -1; dy <= 1; dy++) {
            int sy = clamp(cy + dy, 0, u.depthH - 1);
            float dGy = float(sy) - gy;
            int refY = clamp(int(round((float(sy) + 0.5f) * scaleY - 0.5f)), 0, u.height - 1);

            for (int dx = -1; dx <= 1; dx++) {
                int sx = clamp(cx + dx, 0, u.depthW - 1);
                float dGx = float(sx) - gx;
                int refX = clamp(int(round((float(sx) + 0.5f) * scaleX - 0.5f)), 0, u.width - 1);

                float3 refColor = loadRGB(baseRGB, u.width, refX, refY);
                float3 diff = refColor - centerColor;
                float colorDist2 = dot(diff, diff);
                float spatialDist2 = dGx * dGx + dGy * dGy;

                float w = exp(-spatialDist2 * invTwoSigmaS2 - colorDist2 * invTwoSigmaC2);
                float dSample = disparityMap[sy * u.depthW + sx];
                sumW += w;
                sumD += w * dSample;
            }
        }

        float d = (sumW > 1e-6f) ? (sumD / sumW) : disparityMap[cy * u.depthW + cx];
        d = clamp(d, 0.0f, 1.0f);

        if (abs(u.depthGamma - 1.0f) > 0.01f) {
            d = pow(max(0.0001f, d), 1.0f / max(0.2f, u.depthGamma));
        }
        if (abs(u.depthContrast) > 0.01f) {
            float s = d * d * (3.0f - 2.0f * d);
            d = (1.0f - u.depthContrast) * d + u.depthContrast * s;
        }
        refinedDepth[y * u.width + x] = clamp(d, 0.0f, 1.0f);
    }

    // Pass 1: 非破壊 1D スパン Z-Buffer スプラッティング（細い枝も消さずに保持しつつ、急峻な斜面中腹のみスキップ）
    kernel void dibr_forward_splat(
        device const float* refinedDepth [[buffer(0)]],
        device atomic_uint* warpedDepth [[buffer(1)]],
        constant DIBRUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int x = int(gid.x);
        int y = int(gid.y);
        if (x >= u.width || y >= u.height) {
            return;
        }

        int row = y * u.width;
        float d0 = refinedDepth[row + x];

        // 狭い窓（±2px）で単調な急峻斜面の中腹のみをフライングピクセルとして除外（細い枝の頂点は保護！）
        float dL2 = refinedDepth[row + max(0, x - 2)];
        float dR2 = refinedDepth[row + min(u.width - 1, x + 2)];
        float span2 = abs(dR2 - dL2);
        if (span2 > u.tauJump * 1.2f) {
            float lo = min(dL2, dR2);
            float hi = max(dL2, dR2);
            if (d0 > lo + 0.15f * span2 && d0 < hi - 0.15f * span2) {
                return;
            }
        }

        float dst0 = float(x) + u.eyeSign * (d0 - u.focusVal) * u.halfBaseline;
        int px0 = int(round(dst0));
        if (px0 >= 0 && px0 < u.width) {
            atomic_fetch_max_explicit(&warpedDepth[row + px0], encodeDepth(d0), memory_order_relaxed);
        }

        // 連続面のみ 1D スパンをラスタライズ（深度不連続エッジは切断して引き伸ばしを防止）
        if (x + 1 < u.width) {
            float d1 = refinedDepth[row + x + 1];
            if (abs(d1 - d0) < u.tauJump * 0.65f) {
                float dst1 = float(x + 1) + u.eyeSign * (d1 - u.focusVal) * u.halfBaseline;
                if (dst1 > dst0) {
                    int startPx = max(0, int(ceil(dst0)));
                    int endPx = min(u.width - 1, int(floor(dst1)));
                    if (endPx >= startPx && (endPx - startPx) <= 20) {
                        float invSpan = 1.0f / max(1e-5f, dst1 - dst0);
                        for (int px = startPx; px <= endPx; px++) {
                            float t = clamp((float(px) - dst0) * invSpan, 0.0f, 1.0f);
                            float dInterp = mix(d0, d1, t);
                            atomic_fetch_max_explicit(&warpedDepth[row + px], encodeDepth(dInterp), memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    // Pass 2: クリーンプレート背景ワープ ＋ 4K 有効画素の厳密合成（Premultiplied Alpha ＋ Color Unmixing）
    kernel void dibr_composite_cleanplate(
        device const uchar* baseRGB [[buffer(0)]],
        device const uint* warpedDepth [[buffer(1)]],
        device const uchar* bgRGB [[buffer(2)]],
        device const float* bgDepth [[buffer(3)]],
        device uchar* outRGB [[buffer(4)]],
        constant DIBRUniforms& u [[buffer(5)]],
        device const float* refinedDepth [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int px = int(gid.x);
        int y = int(gid.y);
        if (px >= u.width || y >= u.height) {
            return;
        }

        int row = y * u.width;
        int idx = row + px;
        int dst = idx * 3;
        float vv = (float(y) + 0.5f) / float(u.height);
        float uu = (float(px) + 0.5f) / float(u.width);

        // クリーンプレート背景を左右視点へ幾何学ワープ（左右で 100% 同一の連続背景テクスチャ）
        float dBg = sampleFloatBilinear(bgDepth, u.bgW, u.bgH, uu, vv);
        float srcBgX = float(px) - u.eyeSign * (dBg - u.focusVal) * u.halfBaseline;
        float bgU = clamp((srcBgX + 0.5f) / float(u.width), 0.0f, 1.0f);
        float3 cleanColor = sampleRGBBilinear2D(bgRGB, u.bgW, u.bgH, bgU, vv);

        uint enc = warpedDepth[idx];
        if (enc == 0u) {
            // 真のオクルージョン穴 → クリーンプレート背景をそのまま出力（横縞ゼロ・視野闘争ゼロ）
            outRGB[dst] = uchar(clamp(int(round(cleanColor.r)), 0, 255));
            outRGB[dst + 1] = uchar(clamp(int(round(cleanColor.g)), 0, 255));
            outRGB[dst + 2] = uchar(clamp(int(round(cleanColor.b)), 0, 255));
            return;
        }

        float dOut = decodeDepth(enc);
        float srcX = float(px) - u.eyeSign * (dOut - u.focusVal) * u.halfBaseline;
        float3 fgOrBgColor = (u.softEdgeUnmixing != 0)
            ? sampleRGBDepthAware(baseRGB, refinedDepth, u.width, y, srcX, dOut, u.tauJump)
            : sampleRGBLinear(baseRGB, u.width, y, srcX);

        // 前景シルエット最外周（1〜2px）の Premultiplied Alpha ＋ Color Unmixing:
        // 観測式 C_obs = alpha * F + (1 - alpha) * B_orig から元背景色 B_orig を非除算で逆算除去し、
        // 視差移動先の新背景 B_new (cleanColor) 上へハローゼロで合成する。
        // 前景内部・極細 1px 枝・異色ハイライトは安全ガードで 100% 無改変保持。
        if (u.softEdgeUnmixing != 0) {
            float srcU = clamp((srcX + 0.5f) / float(u.width), 0.0f, 1.0f);
            float dOrigBg = sampleFloatBilinear(bgDepth, u.bgW, u.bgH, srcU, vv);

            if (dOut > dOrigBg + 0.055f) {
                int leftEdgeDist = 3;
                int rightEdgeDist = 3;
                for (int k = 1; k <= 2; k++) {
                    int nxL = px - k;
                    if (nxL >= 0) {
                        uint eL = warpedDepth[row + nxL];
                        if (eL == 0u || (dOut - decodeDepth(eL)) > u.tauJump) {
                            leftEdgeDist = min(leftEdgeDist, k);
                        }
                    }
                    int nxR = px + k;
                    if (nxR < u.width) {
                        uint eR = warpedDepth[row + nxR];
                        if (eR == 0u || (dOut - decodeDepth(eR)) > u.tauJump) {
                            rightEdgeDist = min(rightEdgeDist, k);
                        }
                    }
                }

                int minEdgeDist = min(leftEdgeDist, rightEdgeDist);
                if (minEdgeDist <= 2) {
                    int srcXi = clamp(int(round(srcX)), 0, u.width - 1);
                    float3 origBgColor = sampleRGBBilinear2D(bgRGB, u.bgW, u.bgH, srcU, vv);

                    // 前景内側方向の決定（片側境界なら反対側、両側境界ならソース深度最大側）
                    int inwardDir = 0;
                    if (leftEdgeDist < rightEdgeDist) {
                        inwardDir = 1;
                    } else if (rightEdgeDist < leftEdgeDist) {
                        inwardDir = -1;
                    } else {
                        float dSL = (srcXi > 0) ? refinedDepth[row + srcXi - 1] : -1.0f;
                        float dSR = (srcXi + 1 < u.width) ? refinedDepth[row + srcXi + 1] : -1.0f;
                        if (dSL > dSR + 0.005f) {
                            inwardDir = -1;
                        } else if (dSR > dSL + 0.005f) {
                            inwardDir = 1;
                        }
                    }

                    // ソース画像上で前景内側 1..3px の純粋前景サンプル F_ref を探索
                    // （幅 1px の極細枝では内側画素が背景のため見つからず、枝の芯は 100% 保護される）
                    bool hasRefFG = false;
                    float3 refFG = fgOrBgColor;
                    float bestScore = -1.0f;
                    if (inwardDir != 0) {
                        for (int step = 1; step <= 3; step++) {
                            int sx = srcXi + inwardDir * step;
                            if (sx < 0 || sx >= u.width) break;
                            float dCand = refinedDepth[row + sx];
                            if (dCand >= dOut - 0.02f && dCand > dOrigBg + 0.055f) {
                                float3 cCand = loadRGB(baseRGB, u.width, sx, y);
                                float distBg2 = dot(cCand - origBgColor, cCand - origBgColor);
                                // 境界から 2px 内側を優先しつつ背景色から明確に離れた純粋前景を採用
                                float stepWeight = (step == 1) ? 0.85f : 1.0f;
                                float score = distBg2 * stepWeight;
                                if (score > bestScore) {
                                    bestScore = score;
                                    refFG = cCand;
                                    hasRefFG = true;
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    if (hasRefFG) {
                        float3 v = refFG - origBgColor;
                        float vLen2 = dot(v, v);
                        // 色差が小さい（< 24）領域はハローが視認不能かつ射影不安定のため無改変
                        if (vLen2 >= 576.0f) {
                            float3 diffObs = fgOrBgColor - origBgColor;
                            float alphaRaw = clamp(dot(diffObs, v) / vLen2, 0.0f, 1.0f);
                            if (alphaRaw < 0.96f) {
                                float3 perp = diffObs - alphaRaw * v;
                                float relErr = sqrt(dot(perp, perp) / vLen2);
                                // 直交残差ガード: 第 3 の色（異色ハイライト・別物体）は Unmixing を自動バイパス
                                if (relErr < 0.38f) {
                                    float tErr = clamp((relErr - 0.15f) / (0.38f - 0.15f), 0.0f, 1.0f);
                                    float conf = 1.0f - (tErr * tErr * (3.0f - 2.0f * tErr));
                                    if (minEdgeDist == 2) {
                                        conf *= 0.75f;
                                    }
                                    float alpha = mix(1.0f, max(0.05f, alphaRaw), conf);
                                    // 除算ゼロ Premultiplied Alpha Color Unmixing: P_fg = clamp(C_obs - (1 - alpha) * B_orig, 0, alpha * 255)
                                    float3 premulFG = clamp(fgOrBgColor - (1.0f - alpha) * origBgColor, float3(0.0f), float3(alpha * 255.0f));
                                    float3 comp = premulFG + (1.0f - alpha) * cleanColor;
                                    outRGB[dst] = uchar(clamp(int(round(comp.r)), 0, 255));
                                    outRGB[dst + 1] = uchar(clamp(int(round(comp.g)), 0, 255));
                                    outRGB[dst + 2] = uchar(clamp(int(round(comp.b)), 0, 255));
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 背景側フリンジ（穴の背景側の縁だけ穏やかにクリーンプレートへフェザーしてハローを除去）
        // 前景（dOut > dBg + 0.055）および細い枝は一切削らない！
        float blendToClean = 0.0f;
        if (dOut <= dBg + 0.055f) {
            int dirToHole = (u.eyeSign > 0.0f) ? 1 : -1;
            int minHoleDist = u.fringeRadius + 1;
            for (int k = 1; k <= u.fringeRadius; k++) {
                int nx = px + dirToHole * k;
                if (nx >= 0 && nx < u.width && warpedDepth[row + nx] == 0u) {
                    minHoleDist = k;
                    break;
                }
            }
            if (minHoleDist <= u.fringeRadius) {
                // 穴のすぐ背景側 1..fringeRadius px を滑らかにクリーンプレートへフェザー
                float t = float(minHoleDist - 1) / float(max(1, u.fringeRadius));
                blendToClean = 1.0f - (t * t * (3.0f - 2.0f * t));
            }
        }

        float3 finalColor = mix(fgOrBgColor, cleanColor, blendToClean);
        outRGB[dst] = uchar(clamp(int(round(finalColor.r)), 0, 255));
        outRGB[dst + 1] = uchar(clamp(int(round(finalColor.g)), 0, 255));
        outRGB[dst + 2] = uchar(clamp(int(round(finalColor.b)), 0, 255));
    }

    inline float4 catmullRomWeights(float f) {
        float f2 = f * f;
        float f3 = f2 * f;
        return float4(
            -0.5f * f3 + f2 - 0.5f * f,
             1.5f * f3 - 2.5f * f2 + 1.0f,
            -1.5f * f3 + 2.0f * f2 + 0.5f * f,
             0.5f * f3 - 0.5f * f2
        );
    }

    // Pass 3: 等倍アスペクト自動エッジクロップ（Catmull-Rom バイキュービック補間で 4K 鮮鋭度を維持）
    kernel void dibr_crop_zoom(
        device const uchar* inRGB [[buffer(0)]],
        device uchar* outRGB [[buffer(1)]],
        constant DIBRUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int px = int(gid.x);
        int y = int(gid.y);
        if (px >= u.width || y >= u.height) {
            return;
        }

        float denomX = float(max(1, u.width - 1));
        float denomY = float(max(1, u.height - 1));
        float innerW = max(1.0f, float(u.width - 1) - 2.0f * u.cropX);
        float innerH = max(1.0f, float(u.height - 1) - 2.0f * u.cropY);

        float srcX = u.cropX + (float(px) / denomX) * innerW;
        float srcY = u.cropY + (float(y) / denomY) * innerH;

        int ix = int(floor(srcX));
        int iy = int(floor(srcY));
        float fx = srcX - float(ix);
        float fy = srcY - float(iy);

        float4 wx = catmullRomWeights(fx);
        float4 wy = catmullRomWeights(fy);

        float3 acc = float3(0.0f);
        for (int j = -1; j <= 2; j++) {
            int sy = clamp(iy + j, 0, u.height - 1);
            float3 rowSum = float3(0.0f);
            for (int i = -1; i <= 2; i++) {
                int sx = clamp(ix + i, 0, u.width - 1);
                rowSum += loadRGB(inRGB, u.width, sx, sy) * wx[i + 1];
            }
            acc += rowSum * wy[j + 1];
        }

        int dst = (y * u.width + px) * 3;
        outRGB[dst] = uchar(clamp(int(round(acc.r)), 0, 255));
        outRGB[dst + 1] = uchar(clamp(int(round(acc.g)), 0, 255));
        outRGB[dst + 2] = uchar(clamp(int(round(acc.b)), 0, 255));
    }
    """
}

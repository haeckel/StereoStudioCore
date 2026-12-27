import Accelerate
import CoreML
import Foundation
import Metal

// MARK: - Zero-Copy Correlation Output Wrapper

/// `MTLBuffer(.storageModeShared)` のメモリ領域を直接 `MLMultiArray` としてラップするゼロコピーコンテナ。
/// 推論ループ中はこのインスタンスへの強参照を維持することでバッファ生存期間を保証する。
internal final class StudioRAFTZeroCopyCorrelationBuffer {
    let buffer: MTLBuffer
    let multiArray: MLMultiArray
    let w8: Int
    let h8: Int

    init(device: MTLDevice, w8: Int, h8: Int) throws {
        let count = 324 * w8 * h8
        let rawBytes = count * MemoryLayout<Float>.stride
        let alignedBytes = ((rawBytes + 4095) / 4096) * 4096
        guard let buf = device.makeBuffer(length: alignedBytes, options: .storageModeShared) else {
            throw StudioRAFTFlowError.predictionFailed("Failed to allocate shared Metal correlation buffer (\(alignedBytes) bytes)")
        }
        let arr = try MLMultiArray(
            dataPointer: buf.contents(),
            shape: [1, 324, NSNumber(value: h8), NSNumber(value: w8)],
            dataType: .float32,
            strides: [
                NSNumber(value: 324 * h8 * w8),
                NSNumber(value: h8 * w8),
                NSNumber(value: w8),
                1
            ],
            deallocator: nil
        )
        self.buffer = buf
        self.multiArray = arr
        self.w8 = w8
        self.h8 = h8
    }
}

// MARK: - Contiguous Float Extraction Helper

internal enum StudioRAFTTensorUtils {
    /// `MLMultiArray`（任意ストライド・FP32/FP16）を連続な `[Float]` へ抽出する
    static func extractContiguousFloats(_ arr: MLMultiArray) -> [Float] {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        let total = shape.reduce(1, *)
        guard total > 0 else { return [] }

        var isContiguous = true
        var expected = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            if strides[i] != expected {
                isContiguous = false
                break
            }
            expected *= shape[i]
        }

        var out = [Float](repeating: 0, count: total)
        if arr.dataType == .float32 && isContiguous {
            let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
            out.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: src, count: total)
            }
            return out
        }

        precondition(shape.count == 4, "Expected 4D NCHW MLMultiArray, got \(shape)")
        let n0 = shape[0], n1 = shape[1], n2 = shape[2], n3 = shape[3]
        let s0 = strides[0], s1 = strides[1], s2 = strides[2], s3 = strides[3]

        if arr.dataType == .float32 {
            let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
            var idx = 0
            for a in 0..<n0 {
                for b in 0..<n1 {
                    for c in 0..<n2 {
                        let base = a * s0 + b * s1 + c * s2
                        for d in 0..<n3 {
                            out[idx] = src[base + d * s3]
                            idx += 1
                        }
                    }
                }
            }
        } else if arr.dataType == .float16 {
            let src = arr.dataPointer.assumingMemoryBound(to: Float16.self)
            var idx = 0
            for a in 0..<n0 {
                for b in 0..<n1 {
                    for c in 0..<n2 {
                        let base = a * s0 + b * s1 + c * s2
                        for d in 0..<n3 {
                            out[idx] = Float(src[base + d * s3])
                            idx += 1
                        }
                    }
                }
            }
        }
        return out
    }
}

// MARK: - Metal On-The-Fly 4-Level 9x9 Correlation Engine

/// RAFT の 4 レベル × 9×9 局所相関ボリュームをオンザフライ計算する Metal エンジン。
/// - 特徴マップを `half4` NHWC（帯域半減）へ事前転置し、内積は FP32 累積＋FP32 座標で高精度計算。
/// - 10-float スライド列バッファによるレジスタスピルゼロ構成。
/// - 出力は `StudioRAFTZeroCopyCorrelationBuffer` により Core ML へゼロコピー受け渡し。
internal final class StudioRAFTMetalCorrelation: @unchecked Sendable {

    struct FeaturePyramidMetal {
        let fBuf: MTLBuffer
        let gBufs: [(buffer: MTLBuffer, width: Int, height: Int)]
        let w8: Int
        let h8: Int
    }

    private struct CorrParams {
        var w8: UInt32
        var h8: UInt32
        var gW: (UInt32, UInt32, UInt32, UInt32)
        var gH: (UInt32, UInt32, UInt32, UInt32)
    }

    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let transposePSO: MTLComputePipelineState
    private let lookupPSO: MTLComputePipelineState

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            return nil
        }
        do {
            let lib = try dev.makeLibrary(source: Self.metalSource, options: nil)
            guard let fnTrans = lib.makeFunction(name: "raft_nchw_to_nhwc_half256"),
                  let fnLookup = lib.makeFunction(name: "raft_corr_lookup_fast") else {
                return nil
            }
            self.device = dev
            self.commandQueue = queue
            self.transposePSO = try dev.makeComputePipelineState(function: fnTrans)
            self.lookupPSO = try dev.makeComputePipelineState(function: fnLookup)
        } catch {
            return nil
        }
    }

    func preparePyramid(
        f: MLMultiArray,
        g0: MLMultiArray,
        g1: MLMultiArray,
        g2: MLMultiArray,
        g3: MLMultiArray
    ) throws -> FeaturePyramidMetal {
        let fEntry = try toNHWCHalfBuffer(f)
        let gEntries = try [g0, g1, g2, g3].map { try toNHWCHalfBuffer($0) }
        return FeaturePyramidMetal(
            fBuf: fEntry.buffer,
            gBufs: gEntries,
            w8: fEntry.width,
            h8: fEntry.height
        )
    }

    func makeFlowBuffer(w8: Int, h8: Int) throws -> MTLBuffer {
        let byteLen = 2 * w8 * h8 * MemoryLayout<Float>.stride
        guard let buf = device.makeBuffer(length: byteLen, options: .storageModeShared) else {
            throw StudioRAFTFlowError.predictionFailed("Failed to allocate Metal flow buffer")
        }
        return buf
    }

    func lookup(
        fBuf: MTLBuffer,
        gBufs: [(buffer: MTLBuffer, width: Int, height: Int)],
        flow: MLMultiArray,
        flowBuf: MTLBuffer,
        outZeroCopy: StudioRAFTZeroCopyCorrelationBuffer
    ) throws {
        let flowFloats = StudioRAFTTensorUtils.extractContiguousFloats(flow)
        flowFloats.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                flowBuf.contents().assumingMemoryBound(to: Float.self).update(from: base, count: flowFloats.count)
            }
        }

        var params = CorrParams(
            w8: UInt32(outZeroCopy.w8),
            h8: UInt32(outZeroCopy.h8),
            gW: (UInt32(gBufs[0].width), UInt32(gBufs[1].width), UInt32(gBufs[2].width), UInt32(gBufs[3].width)),
            gH: (UInt32(gBufs[0].height), UInt32(gBufs[1].height), UInt32(gBufs[2].height), UInt32(gBufs[3].height))
        )

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw StudioRAFTFlowError.predictionFailed("Failed to create Metal command encoder for RAFT correlation")
        }
        enc.setComputePipelineState(lookupPSO)
        enc.setBuffer(fBuf, offset: 0, index: 0)
        enc.setBuffer(gBufs[0].buffer, offset: 0, index: 1)
        enc.setBuffer(gBufs[1].buffer, offset: 0, index: 2)
        enc.setBuffer(gBufs[2].buffer, offset: 0, index: 3)
        enc.setBuffer(gBufs[3].buffer, offset: 0, index: 4)
        enc.setBuffer(flowBuf, offset: 0, index: 5)
        enc.setBuffer(outZeroCopy.buffer, offset: 0, index: 6)
        enc.setBytes(&params, length: MemoryLayout<CorrParams>.size, index: 7)

        let grid = MTLSize(width: outZeroCopy.w8, height: outZeroCopy.h8, depth: 4)
        let tg = MTLSize(width: 8, height: 8, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        if let err = cb.error {
            throw StudioRAFTFlowError.predictionFailed("Metal correlation kernel failed: \(err.localizedDescription)")
        }
    }

    private func toNHWCHalfBuffer(_ arr: MLMultiArray) throws -> (buffer: MTLBuffer, width: Int, height: Int) {
        let h = arr.shape[2].intValue
        let w = arr.shape[3].intValue
        let floats = StudioRAFTTensorUtils.extractContiguousFloats(arr)
        guard let nchwBuf = device.makeBuffer(bytes: floats, length: floats.count * MemoryLayout<Float>.stride, options: .storageModeShared),
              let nhwcBuf = device.makeBuffer(length: floats.count * MemoryLayout<UInt16>.stride, options: .storageModePrivate) else {
            throw StudioRAFTFlowError.predictionFailed("Failed to allocate Metal feature buffer")
        }
        var dims = SIMD2<UInt32>(UInt32(w), UInt32(h))
        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw StudioRAFTFlowError.predictionFailed("Failed to create Metal transpose encoder")
        }
        enc.setComputePipelineState(transposePSO)
        enc.setBuffer(nchwBuf, offset: 0, index: 0)
        enc.setBuffer(nhwcBuf, offset: 0, index: 1)
        enc.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw StudioRAFTFlowError.predictionFailed("Metal feature transpose failed: \(err.localizedDescription)")
        }
        return (nhwcBuf, w, h)
    }

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct CorrParams {
        uint w8;
        uint h8;
        uint gW[4];
        uint gH[4];
    };

    kernel void raft_nchw_to_nhwc_half256(
        device const float* src [[buffer(0)]],
        device half* dst [[buffer(1)]],
        constant uint2& dims [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dims.x || gid.y >= dims.y) return;
        const uint hw = dims.x * dims.y;
        const uint pix = gid.y * dims.x + gid.x;
        const uint dstBase = pix * 256;
        for (uint c = 0; c < 256; ++c) {
            dst[dstBase + c] = half(src[c * hw + pix]);
        }
    }

    static inline float dot256_half_fp32acc(device const half4* a, device const half4* b) {
        float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint k = 0; k < 64; k += 4) {
            s0 += float4(a[k])     * float4(b[k]);
            s1 += float4(a[k + 1]) * float4(b[k + 1]);
            s2 += float4(a[k + 2]) * float4(b[k + 2]);
            s3 += float4(a[k + 3]) * float4(b[k + 3]);
        }
        float4 s = (s0 + s1) + (s2 + s3);
        return (s.x + s.y) + (s.z + s.w);
    }

    kernel void raft_corr_lookup_fast(
        device const half4* f_nhwc [[buffer(0)]],
        device const half4* g0_nhwc [[buffer(1)]],
        device const half4* g1_nhwc [[buffer(2)]],
        device const half4* g2_nhwc [[buffer(3)]],
        device const half4* g3_nhwc [[buffer(4)]],
        device const float* flow_nchw [[buffer(5)]],
        device float* out_corr [[buffer(6)]],
        constant CorrParams& p [[buffer(7)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.w8 || gid.y >= p.h8 || gid.z >= 4) return;
        const uint hw = p.w8 * p.h8;
        const uint pix = gid.y * p.w8 + gid.x;
        const uint lvl = gid.z;

        const float scale = 1.0f / float(1u << lvl);
        const float cx = clamp((float(gid.x) + flow_nchw[pix]) * scale, -1e6f, 1e6f);
        const float cy = clamp((float(gid.y) + flow_nchw[hw + pix]) * scale, -1e6f, 1e6f);
        const int gw = int(p.gW[lvl]);
        const int gh = int(p.gH[lvl]);

        device const half4* g = (lvl == 0) ? g0_nhwc : (lvl == 1) ? g1_nhwc : (lvl == 2) ? g2_nhwc : g3_nhwc;
        device const half4* fp = f_nhwc + pix * 64;

        const float flx = floor(cx);
        const float fly = floor(cy);
        const int lx = int(flx);
        const int ly = int(fly);
        const float ax = cx - flx;
        const float ay = cy - fly;
        const float iax = 1.0f - ax;
        const float iay = 1.0f - ay;

        float prevCol[10];
        {
            const int px0 = lx - 4;
            for (int r = 0; r < 10; ++r) {
                const int py = ly + r - 4;
                if (px0 >= 0 && px0 < gw && py >= 0 && py < gh) {
                    prevCol[r] = dot256_half_fp32acc(fp, g + (uint(py) * uint(gw) + uint(px0)) * 64);
                } else {
                    prevCol[r] = 0.0f;
                }
            }
        }

        uint outCh = lvl * 81;
        for (int q = 0; q < 9; ++q) {
            const int px1 = lx + q + 1 - 4;
            float cur0 = 0.0f;
            const int py0 = ly - 4;
            if (px1 >= 0 && px1 < gw && py0 >= 0 && py0 < gh) {
                cur0 = dot256_half_fp32acc(fp, g + (uint(py0) * uint(gw) + uint(px1)) * 64);
            }
            float topInterp = prevCol[0] * iax + cur0 * ax;
            prevCol[0] = cur0;

            for (int r = 0; r < 9; ++r) {
                const int py1 = ly + r + 1 - 4;
                float cur1 = 0.0f;
                if (px1 >= 0 && px1 < gw && py1 >= 0 && py1 < gh) {
                    cur1 = dot256_half_fp32acc(fp, g + (uint(py1) * uint(gw) + uint(px1)) * 64);
                }
                float botInterp = prevCol[r + 1] * iax + cur1 * ax;
                prevCol[r + 1] = cur1;

                out_corr[outCh * hw + pix] = topInterp * iay + botInterp * ay;
                outCh++;
                topInterp = botInterp;
            }
        }
    }
    """
}

// MARK: - CPU Accelerate (vDSP) Fallback Correlation Engine

/// Metal 非利用環境やフォールバック時の CPU 並列 Accelerate (`vDSP_dotpr`) 直接相関ルックアップ。
internal enum StudioRAFTCPUCorrelation {

    struct FeaturePyramidCPU: Sendable {
        let fNHWC: [Float]
        let gNHWCs: [(data: [Float], width: Int, height: Int)]
        let w8: Int
        let h8: Int
    }

    static func nchwToNHWC256(_ data: [Float], width: Int, height: Int) -> [Float] {
        let hw = width * height
        var dst = [Float](repeating: 0, count: data.count)
        for y in 0..<height {
            for x in 0..<width {
                let pix = y * width + x
                let dstBase = pix * 256
                for c in 0..<256 {
                    dst[dstBase + c] = data[c * hw + pix]
                }
            }
        }
        return dst
    }

    static func preparePyramid(
        f: MLMultiArray,
        g0: MLMultiArray,
        g1: MLMultiArray,
        g2: MLMultiArray,
        g3: MLMultiArray
    ) -> FeaturePyramidCPU {
        func convert(_ arr: MLMultiArray) -> (data: [Float], width: Int, height: Int) {
            let h = arr.shape[2].intValue
            let w = arr.shape[3].intValue
            let raw = StudioRAFTTensorUtils.extractContiguousFloats(arr)
            return (nchwToNHWC256(raw, width: w, height: h), w, h)
        }
        let fe = convert(f)
        let gs = [g0, g1, g2, g3].map(convert)
        return FeaturePyramidCPU(fNHWC: fe.data, gNHWCs: gs, w8: fe.width, h8: fe.height)
    }

    static func lookup(
        fNHWC: [Float],
        gNHWCs: [(data: [Float], width: Int, height: Int)],
        flow: [Float],
        outCorr: UnsafeMutablePointer<Float>,
        w8: Int,
        h8: Int
    ) {
        let hw = w8 * h8
        DispatchQueue.concurrentPerform(iterations: h8) { y in
            var prevCol = [Float](repeating: 0, count: 10)
            for x in 0..<w8 {
                let pix = y * w8 + x
                let tx0 = Float(x) + flow[pix]
                let ty0 = Float(y) + flow[hw + pix]
                fNHWC.withUnsafeBufferPointer { fBuf in
                    guard let fBase = fBuf.baseAddress else { return }
                    let fp = fBase + pix * 256
                    var outCh = 0
                    for lvl in 0..<4 {
                        let scale = 1.0 / Float(1 << lvl)
                        let cx = min(max(tx0 * scale, -1e6), 1e6)
                        let cy = min(max(ty0 * scale, -1e6), 1e6)
                        let (gArr, gw, gh) = gNHWCs[lvl]
                        let flx = floor(cx), fly = floor(cy)
                        let lx = Int(flx), ly = Int(fly)
                        let ax = cx - flx, ay = cy - fly
                        let iax = 1.0 - ax, iay = 1.0 - ay

                        gArr.withUnsafeBufferPointer { gBuf in
                            guard let gBase = gBuf.baseAddress else { return }
                            let px0 = lx - 4
                            for r in 0..<10 {
                                let py = ly + r - 4
                                if px0 >= 0 && px0 < gw && py >= 0 && py < gh {
                                    var d: Float = 0
                                    vDSP_dotpr(fp, 1, gBase + (py * gw + px0) * 256, 1, &d, 256)
                                    prevCol[r] = d
                                } else {
                                    prevCol[r] = 0
                                }
                            }
                            for q in 0..<9 {
                                let px1 = lx + q + 1 - 4
                                var cur0: Float = 0
                                let py0 = ly - 4
                                if px1 >= 0 && px1 < gw && py0 >= 0 && py0 < gh {
                                    vDSP_dotpr(fp, 1, gBase + (py0 * gw + px1) * 256, 1, &cur0, 256)
                                }
                                var topInterp = prevCol[0] * iax + cur0 * ax
                                prevCol[0] = cur0
                                for r in 0..<9 {
                                    let py1 = ly + r + 1 - 4
                                    var cur1: Float = 0
                                    if px1 >= 0 && px1 < gw && py1 >= 0 && py1 < gh {
                                        vDSP_dotpr(fp, 1, gBase + (py1 * gw + px1) * 256, 1, &cur1, 256)
                                    }
                                    let botInterp = prevCol[r + 1] * iax + cur1 * ax
                                    prevCol[r + 1] = cur1
                                    outCorr[outCh * hw + pix] = topInterp * iay + botInterp * ay
                                    outCh += 1
                                    topInterp = botInterp
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

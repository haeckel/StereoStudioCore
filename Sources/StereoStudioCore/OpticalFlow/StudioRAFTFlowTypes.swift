import CoreML
import Foundation

// MARK: - Options & Errors

/// `StudioRAFTFlowEngine` の推論オプション
public struct StudioRAFTFlowOptions: Sendable, Equatable {
    /// RAFT ConvGRU の反復更新回数（既定 12、高精度 16）
    public var iterations: Int
    /// Core ML 実行ユニット（既定 `.all` — ANE 優先が実測最速・省メモリ）
    public var computeUnits: MLComputeUnits
    /// `true` の場合は L→R と R→L の双方向フローおよび Forward-Backward 一貫性誤差を算出する
    public var bidirectional: Bool
    /// `true` の場合は推論完了直後にキャッシュ済み Core ML モデルを即時解放する
    public var releaseAfterInference: Bool
    /// テスト・デバッグ用: `true` で Metal 相関をバイパスし CPU Accelerate (`vDSP`) 相関を強制使用
    public var forceCPUCorrelation: Bool

    public init(
        iterations: Int = 12,
        computeUnits: MLComputeUnits = .all,
        bidirectional: Bool = true,
        releaseAfterInference: Bool = false,
        forceCPUCorrelation: Bool = false
    ) {
        self.iterations = max(1, iterations)
        self.computeUnits = computeUnits
        self.bidirectional = bidirectional
        self.releaseAfterInference = releaseAfterInference
        self.forceCPUCorrelation = forceCPUCorrelation
    }
}

/// `StudioRAFTFlowEngine` が送出するエラー
public enum StudioRAFTFlowError: Error, LocalizedError, Equatable, Sendable {
    case invalidInputDimensions(width: Int, height: Int)
    case invalidRGBBufferSize(expected: Int, actual: Int)
    case missingModelFiles(directory: String, missing: [String])
    case unsupportedModelShape(String)
    case modelLoadFailed(String)
    case predictionFailed(String)
    case imageConversionFailed

    public var errorDescription: String? {
        switch self {
        case .invalidInputDimensions(let w, let h):
            return "Invalid RAFT input dimensions: \(w)x\(h)"
        case .invalidRGBBufferSize(let expected, let actual):
            return "Invalid RGB buffer size: expected \(expected) bytes, got \(actual)"
        case .missingModelFiles(let dir, let missing):
            return "Missing RAFT Core ML modules in \(dir): \(missing.joined(separator: ", "))"
        case .unsupportedModelShape(let detail):
            return "Unsupported RAFT model input shape: \(detail)"
        case .modelLoadFailed(let detail):
            return "Failed to load RAFT Core ML model: \(detail)"
        case .predictionFailed(let detail):
            return "RAFT prediction failed: \(detail)"
        case .imageConversionFailed:
            return "Failed to extract RGB8 pixels from CGImage"
        }
    }
}

// MARK: - Resampling Geometry (Aspect Stretch vs Clamp-to-Edge Letterbox)

/// 任意サイズ入力画像を固定バケット `(bucketWidth, bucketHeight)` へ収める際の幾何マッピング規約。
/// - `max(W/H, H/W) <= aspectStretchThreshold`（既定 1.6）: アスペクト伸縮（全画素活用）
/// - `> aspectStretchThreshold`: 等方 Fit + 端画素複製（clamp-to-edge）レターボックス
public struct StudioRAFTResamplingGeometry: Sendable, Equatable {
    public static let defaultAspectStretchThreshold: Double = 1.6

    public let sourceWidth: Int
    public let sourceHeight: Int
    public let bucketWidth: Int
    public let bucketHeight: Int
    /// バケット内の有効領域幅（`<= bucketWidth`、8 の倍数）
    public let validWidth: Int
    /// バケット内の有効領域高さ（`<= bucketHeight`、8 の倍数）
    public let validHeight: Int
    /// レターボックス適用フラグ（`false` = 全域アスペクト伸縮）
    public let usedLetterbox: Bool

    /// 有効領域のフロー変位（px）を元画像ピクセル単位へ変換するスケール係数
    public var flowScaleX: Float { Float(sourceWidth) / Float(validWidth) }
    public var flowScaleY: Float { Float(sourceHeight) / Float(validHeight) }

    public init(
        sourceWidth: Int,
        sourceHeight: Int,
        bucketWidth: Int,
        bucketHeight: Int,
        aspectStretchThreshold: Double = StudioRAFTResamplingGeometry.defaultAspectStretchThreshold
    ) {
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.bucketWidth = bucketWidth
        self.bucketHeight = bucketHeight

        let srcAspect = Double(sourceWidth) / Double(max(1, sourceHeight))
        let bucketAspect = Double(bucketWidth) / Double(max(1, bucketHeight))
        let distortion = max(srcAspect / bucketAspect, bucketAspect / srcAspect)

        if distortion <= aspectStretchThreshold {
            self.validWidth = bucketWidth
            self.validHeight = bucketHeight
            self.usedLetterbox = false
        } else {
            let scale = min(Double(bucketWidth) / Double(sourceWidth), Double(bucketHeight) / Double(sourceHeight))
            let rawW = max(16, Int((Double(sourceWidth) * scale).rounded()))
            let rawH = max(16, Int((Double(sourceHeight) * scale).rounded()))
            // 8 の倍数に丸めつつバケット上限内に収める
            self.validWidth = min(bucketWidth, max(16, (rawW / 8) * 8))
            self.validHeight = min(bucketHeight, max(16, (rawH / 8) * 8))
            self.usedLetterbox = true
        }
    }

    /// バケット全体 `(bucketWidth × bucketHeight)` の出力フロー（バケット px 単位）から、
    /// 有効領域 `(validWidth × validHeight)` をクロップし元画像ピクセル単位へスケール変換する。
    public func extractScaledFlow(
        bucketFlowX: UnsafePointer<Float>,
        bucketFlowY: UnsafePointer<Float>
    ) -> (x: [Float], y: [Float]) {
        let count = validWidth * validHeight
        var outX = [Float](repeating: 0, count: count)
        var outY = [Float](repeating: 0, count: count)
        let sx = flowScaleX
        let sy = flowScaleY
        for y in 0..<validHeight {
            let srcRow = y * bucketWidth
            let dstRow = y * validWidth
            for x in 0..<validWidth {
                outX[dstRow + x] = bucketFlowX[srcRow + x] * sx
                outY[dstRow + x] = bucketFlowY[srcRow + x] * sy
            }
        }
        return (outX, outY)
    }

    /// フロー格子座標 `(fx, fy)` 上での L→R / R→L フロー（元画像 px 単位）から、
    /// Forward-Backward 一貫性誤差 `||f_LR(p) + f_RL(p + f_LR(p))||_2`（元画像 px 単位）を算出する。
    public func computeForwardBackwardError(
        forwardX: [Float],
        forwardY: [Float],
        backwardX: [Float],
        backwardY: [Float]
    ) -> [Float] {
        let w = validWidth
        let h = validHeight
        let invScaleX = 1.0 / flowScaleX
        let invScaleY = 1.0 / flowScaleY
        var err = [Float](repeating: 1e4, count: w * h)

        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                let fxSrc = forwardX[idx]
                let fySrc = forwardY[idx]
                // 元画像 px 変位をフロー格子座標へ戻して R->L を双線形サンプリング
                let tx = Float(x) + fxSrc * invScaleX
                let ty = Float(y) + fySrc * invScaleY
                if tx < 0 || ty < 0 || tx > Float(w - 1) || ty > Float(h - 1) {
                    err[idx] = 1e4
                    continue
                }
                let x0 = Int(tx)
                let y0 = Int(ty)
                let x1 = min(x0 + 1, w - 1)
                let y1 = min(y0 + 1, h - 1)
                let ax = tx - Float(x0)
                let ay = ty - Float(y0)
                let w00 = (1 - ax) * (1 - ay)
                let w10 = ax * (1 - ay)
                let w01 = (1 - ax) * ay
                let w11 = ax * ay

                let i00 = y0 * w + x0
                let i10 = y0 * w + x1
                let i01 = y1 * w + x0
                let i11 = y1 * w + x1

                let bxSrc = backwardX[i00] * w00 + backwardX[i10] * w10 + backwardX[i01] * w01 + backwardX[i11] * w11
                let bySrc = backwardY[i00] * w00 + backwardY[i10] * w10 + backwardY[i01] * w01 + backwardY[i11] * w11

                let rx = fxSrc + bxSrc
                let ry = fySrc + bySrc
                err[idx] = sqrt(rx * rx + ry * ry)
            }
        }
        return err
    }
}

// MARK: - Flow Result

/// `StudioRAFTFlowEngine` の推論出力
public struct StudioRAFTFlowResult: Sendable {
    /// フロー格子の幅（有効領域）
    public let flowWidth: Int
    /// フロー格子の高さ（有効領域）
    public let flowHeight: Int
    /// 元画像幅
    public let sourceWidth: Int
    /// 元画像高さ
    public let sourceHeight: Int
    /// バケット変換に用いた幾何情報
    public let geometry: StudioRAFTResamplingGeometry
    /// Left → Right フロー X 成分（元画像ピクセル単位、`flowWidth * flowHeight`）
    public let forwardX: [Float]
    /// Left → Right フロー Y 成分（元画像ピクセル単位、`flowWidth * flowHeight`）
    public let forwardY: [Float]
    /// Right → Left フロー X 成分（`bidirectional == true` 時、元画像ピクセル単位）
    public let backwardX: [Float]?
    /// Right → Left フロー Y 成分（`bidirectional == true` 時、元画像ピクセル単位）
    public let backwardY: [Float]?
    /// Forward-Backward 一貫性誤差（`bidirectional == true` 時、元画像ピクセル単位）
    public let fbConsistencyError: [Float]?
    /// 相関ルックアップで Metal GPU を使用したか（`false` = CPU Accelerate フォールバック）
    public let usedMetalCorrelation: Bool
    /// End-to-End 所要時間（ms）
    public let elapsedMs: Double

    public init(
        flowWidth: Int,
        flowHeight: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        geometry: StudioRAFTResamplingGeometry,
        forwardX: [Float],
        forwardY: [Float],
        backwardX: [Float]?,
        backwardY: [Float]?,
        fbConsistencyError: [Float]?,
        usedMetalCorrelation: Bool,
        elapsedMs: Double
    ) {
        self.flowWidth = flowWidth
        self.flowHeight = flowHeight
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.geometry = geometry
        self.forwardX = forwardX
        self.forwardY = forwardY
        self.backwardX = backwardX
        self.backwardY = backwardY
        self.fbConsistencyError = fbConsistencyError
        self.usedMetalCorrelation = usedMetalCorrelation
        self.elapsedMs = elapsedMs
    }
}

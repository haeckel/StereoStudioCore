import Foundation

/// 左右ステレオ RGB24 バッファおよび正規化深度マップから、各種立体視レイアウトの RGB24 を生成する共通コンポジター。
public enum StudioStereoFrameCompositor {

    public enum AnaglyphMode: Sendable {
        case dubois
        case color
        case gray
    }

    /// Side-by-Side (Full / Half) を合成する
    public static func combineSBS(
        left: [UInt8],
        right: [UInt8],
        width w: Int,
        height h: Int,
        halfWidth: Bool = false
    ) -> (rgb: [UInt8], width: Int, height: Int) {
        if !halfWidth {
            let outW = w * 2
            var out = [UInt8](repeating: 0, count: outW * h * 3)
            let rowBytes = w * 3
            for y in 0..<h {
                let srcRow = y * rowBytes
                let dstRow = y * outW * 3
                out[dstRow..<(dstRow + rowBytes)] = left[srcRow..<(srcRow + rowBytes)]
                out[(dstRow + rowBytes)..<(dstRow + rowBytes * 2)] = right[srcRow..<(srcRow + rowBytes)]
            }
            return (out, outW, h)
        } else {
            let eyeW = max(1, w / 2)
            let lHalf = StudioVideoDepthSynthesizer.resizeRGB(left, width: w, height: h, targetWidth: eyeW, targetHeight: h)
            let rHalf = StudioVideoDepthSynthesizer.resizeRGB(right, width: w, height: h, targetWidth: eyeW, targetHeight: h)
            let outW = eyeW * 2
            var out = [UInt8](repeating: 0, count: outW * h * 3)
            let rowBytes = eyeW * 3
            for y in 0..<h {
                let srcRow = y * rowBytes
                let dstRow = y * outW * 3
                out[dstRow..<(dstRow + rowBytes)] = lHalf[srcRow..<(srcRow + rowBytes)]
                out[(dstRow + rowBytes)..<(dstRow + rowBytes * 2)] = rHalf[srcRow..<(srcRow + rowBytes)]
            }
            return (out, outW, h)
        }
    }

    /// LR/RL 4-Way グリッド (上段: L|R, 下段: R|L) を合成する（外枠・中央十字線対応）
    public static func combineLRRL(
        left: [UInt8],
        right: [UInt8],
        width w: Int,
        height h: Int,
        borderSize: Double = 0.0,
        borderColorHex: String = "#FFFFFFFF"
    ) -> [UInt8] {
        let outW = w * 2
        let outH = h * 2
        var out = [UInt8](repeating: 0, count: outW * outH * 3)
        let rowBytes = w * 3
        for y in 0..<h {
            let srcRow = y * rowBytes
            let topDst = y * outW * 3
            let botDst = (y + h) * outW * 3
            out[topDst..<(topDst + rowBytes)] = left[srcRow..<(srcRow + rowBytes)]
            out[(topDst + rowBytes)..<(topDst + rowBytes * 2)] = right[srcRow..<(srcRow + rowBytes)]
            out[botDst..<(botDst + rowBytes)] = right[srcRow..<(srcRow + rowBytes)]
            out[(botDst + rowBytes)..<(botDst + rowBytes * 2)] = left[srcRow..<(srcRow + rowBytes)]
        }

        if borderSize > 0.0 {
            let (br, bg, bb) = parseHexColorRGB(borderColorHex)
            let resScale = max(1.0, Double(outH) / 1080.0)
            let b = Float(borderSize * resScale)
            let bh = b * 0.5
            let cx = Float(outW) * 0.5
            let cy = Float(outH) * 0.5
            let maxX = Float(outW) - b
            let maxY = Float(outH) - b

            for y in 0..<outH {
                let fy = Float(y)
                let yBorder = fy < b || fy > maxY || abs(fy - cy) < bh
                let rowBase = y * outW * 3
                if yBorder {
                    for x in 0..<outW {
                        let d = rowBase + x * 3
                        out[d] = br
                        out[d + 1] = bg
                        out[d + 2] = bb
                    }
                } else {
                    for x in 0..<outW {
                        let fx = Float(x)
                        if fx < b || fx > maxX || abs(fx - cx) < bh {
                            let d = rowBase + x * 3
                            out[d] = br
                            out[d + 1] = bg
                            out[d + 2] = bb
                        }
                    }
                }
            }
        }
        return out
    }

    private static func parseHexColorRGB(_ hex: String) -> (UInt8, UInt8, UInt8) {
        var s = hex.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("#") { s.removeFirst() }
        guard s.count >= 6, let val = UInt64(s.prefix(6), radix: 16) else {
            return (255, 255, 255)
        }
        let r = UInt8((val >> 16) & 0xFF)
        let g = UInt8((val >> 8) & 0xFF)
        let b = UInt8(val & 0xFF)
        return (r, g, b)
    }

    /// アナグリフ (Dubois / Color / Gray) を合成する
    public static func makeAnaglyph(
        left: [UInt8],
        right: [UInt8],
        width w: Int,
        height h: Int,
        mode: AnaglyphMode
    ) -> [UInt8] {
        let count = w * h
        guard left.count >= count * 3, right.count >= count * 3 else { return left }
        var out = [UInt8](repeating: 0, count: count * 3)

        switch mode {
        case .color:
            for i in 0..<count {
                let idx = i * 3
                out[idx] = left[idx]
                out[idx + 1] = right[idx + 1]
                out[idx + 2] = right[idx + 2]
            }
        case .gray:
            for i in 0..<count {
                let idx = i * 3
                let lY = (77 * Int(left[idx]) + 150 * Int(left[idx + 1]) + 29 * Int(left[idx + 2])) >> 8
                let rY = (77 * Int(right[idx]) + 150 * Int(right[idx + 1]) + 29 * Int(right[idx + 2])) >> 8
                let lu = UInt8(clamping: lY)
                let ru = UInt8(clamping: rY)
                out[idx] = lu
                out[idx + 1] = ru
                out[idx + 2] = ru
            }
        case .dubois:
            for i in 0..<count {
                let idx = i * 3
                let lr = Float(left[idx]), lg = Float(left[idx + 1]), lb = Float(left[idx + 2])
                let rr = Float(right[idx]), rg = Float(right[idx + 1]), rb = Float(right[idx + 2])

                let r = 0.437 * lr + 0.449 * lg + 0.164 * lb - 0.011 * rr - 0.032 * rg - 0.007 * rb
                let g = -0.062 * lr - 0.062 * lg - 0.024 * lb + 0.377 * rr + 0.761 * rg + 0.009 * rb
                let b = -0.048 * lr - 0.050 * lg - 0.017 * lb - 0.026 * rr - 0.093 * rg + 1.234 * rb

                out[idx] = UInt8(clamping: Int(r.rounded()))
                out[idx + 1] = UInt8(clamping: Int(g.rounded()))
                out[idx + 2] = UInt8(clamping: Int(b.rounded()))
            }
        }
        return out
    }

    /// 走査線インターレース (Polarized) を合成する
    public static func makePolarized(
        left: [UInt8],
        right: [UInt8],
        width w: Int,
        height h: Int
    ) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: w * h * 3)
        let rowBytes = w * 3
        for y in 0..<h {
            let offset = y * rowBytes
            let src = (y % 2 == 0) ? left : right
            out[offset..<(offset + rowBytes)] = src[offset..<(offset + rowBytes)]
        }
        return out
    }

    /// 正規化視差マップ [0.0=奥 ~ 1.0=手前] を指定解像度のグレースケール RGB24 に変換する
    public static func makeDepthGrayscaleRGB(
        disparityMap: [Float],
        depthW: Int,
        depthH: Int,
        targetW: Int,
        targetH: Int,
        depthGamma: Double = 1.0,
        depthContrast: Double = 0.0
    ) -> [UInt8] {
        guard targetW > 0, targetH > 0, depthW > 0, depthH > 0, disparityMap.count >= depthW * depthH else {
            return [UInt8](repeating: 0, count: max(0, targetW * targetH * 3))
        }
        var out = [UInt8](repeating: 0, count: targetW * targetH * 3)
        let fw = Float(targetW)
        let fh = Float(targetH)
        DispatchQueue.concurrentPerform(iterations: targetH) { y in
            let v = Float(y) / fh
            let rowDst = y * targetW * 3
            for x in 0..<targetW {
                let u = Float(x) / fw
                let d = StudioVideoDepthSynthesizer.sampleNormalizedDisparity(
                    disparityMap: disparityMap,
                    depthW: depthW,
                    depthH: depthH,
                    u: u,
                    v: v,
                    depthGamma: depthGamma,
                    depthContrast: depthContrast
                )
                let val = UInt8(clamping: Int((d * 255.0).rounded()))
                let dst = rowDst + x * 3
                out[dst] = val
                out[dst + 1] = val
                out[dst + 2] = val
            }
        }
        return out
    }
}

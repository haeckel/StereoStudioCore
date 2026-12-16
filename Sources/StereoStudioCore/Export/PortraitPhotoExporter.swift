import Foundation
import ImageIO
import UniformTypeIdentifiers
import CoreGraphics
import AVFoundation

/// カラー画像と深度マップ（グレースケール）を結合し、Apple写真アプリ互換のポートレート写真（深度付きHEIC）を生成して保存する
public final class PortraitPhotoExporter {

    /// Float32 → Float16 (IEEE 754 half precision) のビットパターン変換
    private static func float32ToFloat16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign: UInt32 = (bits >> 16) & 0x8000
        let exp = Int32((bits >> 23) & 0xFF) - 127 + 15
        let mantissa: UInt32 = bits & 0x7FFFFF
        if exp <= 0 { return UInt16(sign) }
        if exp >= 31 { return UInt16(sign | 0x7C00) }
        return UInt16(sign | (UInt32(exp) << 10) | (mantissa >> 13))
    }

    /// 入力画像（カラー）を 4:3 アスペクト比に中央クロップし、4032x3024 にリサイズして sRGB・アルファなしでベイクする
    private static func createCleanImage(_ image: CGImage) -> CGImage? {
        let w = image.width, h = image.height
        let targetAspect: CGFloat = 4.0 / 3.0
        let currentAspect = CGFloat(w) / CGFloat(h)
        let cropRect: CGRect
        if currentAspect > targetAspect {
            let nw = CGFloat(h) * targetAspect
            cropRect = CGRect(x: (CGFloat(w) - nw) / 2, y: 0, width: nw, height: CGFloat(h))
        } else {
            let nh = CGFloat(w) / targetAspect
            cropRect = CGRect(x: 0, y: (CGFloat(h) - nh) / 2, width: CGFloat(w), height: nh)
        }
        guard let cropped = image.cropping(to: cropRect) else {
            print("[Swift] Error: Failed to crop color image to 4:3 aspect.")
            return nil
        }
        let tw = 4032, th = 3024
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: nil, width: tw, height: th,
                                   bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                                   bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            print("[Swift] Error: Failed to create CGContext for 4:3 resizing.")
            return nil
        }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: tw, height: th))
        return ctx.makeImage()
    }

    /// 入力画像（深度）を 4:3 アスペクト比に中央クロップし、768x576 の Float16 生バイト列（Data）を生成する
    private static func createDisparityData(from depthImage: CGImage) -> Data? {
        let w = depthImage.width, h = depthImage.height
        let targetAspect: CGFloat = 4.0 / 3.0
        let currentAspect = CGFloat(w) / CGFloat(h)
        let cropRect: CGRect
        if currentAspect > targetAspect {
            let nw = CGFloat(h) * targetAspect
            cropRect = CGRect(x: (CGFloat(w) - nw) / 2, y: 0, width: nw, height: CGFloat(h))
        } else {
            let nh = CGFloat(w) / targetAspect
            cropRect = CGRect(x: 0, y: (CGFloat(h) - nh) / 2, width: CGFloat(w), height: nh)
        }
        guard let cropped = depthImage.cropping(to: cropRect) else {
            print("[Swift] Error: Failed to crop depth image to 4:3 aspect.")
            return nil
        }

        let tw = 768, th = 576
        var rawData = [UInt8](repeating: 0, count: tw * th)
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(data: &rawData, width: tw, height: th,
                                   bitsPerComponent: 8, bytesPerRow: tw, space: cs,
                                   bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
            print("[Swift] Error: Failed to create CGContext for depth grayscale extraction.")
            return nil
        }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: tw, height: th))

        var minVal = UInt8.max
        var maxVal = UInt8.min
        for val in rawData {
            if val < minVal { minVal = val }
            if val > maxVal { maxVal = val }
        }

        let range = Float(maxVal) - Float(minVal)
        print("[Swift] Disparity min: \(minVal), max: \(maxVal), dynamic range: \(range)")

        var float16Pixels = [UInt16](repeating: 0, count: tw * th)
        if range > 0 {
            for i in 0..<(tw * th) {
                let normalized = (Float(rawData[i]) - Float(minVal)) / range
                float16Pixels[i] = float32ToFloat16(normalized)
            }
        } else {
            for i in 0..<(tw * th) {
                float16Pixels[i] = float32ToFloat16(Float(rawData[i]) / 255.0)
            }
        }

        return Data(bytes: &float16Pixels, count: float16Pixels.count * 2)
    }

    /// カラー画像と深度画像をマージし、ポートレートHEICとして保存する（AVDepthData完全バイパス版）
    public static func export(
        colorImage: CGImage,
        depthImage: CGImage,
        to outputURL: URL,
        templateBundle: Bundle = .main
    ) -> Bool {
        print("[Swift] PortraitPhotoExporter.export started — Manual Auxiliary Data Approach (no AVDepthData).")
        print("[Swift] Output URL: \(outputURL.path)")

        guard let cleanColor = createCleanImage(colorImage) else {
            print("[Swift] Error: Failed to create clean color image.")
            return false
        }

        guard let templateUrl = templateBundle.url(forResource: "portrait_template", withExtension: "heic"),
              let templateSource = CGImageSourceCreateWithURL(templateUrl as CFURL, nil) else {
            print("[Swift] Error: portrait_template.heic not found or failed to load.")
            return false
        }

        guard let templateAuxInfo = CGImageSourceCopyAuxiliaryDataInfoAtIndex(
                templateSource, 0, kCGImageAuxiliaryDataTypeDisparity) as? [AnyHashable: Any],
              let templateDataDesc = templateAuxInfo[kCGImageAuxiliaryDataInfoDataDescription],
              let templateMetadata  = templateAuxInfo[kCGImageAuxiliaryDataInfoMetadata] else {
            print("[Swift] Error: Failed to extract DataDescription or Metadata from template auxiliary data.")
            return false
        }
        print("[Swift] Template auxiliary data extracted (DataDescription + Metadata).")

        guard let disparityData = createDisparityData(from: depthImage) else {
            print("[Swift] Error: Failed to create Float16 disparity data from depth image.")
            return false
        }
        print("[Swift] Float16 disparity data generated: \(disparityData.count) bytes (expected: \(768*576*2))")

        let manualAuxInfo: [AnyHashable: Any] = [
            kCGImageAuxiliaryDataInfoData:            disparityData as NSData,
            kCGImageAuxiliaryDataInfoDataDescription: templateDataDesc,
            kCGImageAuxiliaryDataInfoMetadata:        templateMetadata
        ]
        print("[Swift] Manual auxiliary data dictionary constructed successfully.")

        var props = CGImageSourceCopyPropertiesAtIndex(templateSource, 0, nil) as? [CFString: Any] ?? [:]
        props[kCGImagePropertyPixelWidth]  = cleanColor.width
        props[kCGImagePropertyPixelHeight] = cleanColor.height

        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy:MM:dd HH:mm:ss"
        let nowStr = fmt.string(from: Date())

        var exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any] ?? [:]
        exif[kCGImagePropertyExifCustomRendered]    = 8
        exif[kCGImagePropertyExifPixelXDimension]   = cleanColor.width
        exif[kCGImagePropertyExifPixelYDimension]   = cleanColor.height
        exif[kCGImagePropertyExifDateTimeOriginal]   = nowStr
        exif[kCGImagePropertyExifDateTimeDigitized]  = nowStr
        props[kCGImagePropertyExifDictionary] = exif

        var tiff = props[kCGImagePropertyTIFFDictionary] as? [CFString: Any] ?? [:]
        tiff[kCGImagePropertyTIFFDateTime] = nowStr
        props[kCGImagePropertyTIFFDictionary] = tiff

        props[kCGImagePropertyGPSDictionary] = nil

        guard let destination = CGImageDestinationCreateWithURL(
                outputURL as CFURL, "public.heic" as CFString, 1, nil) else {
            print("[Swift] Error: CGImageDestinationCreateWithURL failed.")
            return false
        }

        CGImageDestinationAddImage(destination, cleanColor, props as CFDictionary)
        print("[Swift] Primary image added with updated properties.")

        CGImageDestinationAddAuxiliaryDataInfo(
            destination, kCGImageAuxiliaryDataTypeDisparity, manualAuxInfo as CFDictionary)
        print("[Swift] Auxiliary disparity data injected (manual, AVDepthData-free).")

        let ok = CGImageDestinationFinalize(destination)
        print("[Swift] CGImageDestinationFinalize: success=\(ok)")
        return ok
    }
}

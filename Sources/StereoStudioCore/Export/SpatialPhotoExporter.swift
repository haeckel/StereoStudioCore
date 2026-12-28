import Foundation
import ImageIO
import UniformTypeIdentifiers
import CoreGraphics

/// 空間写真の投影方式
public enum SpatialProjectionKind: Sendable {
    case rectilinear
    case equirectangular360
    case equirectangular180
}

/// 3Dレンダリング結果から空間写真（HEIC）を生成してファイルシステムに書き出す
public final class SpatialPhotoExporter {

    /// 入力画像をHEVCハードウェアエンコーダ対応の形式に変換（sRGB、アルファなし、16の倍数サイズ）
    private static func createCleanImage(_ image: CGImage) -> CGImage? {
        let width = image.width
        let height = image.height

        // 16の倍数にサイズを切り詰める（HEVCエンコーダのピクセルアライメント制約対策）
        let targetWidth = width - (width % 16)
        let targetHeight = height - (height % 16)

        guard targetWidth > 0, targetHeight > 0 else {
            print("[Swift] Error: Invalid target dimensions \(targetWidth)x\(targetHeight) from source \(width)x\(height)")
            return nil
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let context = CGContext(
            data: nil,
            width: targetWidth,
            height: targetHeight,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue // アルファチャンネルを確実に排除（無視して非透過でベイク）
        ) else {
            print("[Swift] Error: Failed to create CGContext for baking image.")
            return nil
        }

        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
        return context.makeImage()
    }

    /// 空間写真の必須プロパティを絶対保護しつつ、許可されたメタデータ辞書（TIFF / EXIF / IPTC）のみを非破壊でマージする。
    internal static func mergeImageProperties(
        required: [CFString: Any],
        additional: [CFString: Any]?
    ) -> [CFString: Any] {
        guard let additional, !additional.isEmpty else {
            return required
        }

        let allowedDictionaryKeys: [CFString] = [
            kCGImagePropertyTIFFDictionary,
            kCGImagePropertyExifDictionary,
            kCGImagePropertyIPTCDictionary
        ]

        var merged = required
        for dictKey in allowedDictionaryKeys {
            guard let additionalSub = additional[dictKey] as? [CFString: Any],
                  !additionalSub.isEmpty else {
                continue
            }
            var sanitizedSub = additionalSub
            if dictKey == kCGImagePropertyExifDictionary,
               let comment = sanitizedSub[kCGImagePropertyExifUserComment] as? String,
               !comment.unicodeScalars.allSatisfy({ $0.isASCII }) {
                // macOS ImageIO の HEIC EXIF UserComment (0x9286) は非 ASCII 文字列で末尾切断・NUL パディングを
                // 起こすため、非 ASCII 時はドロップし UTF-8 完全保持される IPTC CaptionAbstract / TIFF ImageDescription を正とする
                sanitizedSub.removeValue(forKey: kCGImagePropertyExifUserComment)
            }
            guard !sanitizedSub.isEmpty else {
                continue
            }
            if let requiredSub = merged[dictKey] as? [CFString: Any] {
                merged[dictKey] = sanitizedSub.merging(requiredSub) { _, requiredValue in requiredValue }
            } else {
                merged[dictKey] = sanitizedSub
            }
        }

        // 空間写真コンテナ必須キーの不変性を最終的に再保証
        for protectedKey in [
            kCGImagePropertyGroups,
            kCGImagePropertyHEIFDictionary,
            kCGImagePropertyHasAlpha,
            kCGImagePropertyPrimaryImage,
            kCGImagePropertyOrientation
        ] {
            if let requiredValue = required[protectedKey] {
                merged[protectedKey] = requiredValue
            } else {
                merged.removeValue(forKey: protectedKey)
            }
        }

        return merged
    }

    /// 指定された左右の画像バッファとカメラパラメータから空間メディアを書き出す
    public static func export(
        leftImage: CGImage,
        rightImage: CGImage,
        to outputURL: URL,
        fovHorizontalDegrees: CGFloat,
        baselineMM: CGFloat,
        disparityAdjustment: CGFloat,
        projectionKind: SpatialProjectionKind = .rectilinear,
        additionalMetadata: [CFString: Any]? = nil
    ) -> Bool {
        print("[Swift] SpatialPhotoExporter.export started.")
        print("[Swift] Output URL: \(outputURL.path)")
        print("[Swift] Left image size: \(leftImage.width)x\(leftImage.height), Right image size: \(rightImage.width)x\(rightImage.height)")

        guard let cleanLeft = createCleanImage(leftImage),
              let cleanRight = createCleanImage(rightImage) else {
            print("[Swift] Error: Failed to create clean sRGB/non-alpha images.")
            return false
        }

        print("[Swift] Cleaned Left image size: \(cleanLeft.width)x\(cleanLeft.height), Cleaned Right image size: \(cleanRight.width)x\(cleanRight.height)")

        let destinationProperties: [CFString: Any] = [
            kCGImagePropertyPrimaryImage: 0
        ]

        // 2つの画像ストリームを保持するHEICデスティネーションを生成 (空間写真として認識されるには "public.heic" が必須)
        let uti = "public.heic" as CFString
        print("[Swift] Using UTI: \(uti)")

        guard let destination = CGImageDestinationCreateWithURL(
            outputURL as CFURL,
            uti,
            2,
            destinationProperties as CFDictionary
        ) else {
            print("[Swift] Error: CGImageDestinationCreateWithURL failed to create destination for UTI \(uti)")
            return false
        }
        print("[Swift] Successfully created CGImageDestination.")

        let imageWidth = Double(cleanLeft.width)
        let imageHeight = Double(cleanLeft.height)

        // FOVからピクセル単位の焦点距離を算出
        let clampedFovDeg: Double
        switch projectionKind {
        case .rectilinear:
            clampedFovDeg = Double(fovHorizontalDegrees)
        case .equirectangular360:
            clampedFovDeg = 179.0 // Pinhole近似用フォールバック
        case .equirectangular180:
            clampedFovDeg = 179.0
        }
        let fovHorizontalRadians = clampedFovDeg * (.pi / 180.0)
        let focalLengthX = (imageWidth * 0.5) / tan(fovHorizontalRadians * 0.5)
        let focalLengthY = focalLengthX // 球面ピンホールカメラでは fx == fy と仮定
        let principalPointX = imageWidth * 0.5
        let principalPointY = imageHeight * 0.5

        // カメライントリンシクス行列 (3x3 行列を1次元化した配列)
        let cameraIntrinsics: [Double] = [
            focalLengthX, 0.0, principalPointX,
            0.0, focalLengthY, principalPointY,
            0.0, 0.0, 1.0
        ]

        // ベースラインをメートルに変換
        let baselineInMeters = Double(baselineMM) / 1000.0

        // 左右のカメラ位置（左カメラを原点、右カメラをX軸方向にベースライン分オフセット）
        let leftPosition: [Double] = [0.0, 0.0, 0.0]
        let rightPosition: [Double] = [baselineInMeters, 0.0, 0.0]

        // カメラの回転行列（回転なしを表す 3x3 の単位行列）
        let identityRotation: [Double] = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ]

        // 視差調整量を整数（1/10000 単位）にエンコード
        let encodedDisparityAdjustment = Int(Double(disparityAdjustment) * 1e4)

        // 左目用画像（インデックス0）のプロパティ定義
        let leftProperties: [CFString: Any] = [
            kCGImagePropertyGroups: [
                kCGImagePropertyGroupIndex: 0,
                kCGImagePropertyGroupType: kCGImagePropertyGroupTypeStereoPair,
                kCGImagePropertyGroupImageIsLeftImage: true,
                kCGImagePropertyGroupImageDisparityAdjustment: encodedDisparityAdjustment
            ],
            kCGImagePropertyHEIFDictionary: [
                kIIOMetadata_CameraExtrinsicsKey: [
                    kIIOCameraExtrinsics_Position: leftPosition,
                    kIIOCameraExtrinsics_Rotation: identityRotation
                ],
                kIIOMetadata_CameraModelKey: [
                    kIIOCameraModel_Intrinsics: cameraIntrinsics,
                    kIIOCameraModel_ModelType: kIIOCameraModelType_SimplifiedPinhole
                ]
            ],
            kCGImagePropertyHasAlpha: false
        ]

        // 右目用画像（インデックス1）のプロパティ定義
        let rightProperties: [CFString: Any] = [
            kCGImagePropertyGroups: [
                kCGImagePropertyGroupIndex: 0,
                kCGImagePropertyGroupType: kCGImagePropertyGroupTypeStereoPair,
                kCGImagePropertyGroupImageIsRightImage: true,
                kCGImagePropertyGroupImageDisparityAdjustment: encodedDisparityAdjustment
            ],
            kCGImagePropertyHEIFDictionary: [
                kIIOMetadata_CameraExtrinsicsKey: [
                    kIIOCameraExtrinsics_Position: rightPosition,
                    kIIOCameraExtrinsics_Rotation: identityRotation
                ],
                kIIOMetadata_CameraModelKey: [
                    kIIOCameraModel_Intrinsics: cameraIntrinsics,
                    kIIOCameraModel_ModelType: kIIOCameraModelType_SimplifiedPinhole
                ]
            ],
            kCGImagePropertyHasAlpha: false
        ]

        // 左目（index 0・Primary Image）にのみ許可メタデータ（TIFF / EXIF / IPTC）を非破壊マージ
        let mergedLeftProperties = mergeImageProperties(
            required: leftProperties,
            additional: additionalMetadata
        )

        // デスティネーションへの画像とメタデータの書き込み
        print("[Swift] Adding left image...")
        CGImageDestinationAddImage(destination, cleanLeft, mergedLeftProperties as CFDictionary)

        print("[Swift] Adding right image...")
        CGImageDestinationAddImage(destination, cleanRight, rightProperties as CFDictionary)

        // ファイルストリームをfinalizeする
        print("[Swift] Finalizing CGImageDestination...")
        let finalizeSuccess = CGImageDestinationFinalize(destination)
        print("[Swift] CGImageDestinationFinalize returned \(finalizeSuccess)")

        return finalizeSuccess
    }
}

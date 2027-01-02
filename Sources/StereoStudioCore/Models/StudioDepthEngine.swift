import Foundation

/// Stereo Studio シリーズ共通の単眼深度推定 Core ML エンジンカタログ。
/// ViewStereo / DepthStereo / PanorStereo / SplatStereo 間でモデル識別・ローカル探索・Hugging Face 導入定義を共有する。
public enum StudioDepthEngine: Int, CaseIterable, Identifiable, Sendable {
    case depthAnythingV2Small = 0
    case depthPro = 1
    case depthAnythingV3Mono = 2
    case depthAnythingV2Large = 3
    case moge2ViTB = 4
    case moge2ViTL = 5
    // rawValue 6 は旧エンジン予約（永続化済み設定との互換性維持のため欠番・再利用禁止）
    case depthPro2Small = 7
    case depthPro2Base = 8
    case depthPro2Large = 9
    case depthPro2Huge = 10

    public var id: Int { rawValue }

    public var shortLabel: String {
        switch self {
        case .depthAnythingV2Small: return "⚡️ DAv2 Small (518px)"
        case .depthPro:             return "💎 Depth Pro (1536px)"
        case .depthAnythingV3Mono:  return "🌊 DA3 Mono-Large (504px)"
        case .depthAnythingV2Large: return "🌊 DAv2 Large (518px)"
        case .moge2ViTB:            return "🧭 MoGe-2 ViT-B Normal (504px)"
        case .moge2ViTL:            return "🧭 MoGe-2 ViT-L Normal (1104px)"
        case .depthPro2Small:       return "✨ Depth Pro 2 S (高速)"
        case .depthPro2Base:        return "✨ Depth Pro 2 B (標準)"
        case .depthPro2Large:       return "💎 Depth Pro 2 L (高精細)"
        case .depthPro2Huge:        return "👑 Depth Pro 2 H+ (最高峰)"
        }
    }

    public var displayName: String {
        switch self {
        case .depthAnythingV2Small: return "Depth Anything V2 Small (518px・超高速)"
        case .depthPro:             return "Apple Depth Pro (1536px・極細毛髪境界)"
        case .depthAnythingV3Mono:  return "Depth Anything 3 Mono-Large (504px・次世代高安定)"
        case .depthAnythingV2Large: return "Depth Anything V2 Large (518px・高精細相対)"
        case .moge2ViTB:            return "MoGe-2 ViT-B Normal (504px・メトリック幾何+法線)"
        case .moge2ViTL:            return "MoGe-2 ViT-L Normal (1104px・最高精度3D幾何+法線)"
        case .depthPro2Small:       return "Apple Depth Pro 2 Small (854x480・超高速/動画安定)"
        case .depthPro2Base:        return "Apple Depth Pro 2 Base (854x480・バランス/動画安定)"
        case .depthPro2Large:       return "Apple Depth Pro 2 Large (854x480・超高精細/動画安定)"
        case .depthPro2Huge:        return "Apple Depth Pro 2 H+ (854x480・フラッグシップ最高精度)"
        }
    }

    public var displayNameEN: String {
        switch self {
        case .depthAnythingV2Small: return "Depth Anything V2 Small (518px · Ultra-Fast)"
        case .depthPro:             return "Apple Depth Pro (1536px · Fine Hair Edges)"
        case .depthAnythingV3Mono:  return "Depth Anything 3 Mono-Large (504px · Stable Depth)"
        case .depthAnythingV2Large: return "Depth Anything V2 Large (518px · High-Res Relative)"
        case .moge2ViTB:            return "MoGe-2 ViT-B Normal (504px · Metric + Normals)"
        case .moge2ViTL:            return "MoGe-2 ViT-L Normal (1104px · Pro 3D Geometry)"
        case .depthPro2Small:       return "Apple Depth Pro 2 Small (854x480 · Fast)"
        case .depthPro2Base:        return "Apple Depth Pro 2 Base (854x480 · Balanced)"
        case .depthPro2Large:       return "Apple Depth Pro 2 Large (854x480 · Ultra-Detailed)"
        case .depthPro2Huge:        return "Apple Depth Pro 2 H+ (854x480 · Flagship Quality)"
        }
    }

    public var badgeSummary: String {
        switch self {
        case .depthAnythingV2Small: return "約50MB · ピーク180MB · Apache 2.0 · 相対視差"
        case .depthPro:             return "約1.9GB · ピーク2.2GB · Apple AMLR · 実寸深度"
        case .depthAnythingV3Mono:  return "約670MB · ピーク1.1GB · Apache 2.0 · 直接深度+滑らか面"
        case .depthAnythingV2Large: return "約670MB · ピーク1.1GB · CC-BY-NC 4.0 · DINOv2-L視差"
        case .moge2ViTB:            return "約190MB · ピーク500MB · MIT (商用可) · 深度+法線+空マスク"
        case .moge2ViTL:            return "約690MB · ピーク1.3GB · MIT (商用可) · 1104px 3D点群+法線+空マスク"
        case .depthPro2Small:       return "約51MB · ピーク1.5GB · Apple AMLR · 動画一貫性+実寸深度"
        case .depthPro2Base:        return "約188MB · ピーク2.5GB · Apple AMLR · 動画一貫性+実寸深度"
        case .depthPro2Large:       return "約891MB · ピーク4.0GB · Apple AMLR · 最高峰境界+動画一貫性"
        case .depthPro2Huge:        return "約1.6GB · ピーク6.0GB · Apple AMLR · 最上位H+境界+動画一貫性"
        }
    }

    public var badgeSummaryEN: String {
        switch self {
        case .depthAnythingV2Small: return "~50MB · Peak 180MB · Apache 2.0 · Relative Disparity"
        case .depthPro:             return "~1.9GB · Peak 2.2GB · Apple AMLR · Metric Depth"
        case .depthAnythingV3Mono:  return "~670MB · Peak 1.1GB · Apache 2.0 · Direct Depth + Smooth"
        case .depthAnythingV2Large: return "~670MB · Peak 1.1GB · CC-BY-NC 4.0 · DINOv2-L Disparity"
        case .moge2ViTB:            return "~190MB · Peak 500MB · MIT (Commercial) · Depth+Normal+Sky"
        case .moge2ViTL:            return "~690MB · Peak 1.3GB · MIT (Commercial) · 1104px 3D+Normal+Sky"
        case .depthPro2Small:       return "~51MB · Peak 1.5GB · Apple AMLR · High-Speed Metric"
        case .depthPro2Base:        return "~188MB · Peak 2.5GB · Apple AMLR · Balanced Metric"
        case .depthPro2Large:       return "~891MB · Peak 4.0GB · Apple AMLR · Top-Tier Edges"
        case .depthPro2Huge:        return "~1.6GB · Peak 6.0GB · Apple AMLR · Flagship H+ Quality"
        }
    }

    public var isMoGeEngine: Bool {
        self == .moge2ViTB || self == .moge2ViTL
    }

    public var isDepthPro2Engine: Bool {
        self == .depthPro2Small || self == .depthPro2Base || self == .depthPro2Large || self == .depthPro2Huge
    }

    public var isAppleEngine: Bool {
        self == .depthPro || isDepthPro2Engine
    }

    /// ANE メモリ/演算制約回避のため CPU + GPU 実行を推奨するモデルか
    public var prefersCPUAndGPU: Bool {
        self == .moge2ViTL || isDepthPro2Engine
    }

    /// Hugging Face プライマリリポジトリ ID
    public var huggingFaceRepoId: String {
        candidateHuggingFaceRepos.first ?? "apple/coreml-depth-anything-v2-small"
    }

    /// Hugging Face 候補リポジトリ ID リスト（プライマリ失敗時に順番にフォールバック試行）
    public var candidateHuggingFaceRepos: [String] {
        switch self {
        case .depthAnythingV2Small:
            return [
                "apple/coreml-depth-anything-v2-small",
                "LloydAI/DepthAnything_v2-Small-CoreML"
            ]
        case .depthPro:
            return [
                "coreml-projects/DepthPro-coreml",
                "KeighBee/coreml-DepthPro"
            ]
        case .depthAnythingV3Mono:
            return [
                "sdkv2/DepthAnythingV3Mono-CoreML",
                "Merlef/DA3Mono-LARGE-CoreML",
                "mlboydaisuke/Depth-Anything-3-Base-CoreML"
            ]
        case .depthAnythingV2Large:
            return [
                "LloydAI/DepthAnything_v2-Large-CoreML",
                "mrgnw/depth-anything-v2-coreml",
                "sdkv2/DA3-LARGE-CoreML"
            ]
        case .moge2ViTB:
            return [
                "mlboydaisuke/MoGe-2-ViT-B-CoreML",
                "ebowwa/moge-2-vits-normal-coreml"
            ]
        case .moge2ViTL:
            return [
                "Kaziko/moge-2-vitl-normal-coreml",
                "mlboydaisuke/MoGe-2-ViT-B-CoreML"
            ]
        case .depthPro2Small, .depthPro2Base, .depthPro2Large, .depthPro2Huge:
            return [
                "apple/DepthPro2-coreml"
            ]
        }
    }

    /// ローカル保存時のプライマリ .mlpackage ディレクトリ名
    public var primaryPackageName: String {
        switch self {
        case .depthAnythingV2Small: return "DepthAnythingV2SmallF16.mlpackage"
        case .depthPro:             return "DepthPro.mlpackage"
        case .depthAnythingV3Mono:  return "DepthAnythingV3Mono.mlpackage"
        case .depthAnythingV2Large: return "DepthAnything_v2_large.mlpackage"
        case .moge2ViTB:            return "MoGe2_ViTB_Normal_504.mlpackage"
        case .moge2ViTL:            return "moge2-vitl-normal-mixed.mlpackage"
        case .depthPro2Small:       return "depthpro2-s_w4.mlpackage"
        case .depthPro2Base:        return "depthpro2-b_w4.mlpackage"
        case .depthPro2Large:       return "depthpro2-l_w4.mlpackage"
        case .depthPro2Huge:        return "depthpro2-h_w4.mlpackage"
        }
    }

    /// ZIP アーカイブ形式で配布されている場合のファイル名（nil なら通常のディレクトリツリー取得）
    public var remoteZipFileName: String? {
        switch self {
        case .moge2ViTL:
            return "moge2-vitl-normal-mixed.mlpackage.zip"
        default:
            return nil
        }
    }

    /// ローカル検索時の候補ファイル名リスト (.mlmodelc キャッシュおよび互換パッケージ名)
    public var candidateFileNames: [String] {
        switch self {
        case .depthAnythingV2Small:
            return [
                "DepthAnythingV2SmallF16.mlmodelc",
                "DepthAnythingV2SmallF16.mlpackage"
            ]
        case .depthPro:
            return [
                "DepthPro.mlmodelc",
                "DepthPro.mlpackage",
                "DepthPro/DepthPro_fp16.mlmodelc",
                "DepthPro/DepthPro_fp16.mlpackage"
            ]
        case .depthAnythingV3Mono:
            return [
                "DepthAnythingV3Mono.mlmodelc",
                "DepthAnythingV3Mono.mlpackage",
                "DepthAnythingV3_base_504.mlmodelc",
                "DepthAnythingV3_base_504.mlpackage",
                "DepthAnythingV3_small_504.mlmodelc",
                "DepthAnythingV3_small_504.mlpackage"
            ]
        case .depthAnythingV2Large:
            return [
                "DepthAnything_v2_large.mlmodelc",
                "DepthAnything_v2_large.mlpackage",
                "DepthAnythingV2LargeF16.mlmodelc",
                "DepthAnythingV2LargeF16.mlpackage",
                "DepthAnythingV2BaseF16.mlmodelc",
                "DepthAnythingV2BaseF16.mlpackage"
            ]
        case .moge2ViTB:
            return [
                "MoGe2_ViTB_Normal_504.mlmodelc",
                "MoGe2_ViTB_Normal_504.mlpackage",
                "moge_vits_normal.mlmodelc",
                "moge_vits_normal.mlpackage"
            ]
        case .moge2ViTL:
            return [
                "moge2-vitl-normal-mixed.mlmodelc",
                "moge2-vitl-normal-mixed.mlpackage",
                "MoGe2_ViTL_Normal.mlmodelc",
                "MoGe2_ViTL_Normal.mlpackage"
            ]
        case .depthPro2Small:
            return [
                "depthpro2-s_w4.mlmodelc",
                "depthpro2-s_w4.mlpackage"
            ]
        case .depthPro2Base:
            return [
                "depthpro2-b_w4.mlmodelc",
                "depthpro2-b_w4.mlpackage"
            ]
        case .depthPro2Large:
            return [
                "depthpro2-l_w4.mlmodelc",
                "depthpro2-l_w4.mlpackage"
            ]
        case .depthPro2Huge:
            return [
                "depthpro2-h_w4.mlmodelc",
                "depthpro2-h_w4.mlpackage"
            ]
        }
    }

    // MARK: - Series-Wide Model Discovery

    /// 全シリーズ共通のデフォルトモデル保存ディレクトリ (`~/Library/Application Support/StereoStudio/Models`)
    public static var defaultModelsDirectory: URL {
        StudioModelLocator.sharedModelsDirectory(subpath: "Models", createIfMissing: false)
    }

    /// 互換維持用: 新規ダウンロードの既定保存先（全シリーズ共通 `~/Library/Application Support/StereoStudio/Models`）を返す
    public static func defaultModelsDirectory(forAppFolder appFolder: String) -> URL {
        _ = appFolder
        return StudioModelLocator.sharedModelsDirectory(subpath: "Models", createIfMissing: false)
    }

    /// ホストアプリおよび Stereo Studio シリーズ他アプリの `Models/` からインストール済みモデルを探索する
    public func locateInstalledModel(preferredAppFolder: String) -> StudioModelLocator.LocatedModel? {
        let subpaths = candidateFileNames.map { "Models/\($0)" }
        return StudioModelLocator.locateFirstExistingItem(
            relativeSubpaths: subpaths,
            preferredAppFolder: preferredAppFolder,
            includeSeriesFolders: true,
            includeLegacyFallback: true
        )
    }

    /// モデルがローカルまたはシリーズ共有フォルダにインストールされているか
    public func isInstalled(preferredAppFolder: String) -> Bool {
        locateInstalledModel(preferredAppFolder: preferredAppFolder) != nil
    }

    /// いずれかの Core ML 深度モデルが利用可能か
    public static func isAnyModelInstalled(preferredAppFolder: String) -> Bool {
        allCases.contains { $0.isInstalled(preferredAppFolder: preferredAppFolder) }
    }
}

/// Apple Depth Pro 2 Multi-function Core ML パッケージの入力解像度プリセット。
/// `apple/DepthPro2-coreml` の `.mlpackage` に内蔵された `res_<W>x<H>` 関数を選択する。
public enum StudioDepthPro2Resolution: String, CaseIterable, Identifiable, Sendable {
    /// 標準 480p（パッケージ既定 `res_854x480`・高速/低メモリ・動画推奨）
    case standard480p = "res_854x480"
    /// 高精細 720p（`res_1280x720`・静止画高精細向け・大容量ユニファイドメモリ推奨）
    case high720p = "res_1280x720"

    public var id: String { rawValue }

    /// Core ML `MLModelConfiguration.functionName` へ渡す関数名（標準は nil として既定関数を利用）
    public var coreMLFunctionName: String? {
        switch self {
        case .standard480p: return nil
        case .high720p:     return "res_1280x720"
        }
    }

    public var displayName: String {
        switch self {
        case .standard480p: return "標準 480p (854×480・推奨)"
        case .high720p:     return "高精細 720p (1280×720・大容量メモリ推奨)"
        }
    }

    public var displayNameEN: String {
        switch self {
        case .standard480p: return "Standard 480p (854×480 · Recommended)"
        case .high720p:     return "High-Res 720p (1280×720 · High Memory)"
        }
    }
}

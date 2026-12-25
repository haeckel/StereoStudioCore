import Foundation

/// Stereo Studio シリーズ共通の補助 AI モデル取得ソース定義
public enum StudioAuxiliaryModelSource: Equatable, Sendable {
    /// GitHub Releases 等からの直接 HTTPS ZIP アーカイブ取得（SHA-256 検証必須）
    case directZip(url: URL, expectedSHA256: String, expectedBytes: Int64)
    /// Hugging Face リポジトリ配下の `.mlpackage` バンドル取得
    case huggingFacePackage(
        repoId: String,
        remoteBundlePrefix: String,
        fallbackRelativeFiles: [String],
        expectedBytes: Int64
    )
}

/// Stereo Studio 全 5 アプリ間で共有管理する補助 AI モデルカタログ（AI 彩色 / 背景インペイント）
public enum StudioAuxiliaryModel: String, CaseIterable, Identifiable, Sendable {
    case ddColorLarge = "ddcolor_large"
    case ddColorTiny = "ddcolor_tiny"
    case lamaInpaint = "lama_inpaint"

    public var id: String { rawValue }

    /// カラー化モデルか（DDColor-Large / DDColor-Tiny）
    public var isColorizerModel: Bool {
        self == .ddColorLarge || self == .ddColorTiny
    }

    public var shortLabel: String {
        switch self {
        case .ddColorLarge: return "🎨 DDColor Large (高品位 FP16)"
        case .ddColorTiny:  return "⚡️ DDColor Tiny (軽量高速)"
        case .lamaInpaint:  return "🧩 LaMa Clean-Plate (背景補完)"
        }
    }

    public var displayName: String {
        switch self {
        case .ddColorLarge: return "DDColor-Large Artistic (FP16・高品位 AI 彩色)"
        case .ddColorTiny:  return "DDColor Tiny (軽量高速・DepthStereo 共有)"
        case .lamaInpaint:  return "LaMa Inpainting (オクルージョン背景クリーンプレート)"
        }
    }

    public var displayNameEN: String {
        switch self {
        case .ddColorLarge: return "DDColor-Large Artistic (FP16 · High-Fidelity AI Color)"
        case .ddColorTiny:  return "DDColor Tiny (Fast & Lightweight · Shared)"
        case .lamaInpaint:  return "LaMa Inpainting (Occlusion Background Clean-Plate)"
        }
    }

    public var badgeSummary: String {
        switch self {
        case .ddColorLarge: return "約404MB (展開446MB) · Apache 2.0 · GitHub Releases · 最高品質彩色"
        case .ddColorTiny:  return "約165MB · Apache 2.0 · Hugging Face · 高速/動画向け"
        case .lamaInpaint:  return "約195MB · Apache 2.0 · Hugging Face · DIBR 隙間補完"
        }
    }

    public var badgeSummaryEN: String {
        switch self {
        case .ddColorLarge: return "~404MB (~446MB unpacked) · Apache 2.0 · GitHub Releases · Studio Color"
        case .ddColorTiny:  return "~165MB · Apache 2.0 · Hugging Face · Fast / Video-Friendly"
        case .lamaInpaint:  return "~195MB · Apache 2.0 · Hugging Face · DIBR Occlusion Fill"
        }
    }

    public var licenseName: String {
        "Apache License 2.0"
    }

    /// 共通保存先 (`~/Library/Application Support/StereoStudio/Models/`) 内のプライマリパッケージ名
    public var primaryPackageName: String {
        switch self {
        case .ddColorLarge: return "StereoColorizer.mlpackage"
        case .ddColorTiny:  return "DDColor_Tiny.mlpackage"
        case .lamaInpaint:  return "LaMa.mlpackage"
        }
    }

    /// ローカル探索時の候補ファイル名リスト（コンパイル済み `.mlmodelc` 優先）
    public var candidateFileNames: [String] {
        switch self {
        case .ddColorLarge:
            return [
                "StereoColorizer.mlmodelc",
                "StereoColorizer.mlpackage"
            ]
        case .ddColorTiny:
            return [
                "DDColor_Tiny.mlmodelc",
                "DDColor_Tiny.mlpackage"
            ]
        case .lamaInpaint:
            return [
                "LaMa.mlmodelc",
                "LaMa.mlpackage"
            ]
        }
    }

    /// ダウンロード元ソース定義
    public var downloadSource: StudioAuxiliaryModelSource {
        switch self {
        case .ddColorLarge:
            return .directZip(
                url: URL(string: "https://github.com/haeckel/StereoStudio-Models/releases/download/ddcolor-large-v1/StereoColorizer_fp16.mlpackage.zip")!,
                expectedSHA256: "5d17742d6fd6efabfdfbbb55d7410cb3db9e2b26ad8d19f128bbf3735ae9cf6f",
                expectedBytes: 423_586_280
            )
        case .ddColorTiny:
            return .huggingFacePackage(
                repoId: "mlboydaisuke/DDColor-Tiny-CoreML",
                remoteBundlePrefix: "DDColor_Tiny.mlpackage",
                fallbackRelativeFiles: [
                    "Manifest.json",
                    "Data/com.apple.CoreML/model.mlmodel",
                    "Data/com.apple.CoreML/weights/weight.bin"
                ],
                expectedBytes: 173_000_000
            )
        case .lamaInpaint:
            return .huggingFacePackage(
                repoId: "mlboydaisuke/LaMa-CoreML",
                remoteBundlePrefix: "LaMa.mlpackage",
                fallbackRelativeFiles: [
                    "Manifest.json",
                    "Data/com.apple.CoreML/model.mlmodel",
                    "Data/com.apple.CoreML/weights/weight.bin"
                ],
                expectedBytes: 205_000_000
            )
        }
    }

    // MARK: - Series-Wide Model Discovery & Removal

    /// 全シリーズ共通の既定保存先ディレクトリ (`~/Library/Application Support/StereoStudio/Models`)
    public static var defaultModelsDirectory: URL {
        StudioModelLocator.sharedModelsDirectory(subpath: "Models", createIfMissing: false)
    }

    /// 共通フォルダ（最優先）およびシリーズ他アプリフォルダからインストール済みモデルを探索する
    public func locateInstalledModel(
        preferredAppFolder: String,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> StudioModelLocator.LocatedModel? {
        let subpaths = candidateFileNames.map { "Models/\($0)" }
        return StudioModelLocator.locateFirstExistingItem(
            relativeSubpaths: subpaths,
            preferredAppFolder: preferredAppFolder,
            includeSeriesFolders: true,
            includeLegacyFallback: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
    }

    /// モデルが共有フォルダまたはシリーズフォルダに導入済みか
    public func isInstalled(
        preferredAppFolder: String,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> Bool {
        locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ) != nil
    }

    /// 共有フォルダおよびシリーズフォルダ配下から該当モデルの `.mlpackage` / `.mlmodelc` を削除する
    /// （アプリバンドル内リソースは削除対象外）
    @discardableResult
    public func removeInstalledModels(
        preferredAppFolder: String,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> [URL] {
        let roots = StudioModelLocator.existingModelRoots(
            preferredAppFolder: preferredAppFolder,
            subpath: "Models",
            includeLegacyFallback: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        var removed: [URL] = []
        for root in roots {
            for name in candidateFileNames {
                let candidate = root.url.appendingPathComponent(name)
                if fileManager.fileExists(atPath: candidate.path) {
                    try fileManager.removeItem(at: candidate)
                    removed.append(candidate)
                }
            }
        }
        // 一時コンパイルキャッシュも併せて掃除
        let tempCacheDir = fileManager.temporaryDirectory.appendingPathComponent("StereoStudioModelCache", isDirectory: true)
        for name in candidateFileNames where name.hasSuffix(".mlmodelc") {
            let cached = tempCacheDir.appendingPathComponent(name)
            if fileManager.fileExists(atPath: cached.path) {
                try? fileManager.removeItem(at: cached)
            }
        }
        return removed
    }
}

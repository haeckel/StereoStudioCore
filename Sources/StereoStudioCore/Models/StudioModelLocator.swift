import Foundation

/// Stereo Studio シリーズ（PanorStereo / DepthStereo / SplatStereo / ViewStereo / 2DtoStereo）間で
/// ダウンロード済み Core ML モデルや AI アセットを安全に自動探索・共有するためのロケータ。
public enum StudioModelLocator {
    /// 全シリーズアプリ共通の新規ダウンロード既定保存先フォルダ名 (`~/Library/Application Support/StereoStudio/Models/`)
    public static let sharedModelsFolderName: String = "StereoStudio"

    /// 標準で検索対象とするシリーズアプリの Application Support フォルダ名一覧
    /// 共通フォルダ（`StereoStudio`）を最優先とし、既存 5 アプリ固有フォルダを後方互換フォールバックとして保持する。
    public static let defaultSeriesAppFolders: [String] = [
        "StereoStudio",
        "PanorStereo",
        "DepthStereo",
        "SplatStereo",
        "ViewStereo",
        "2DtoStereo"
    ]

    /// レガシーアプリ互換のための末尾フォールバックフォルダ名
    public static let legacyFallbackFolders: [String] = [
        "DepthMakerMac"
    ]

    public struct LocatedModel: Equatable {
        public let url: URL
        public let ownerFolder: String

        public init(url: URL, ownerFolder: String) {
            self.url = url
            self.ownerFolder = ownerFolder
        }
    }

    /// 現在のユーザー環境（またはテスト用の基底URL）における Application Support ディレクトリを返す
    public static func applicationSupportBaseURL(
        overrideBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        if let overrideBaseURL = overrideBaseURL {
            return overrideBaseURL
        }
        return fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fileManager.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
    }

    /// 検索優先順位に従って候補 Application Support フォルダリストを構築する。
    /// `includeSeriesFolders == true` の場合は共通フォルダ（`StereoStudio`）を最優先とし、
    /// 続いてホストアプリ固有フォルダおよび既存シリーズ他アプリを後方互換フォールバック順に探索する。
    public static func candidateFolders(
        preferredAppFolder: String,
        additionalFolders: [String] = [],
        includeSeriesFolders: Bool = true,
        includeLegacyFallback: Bool = false
    ) -> [String] {
        var ordered: [String] = []
        func appendUnique(_ name: String) {
            let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !ordered.contains(trimmed) else { return }
            ordered.append(trimmed)
        }

        if includeSeriesFolders {
            appendUnique(sharedModelsFolderName)
        }
        appendUnique(preferredAppFolder)
        for extra in additionalFolders {
            appendUnique(extra)
        }
        if includeSeriesFolders {
            for series in defaultSeriesAppFolders {
                appendUnique(series)
            }
        }
        if includeLegacyFallback {
            for legacy in legacyFallbackFolders {
                appendUnique(legacy)
            }
        }
        return ordered
    }

    /// モデルファイルをシリーズ横断で検索し、最初に見つかった既存パスとその所有フォルダを返す。
    /// - Parameters:
    ///   - relativeSubpath: 例 `"Models/DepthPro/DepthPro_fp16.mlmodelc"` または `"Models/LaMa.mlpackage"`
    ///   - preferredAppFolder: 最優先で探索するアプリ名（現在のホストアプリ名）
    ///   - additionalFolders: 追加探索フォルダ（例 `SHARP` 等）
    ///   - includeSeriesFolders: 他シリーズアプリ（PanorStereo / DepthStereo / SplatStereo）の `Models/` も探索するか
    ///   - includeLegacyFallback: 旧名称フォルダも末尾に含めるか
    public static func locateExistingItem(
        relativeSubpath: String,
        preferredAppFolder: String,
        additionalFolders: [String] = [],
        includeSeriesFolders: Bool = true,
        includeLegacyFallback: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> LocatedModel? {
        let baseURL = applicationSupportBaseURL(overrideBaseURL: overrideAppSupportBaseURL, fileManager: fileManager)
        let folders = candidateFolders(
            preferredAppFolder: preferredAppFolder,
            additionalFolders: additionalFolders,
            includeSeriesFolders: includeSeriesFolders,
            includeLegacyFallback: includeLegacyFallback
        )
        let cleanSubpath = relativeSubpath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))

        for folder in folders {
            let candidate = baseURL
                .appendingPathComponent(folder, isDirectory: true)
                .appendingPathComponent(cleanSubpath)
            if fileManager.fileExists(atPath: candidate.path) {
                return LocatedModel(url: candidate, ownerFolder: folder)
            }
        }
        return nil
    }

    /// 既存ファイルまたは複数代替ファイル名（例 `.mlmodelc` と `.mlpackage`）をまとめてシリーズ横断検索する
    public static func locateFirstExistingItem(
        relativeSubpaths: [String],
        preferredAppFolder: String,
        additionalFolders: [String] = [],
        includeSeriesFolders: Bool = true,
        includeLegacyFallback: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> LocatedModel? {
        let baseURL = applicationSupportBaseURL(overrideBaseURL: overrideAppSupportBaseURL, fileManager: fileManager)
        let folders = candidateFolders(
            preferredAppFolder: preferredAppFolder,
            additionalFolders: additionalFolders,
            includeSeriesFolders: includeSeriesFolders,
            includeLegacyFallback: includeLegacyFallback
        )

        for folder in folders {
            let appRoot = baseURL.appendingPathComponent(folder, isDirectory: true)
            for subpath in relativeSubpaths {
                let clean = subpath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                let candidate = appRoot.appendingPathComponent(clean)
                if fileManager.fileExists(atPath: candidate.path) {
                    return LocatedModel(url: candidate, ownerFolder: folder)
                }
            }
        }
        return nil
    }

    /// 全シリーズアプリ共通の新規ダウンロード既定保存先ディレクトリ (`~/Library/Application Support/StereoStudio/Models`) を返す
    public static func sharedModelsDirectory(
        subpath: String = "Models",
        createIfMissing: Bool = true,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        preferredStorageDirectory(
            appFolder: sharedModelsFolderName,
            subpath: subpath,
            createIfMissing: createIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
    }

    /// 指定したアプリフォルダ配下の保存先サブディレクトリ URL を返す
    public static func preferredStorageDirectory(
        appFolder: String,
        subpath: String = "Models",
        createIfMissing: Bool = true,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        let baseURL = applicationSupportBaseURL(overrideBaseURL: overrideAppSupportBaseURL, fileManager: fileManager)
        let cleanSubpath = subpath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let dir = cleanSubpath.isEmpty
            ? baseURL.appendingPathComponent(appFolder, isDirectory: true)
            : baseURL.appendingPathComponent(appFolder, isDirectory: true).appendingPathComponent(cleanSubpath, isDirectory: true)
        if createIfMissing && !fileManager.fileExists(atPath: dir.path) {
            try? fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir
    }

    /// モデルディレクトリ群（ホストアプリ優先＋シリーズ他アプリ）の実在するルートディレクトリ一覧を返す
    public static func existingModelRoots(
        preferredAppFolder: String,
        subpath: String = "Models",
        additionalFolders: [String] = [],
        includeLegacyFallback: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> [LocatedModel] {
        let baseURL = applicationSupportBaseURL(overrideBaseURL: overrideAppSupportBaseURL, fileManager: fileManager)
        let folders = candidateFolders(
            preferredAppFolder: preferredAppFolder,
            additionalFolders: additionalFolders,
            includeSeriesFolders: true,
            includeLegacyFallback: includeLegacyFallback
        )
        let cleanSubpath = subpath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        var results: [LocatedModel] = []
        for folder in folders {
            let root = cleanSubpath.isEmpty
                ? baseURL.appendingPathComponent(folder, isDirectory: true)
                : baseURL.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(cleanSubpath, isDirectory: true)
            if fileManager.fileExists(atPath: root.path) {
                results.append(LocatedModel(url: root, ownerFolder: folder))
            }
        }
        return results
    }
}

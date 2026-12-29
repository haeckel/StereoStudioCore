import Darwin
import Foundation

/// Stereo Studio シリーズのオンデマンド実写ステレオ深度推定モデル定義。
///
/// 2D 専用アプリ（`2DtoStereo` 等）の補助モデル UI（`StudioAuxiliaryModel.allCases`）へ
/// 不要なステレオモデルを波及させないため、`StudioLanguageModel` と同様に独立カタログとして管理する。
public enum StudioStereoDepthModel: String, CaseIterable, Identifiable, Sendable, Codable {
    case waftStereoDAv2S640FP16 = "waft_stereo_dav2s_640_fp16"

    public var id: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "WAFT-Stereo DAv2S (640px FP16)"
        }
    }

    public var displayName: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "WAFT-Stereo DAv2S-4 (640×640 FP16・次世代ステレオ深度)"
        }
    }

    public var displayNameEN: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "WAFT-Stereo DAv2S-4 (640×640 FP16 · Next-Gen Stereo Depth)"
        }
    }

    public var badgeSummary: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "約142MB (展開155MB) · BSD 3-Clause (DAv2-S Apache 2.0) · 高精度 16-bit RGB+D"
        }
    }

    public var badgeSummaryEN: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "~142MB (~155MB unpacked) · BSD 3-Clause (DAv2-S Apache 2.0) · Precision 16-bit RGB+D"
        }
    }

    public var licenseName: String {
        "BSD 3-Clause License (Depth Anything V2 Small base: Apache License 2.0)"
    }

    public var bucketWidth: Int { 640 }
    public var bucketHeight: Int { 640 }

    /// ダウンロード・展開・ローカル Core ML コンパイルキャッシュに必要な最低空き容量（600 MB）
    public var requiredFreeDiskBytes: Int64 {
        600 * 1024 * 1024
    }

    /// 共通保存先 (`~/Library/Application Support/StereoStudio/Models/`) 内のプライマリパッケージ名
    public var primaryPackageName: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "WAFTStereo_DAv2S_640_fp16.mlpackage"
        }
    }

    /// コンパイル済みキャッシュ (`~/Library/Application Support/StereoStudio/Cache/CoreML/`) 内の `.mlmodelc` 名
    public var compiledCacheName: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "WAFTStereo_DAv2S_640_fp16.mlmodelc"
        }
    }

    /// ANE プリウォームおよび OS ビルド番号追従マーカーファイル名
    public var cacheMarkerFileName: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "waft_dav2s_640_fp16_cache_marker.json"
        }
    }

    /// ローカル探索時の候補バンドル名リスト
    public var candidatePackageNames: [String] {
        [primaryPackageName, compiledCacheName]
    }

    /// GitHub Releases 配布 ZIP の URL（`haeckel/StereoStudio-Models`）
    public var downloadURL: URL {
        switch self {
        case .waftStereoDAv2S640FP16:
            return URL(string: "https://github.com/haeckel/StereoStudio-Models/releases/download/waft-stereo-dav2s-v1/WAFTStereo_DAv2S_640_fp16.mlpackage.zip")!
        }
    }

    /// 配布 ZIP の期待 SHA-256（小文字 64 hex。`export_waft_stereo_coreml.py --size 640` で確定）
    public var expectedSHA256: String {
        switch self {
        case .waftStereoDAv2S640FP16:
            return "1be1401faedb8c5387cb87c53c56d95b88e1badbf4b6cd0c6decd527233d7eb5"
        }
    }

    /// 配布 ZIP の期待サイズ（バイト）
    public var expectedBytes: Int64 {
        switch self {
        case .waftStereoDAv2S640FP16:
            return 142_102_392
        }
    }

    /// `expectedSHA256` が有効な 64 桁 hex かどうか（未公開プレースホルダのままダウンロード開始しないためのガード）
    public var hasConfiguredReleaseDigest: Bool {
        let s = expectedSHA256.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard s.count == 64 else { return false }
        return s.unicodeScalars.allSatisfy {
            ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f")
        }
    }

    // MARK: - Cache Marker (OS Build & Model Digest Tracking)

    public struct CacheMarker: Codable, Equatable, Sendable {
        public let modelId: String
        public let modelSHA256: String
        public let osVersionString: String
        public let anePrewarmed: Bool
        public let updatedAtISO8601: String

        public init(
            modelId: String,
            modelSHA256: String,
            osVersionString: String,
            anePrewarmed: Bool,
            updatedAtISO8601: String = ISO8601DateFormatter().string(from: Date())
        ) {
            self.modelId = modelId
            self.modelSHA256 = modelSHA256
            self.osVersionString = osVersionString
            self.anePrewarmed = anePrewarmed
            self.updatedAtISO8601 = updatedAtISO8601
        }
    }

    // MARK: - Paths, Discovery & Cleanup

    /// 共通モデル保存先 (`~/Library/Application Support/StereoStudio/Models/`)
    public static func modelsDirectory(
        createIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        StudioModelLocator.sharedModelsDirectory(
            subpath: "Models",
            createIfMissing: createIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
    }

    /// Core ML コンパイル済みキャッシュ保存先 (`~/Library/Application Support/StereoStudio/Cache/CoreML/`)
    /// Time Machine バックアップ対象外 (`isExcludedFromBackup = true`) として作成する。
    public static func compiledCacheDirectory(
        createIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        var dir = StudioModelLocator.preferredStorageDirectory(
            appFolder: StudioModelLocator.sharedModelsFolderName,
            subpath: "Cache/CoreML",
            createIfMissing: createIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if createIfMissing {
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? dir.setResourceValues(values)
        }
        return dir
    }

    public func compiledModelCacheURL(
        createParentIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        Self.compiledCacheDirectory(
            createIfMissing: createParentIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ).appendingPathComponent(compiledCacheName, isDirectory: true)
    }

    public func cacheMarkerURL(
        createParentIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        Self.compiledCacheDirectory(
            createIfMissing: createParentIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ).appendingPathComponent(cacheMarkerFileName, isDirectory: false)
    }

    /// 共通フォルダ（最優先）およびシリーズ他アプリフォルダから導入済みモデルを探索する
    public func locateInstalledModel(
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> StudioModelLocator.LocatedModel? {
        let subpaths = candidatePackageNames.map { "Models/\($0)" }
        return StudioModelLocator.locateFirstExistingItem(
            relativeSubpaths: subpaths,
            preferredAppFolder: preferredAppFolder,
            includeSeriesFolders: true,
            includeLegacyFallback: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
    }

    public func isInstalled(
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> Bool {
        locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ) != nil
    }

    /// マーカーを読み出す
    public func readCacheMarker(
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> CacheMarker? {
        let url = cacheMarkerURL(
            createParentIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(CacheMarker.self, from: data)
    }

    /// マーカーを原子的に書き込む
    public func writeCacheMarker(
        _ marker: CacheMarker,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws {
        let url = cacheMarkerURL(
            createParentIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(marker)
        try data.write(to: url, options: .atomic)
    }

    /// ロケール非依存の macOS ビルド識別子（`sysctlbyname("kern.osversion")`、例: `"26B131"`）を返す。
    /// 取得失敗時は数値 OS バージョン表記（例: `"27.2.1"`）へフォールバックする。
    public static func currentOSBuildIdentifier() -> String {
        var size: size_t = 0
        if sysctlbyname("kern.osversion", nil, &size, nil, 0) == 0, size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname("kern.osversion", &buf, &size, nil, 0) == 0 {
                let raw = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if !raw.isEmpty {
                    return raw
                }
            }
        }
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }

    /// 現在の OS ビルドとモデルダイジェストに対して ANE プリウォーム済みキャッシュが有効か判定する
    public func isANEPrewarmCacheValid(
        currentOSVersion: String = StudioStereoDepthModel.currentOSBuildIdentifier(),
        expectedDigestOverride: String? = nil,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> Bool {
        let compiledURL = compiledModelCacheURL(
            createParentIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        guard fileManager.fileExists(atPath: compiledURL.path),
              let marker = readCacheMarker(
                overrideAppSupportBaseURL: overrideAppSupportBaseURL,
                fileManager: fileManager
              ) else {
            return false
        }
        let targetDigest = (expectedDigestOverride ?? expectedSHA256).lowercased()
        return marker.modelId == id
            && marker.anePrewarmed
            && marker.osVersionString == currentOSVersion
            && marker.modelSHA256.lowercased() == targetDigest
    }

    /// 導入済みモデル本体（全候補）および `Cache/CoreML/` 配下の `.mlmodelc`・マーカーを一括削除する
    @discardableResult
    public func removeInstalledModelAndCache(
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> [URL] {
        var removed: [URL] = []
        let roots = StudioModelLocator.existingModelRoots(
            preferredAppFolder: preferredAppFolder,
            subpath: "Models",
            includeLegacyFallback: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        for root in roots {
            for name in candidatePackageNames {
                let target = root.url.appendingPathComponent(name)
                if fileManager.fileExists(atPath: target.path) {
                    try fileManager.removeItem(at: target)
                    removed.append(target)
                }
            }
        }

        let compiledURL = compiledModelCacheURL(
            createParentIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if fileManager.fileExists(atPath: compiledURL.path) {
            try fileManager.removeItem(at: compiledURL)
            removed.append(compiledURL)
        }

        let markerURL = cacheMarkerURL(
            createParentIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if fileManager.fileExists(atPath: markerURL.path) {
            try fileManager.removeItem(at: markerURL)
            removed.append(markerURL)
        }

        return removed
    }

    /// 導入済みモデル本体＋コンパイル済みキャッシュの合計ディスク使用量（バイト）
    public func installedTotalBytes(
        preferredAppFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> Int64 {
        var total: Int64 = 0
        if let located = locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ) {
            total += Self.recursiveSizeBytes(of: located.url, fileManager: fileManager)
        }
        let compiledURL = compiledModelCacheURL(
            createParentIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if fileManager.fileExists(atPath: compiledURL.path) {
            total += Self.recursiveSizeBytes(of: compiledURL, fileManager: fileManager)
        }
        return total
    }

    private static func recursiveSizeBytes(of url: URL, fileManager: FileManager) -> Int64 {
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            let attrs = try? fileManager.attributesOfItem(atPath: url.path)
            return (attrs?[.size] as? Int64) ?? 0
        }
        guard let enumerator = fileManager.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else {
            return 0
        }
        var sum: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               values.isRegularFile == true,
               let sz = values.fileSize {
                sum += Int64(sz)
            }
        }
        return sum
    }
}

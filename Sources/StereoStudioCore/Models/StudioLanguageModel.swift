import Foundation

/// Stereo Studio シリーズ共通のオンデマンド言語 AI モデル定義。
/// Core ML 補助モデル（`StudioAuxiliaryModel`）とは独立して管理し、他アプリ UI への波及を防ぐ。
public enum StudioLanguageModel: String, CaseIterable, Identifiable, Sendable, Codable {
    case gemma4E2BCoreAI32K = "gemma4_e2b_coreai_4k_32k"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .gemma4E2BCoreAI32K:
            return "Gemma 4 E2B (ANE 4K–32K)"
        }
    }

    public var displayNameEN: String {
        switch self {
        case .gemma4E2BCoreAI32K:
            return "Gemma 4 E2B (ANE 4K–32K)"
        }
    }

    public var licenseName: String {
        "Apache License 2.0"
    }

    public var liteRTVersion: String {
        "0.21.0"
    }

    public var maxNumTokens: Int {
        32_768
    }

    /// テンプレート・出力トークン余裕を確保した安全な入力上限トークン数
    public var safeInputTokenLimit: Int {
        31_000
    }

    /// ダウンロード・初回 ANE コンパイルに必要な最低空きディスク容量（6 GB）
    /// 内訳: モデル本体 3.20 GB + 永続 Core AI キャッシュ 1.11 GB + 初回一時領域 ~0.97 GB + 余裕
    public var requiredFreeDiskBytes: Int64 {
        6 * 1024 * 1024 * 1024
    }

    public var primaryFileName: String {
        switch self {
        case .gemma4E2BCoreAI32K:
            return "gemma-4-E2B-it_coreai_4k_32k.litertlm"
        }
    }

    public var downloadURL: URL {
        switch self {
        case .gemma4E2BCoreAI32K:
            return URL(string: "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_coreai_4k_32k.litertlm")!
        }
    }

    public var expectedBytes: Int64 {
        switch self {
        case .gemma4E2BCoreAI32K:
            return 3_199_664_784
        }
    }

    public var expectedSHA256: String {
        switch self {
        case .gemma4E2BCoreAI32K:
            return "219d577d9d0b4c41a73af8adeb9a1762ddab1326183daaf543f8c39bc71a3772"
        }
    }

    public var cacheSubfolderName: String {
        switch self {
        case .gemma4E2BCoreAI32K:
            return "gemma4-e2b-ane-32k"
        }
    }

    // MARK: - Paths & Backup Exclusion

    /// 共通モデル保存先ディレクトリ (`~/Library/Application Support/StereoStudio/Models/`)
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

    /// モデル本体の既定ファイル URL
    public func defaultModelFileURL(
        createParentIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        Self.modelsDirectory(
            createIfMissing: createParentIfMissing,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ).appendingPathComponent(primaryFileName, isDirectory: false)
    }

    /// Core AI コンパイルキャッシュの明示的実ディレクトリ
    /// (`~/Library/Application Support/StereoStudio/Cache/LiteRT/gemma4-e2b-ane-32k/`)
    /// Time Machine 対象外 (`isExcludedFromBackup = true`) として作成する。
    /// Issue #5219 回避のため `":memory"` は絶対に使用しない。
    public func cacheDirectoryURL(
        createIfMissing: Bool = false,
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        var dir = StudioModelLocator.preferredStorageDirectory(
            appFolder: StudioModelLocator.sharedModelsFolderName,
            subpath: "Cache/LiteRT/\(cacheSubfolderName)",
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

    /// `cache_dir` に `":memory"` 等の危険な特殊値が渡されないことを検証する（Issue #5219 ガード）
    public static func validateCacheDirectoryPath(_ path: String) -> Bool {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if trimmed == ":memory" || trimmed == ":nocache" || trimmed.hasPrefix(":") {
            return false
        }
        return trimmed.hasPrefix("/")
    }

    /// 言語 AI モデル・キャッシュ容量の統一フォーマッタ（10 進 GB・小数 2 桁、0 は `"0 KB"`）
    /// 例: `3_199_664_784` → `"3.20 GB"`, `1_110_000_000` → `"1.11 GB"`, `0` → `"0 KB"`
    public static func formatStorageBytes(_ bytes: Int64) -> String {
        if bytes <= 0 {
            return "0 KB"
        }
        let d = Double(bytes)
        if d >= 1_000_000_000.0 {
            return String(format: "%.2f GB", d / 1_000_000_000.0)
        }
        if d >= 1_000_000.0 {
            return String(format: "%.1f MB", d / 1_000_000.0)
        }
        if d >= 1_000.0 {
            return String(format: "%.0f KB", d / 1_000.0)
        }
        return "\(bytes) B"
    }

    /// ダウンロード進捗の数値サマリ（例: `"1.85 / 3.20 GB (58%)・14.2 MB/s"`）
    public static func formatDownloadProgress(
        downloadedBytes: Int64,
        totalBytes: Int64,
        bytesPerSecond: Double = 0.0,
        isJapanese: Bool = true
    ) -> String {
        let safeDownloaded = max(0, downloadedBytes)
        let safeTotal = max(1, totalBytes)
        let dlGB = String(format: "%.2f", Double(safeDownloaded) / 1_000_000_000.0)
        let totGB = String(format: "%.2f", Double(safeTotal) / 1_000_000_000.0)
        let pct = min(100, max(0, Int((Double(safeDownloaded) / Double(safeTotal) * 100.0).rounded())))
        let base = "\(dlGB) / \(totGB) GB (\(pct)%)"
        if bytesPerSecond >= 100_000.0 {
            let mbps = String(format: "%.1f", bytesPerSecond / 1_000_000.0)
            let sep = isJapanese ? "・" : " · "
            return "\(base)\(sep)\(mbps) MB/s"
        }
        return base
    }

    // MARK: - Discovery & Removal

    public func locateInstalledModel(
        preferredAppFolder: String = "ViewStereo",
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> StudioModelLocator.LocatedModel? {
        StudioModelLocator.locateExistingItem(
            relativeSubpath: "Models/\(primaryFileName)",
            preferredAppFolder: preferredAppFolder,
            includeSeriesFolders: true,
            includeLegacyFallback: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
    }

    public func isInstalled(
        preferredAppFolder: String = "ViewStereo",
        overrideAppSupportBaseURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> Bool {
        locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        ) != nil
    }

    @discardableResult
    public func removeInstalledModelAndCache(
        preferredAppFolder: String = "ViewStereo",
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
            let candidate = root.url.appendingPathComponent(primaryFileName, isDirectory: false)
            if fileManager.fileExists(atPath: candidate.path) {
                try fileManager.removeItem(at: candidate)
                removed.append(candidate)
            }
        }
        let cacheDir = cacheDirectoryURL(
            createIfMissing: false,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL,
            fileManager: fileManager
        )
        if fileManager.fileExists(atPath: cacheDir.path) {
            try fileManager.removeItem(at: cacheDir)
            removed.append(cacheDir)
        }
        return removed
    }
}

// MARK: - Warmup Cache Marker

/// 初回 Core AI コンパイル（約 2.5 分）完了の有効性判定マーカー
public struct StudioLanguageModelWarmupMarker: Codable, Equatable, Sendable {
    public static let fileName = ".warmup_marker.json"
    public static let visionGPUFileName = ".warmup_marker_vision_gpu.json"

    /// MLDrift Vision GPU（Metal 3）＋ Vision Adapter（XNNPACK）の必須物理キャッシュファイルサフィックス
    public static let requiredVisionGPUCacheSuffixes: [String] = [
        "_mldrift_weight_cache.bin",
        "_mldrift_program_cache.bin",
        ".vision_adapter.xnnpack_cache"
    ]

    public let modelSHA256: String
    public let osBuildVersion: String
    public let chipModel: String
    public let liteRTVersion: String
    public let warmedUpAt: Date

    public init(
        modelSHA256: String,
        osBuildVersion: String,
        chipModel: String,
        liteRTVersion: String,
        warmedUpAt: Date = Date()
    ) {
        self.modelSHA256 = modelSHA256.lowercased()
        self.osBuildVersion = osBuildVersion
        self.chipModel = chipModel
        self.liteRTVersion = liteRTVersion
        self.warmedUpAt = warmedUpAt
    }

    /// 現在のホスト環境（OS BuildVersion + チップ型番）から期待マーカーを生成する
    public static func currentEnvironment(
        for model: StudioLanguageModel,
        osBuildVersion: String? = nil,
        chipModel: String? = nil
    ) -> StudioLanguageModelWarmupMarker {
        StudioLanguageModelWarmupMarker(
            modelSHA256: model.expectedSHA256,
            osBuildVersion: osBuildVersion ?? Self.currentOSBuildVersion(),
            chipModel: chipModel ?? Self.currentChipModel(),
            liteRTVersion: model.liteRTVersion
        )
    }

    public static func currentOSBuildVersion() -> String {
        ProcessInfo.processInfo.operatingSystemVersionString
    }

    public static func currentChipModel() -> String {
        var size = 0
        if sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 0 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0) == 0 {
                let s = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if !s.isEmpty { return s }
            }
        }
        var hwSize = 0
        if sysctlbyname("hw.model", nil, &hwSize, nil, 0) == 0, hwSize > 0 {
            var buf = [CChar](repeating: 0, count: hwSize)
            if sysctlbyname("hw.model", &buf, &hwSize, nil, 0) == 0 {
                let s = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if !s.isEmpty { return s }
            }
        }
        return "AppleSilicon"
    }

    public func matchesEnvironment(_ other: StudioLanguageModelWarmupMarker) -> Bool {
        modelSHA256.lowercased() == other.modelSHA256.lowercased()
            && osBuildVersion == other.osBuildVersion
            && chipModel == other.chipModel
            && liteRTVersion == other.liteRTVersion
    }

    public static func markerURL(in cacheDir: URL) -> URL {
        cacheDir.appendingPathComponent(fileName, isDirectory: false)
    }

    public func write(to cacheDir: URL, fileManager: FileManager = .default) throws {
        try fileManager.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        try data.write(to: Self.markerURL(in: cacheDir), options: [.atomic])
    }

    public static func read(from cacheDir: URL) -> StudioLanguageModelWarmupMarker? {
        guard let data = try? Data(contentsOf: markerURL(in: cacheDir)) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(StudioLanguageModelWarmupMarker.self, from: data)
    }

    /// マーカー一致 **かつ** 実 `litert_coreai_cache_*` フォルダ（および内部ファイル）が存在する場合のみ true
    public static func isWarmupCacheValid(
        in cacheDir: URL,
        expected: StudioLanguageModelWarmupMarker,
        fileManager: FileManager = .default
    ) -> Bool {
        guard let saved = read(from: cacheDir), saved.matchesEnvironment(expected) else {
            return false
        }
        guard let entries = try? fileManager.contentsOfDirectory(
            at: cacheDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        let cacheDirs = entries.filter { url in
            url.lastPathComponent.hasPrefix("litert_coreai_cache_")
                && ((try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false)
        }
        guard !cacheDirs.isEmpty else { return false }
        return cacheDirs.contains { dir in
            let sub = (try? fileManager.contentsOfDirectory(atPath: dir.path)) ?? []
            return !sub.isEmpty
        }
    }

    // MARK: - Vision GPU (MLDrift / Metal 3) Separate Cache Marker

    public static func visionGPUMarkerURL(in cacheDir: URL) -> URL {
        cacheDir.appendingPathComponent(visionGPUFileName, isDirectory: false)
    }

    public func writeVisionGPUMarker(to cacheDir: URL, fileManager: FileManager = .default) throws {
        try fileManager.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        try data.write(to: Self.visionGPUMarkerURL(in: cacheDir), options: [.atomic])
    }

    public static func readVisionGPUMarker(
        from cacheDir: URL,
        fileManager: FileManager = .default
    ) -> StudioLanguageModelWarmupMarker? {
        let url = visionGPUMarkerURL(in: cacheDir)
        guard fileManager.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else {
            return nil
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(StudioLanguageModelWarmupMarker.self, from: data)
    }

    /// MLDrift Vision GPU キャッシュ（weight / program）および Vision Adapter XNNPACK キャッシュの 3 ファイルが
    /// いずれも非空の通常ファイルとして存在するか検証する。
    public static func hasPhysicalVisionGPUCacheFiles(
        in cacheDir: URL,
        fileManager: FileManager = .default
    ) -> Bool {
        guard let entries = try? fileManager.contentsOfDirectory(
            at: cacheDir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }

        for suffix in requiredVisionGPUCacheSuffixes {
            let matchedNonEmpty = entries.contains { url in
                guard url.lastPathComponent.hasSuffix(suffix) else { return false }
                guard let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      vals.isRegularFile == true,
                      let size = vals.fileSize,
                      size > 0 else {
                    return false
                }
                return true
            }
            if !matchedNonEmpty {
                return false
            }
        }
        return true
    }

    /// テキスト NPU キャッシュ（`.warmup_marker.json` + `litert_coreai_cache_*`）が有効、**かつ**
    /// Vision GPU マーカー（`.warmup_marker_vision_gpu.json`）が環境一致し、**かつ**
    /// MLDrift / Vision Adapter の 3 種キャッシュファイルがすべて非空で存在する場合のみ `true`。
    public static func isVisionGPUWarmupCacheValid(
        in cacheDir: URL,
        expected: StudioLanguageModelWarmupMarker,
        fileManager: FileManager = .default
    ) -> Bool {
        guard isWarmupCacheValid(in: cacheDir, expected: expected, fileManager: fileManager) else {
            return false
        }
        guard let savedVision = readVisionGPUMarker(from: cacheDir, fileManager: fileManager),
              savedVision.matchesEnvironment(expected) else {
            return false
        }
        return hasPhysicalVisionGPUCacheFiles(in: cacheDir, fileManager: fileManager)
    }
}

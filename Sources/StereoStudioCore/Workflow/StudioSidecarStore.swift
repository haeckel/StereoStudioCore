import Foundation
import CryptoKit

/// 画像ファイル隣の `.vstereo` サイドカーと、読み取り専用フォルダ時の
/// `~/Library/Application Support/StereoStudio/Sidecars/` キャッシュを自動切り替えする
/// ハイブリッド非破壊サイドカー保存基盤。
public enum StudioSidecarStore {
    public static let defaultExtension = "vstereo"

    public static func defaultCacheDirectory(fileManager: FileManager = .default) -> URL {
        let appSupport = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fileManager.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport
            .appendingPathComponent("StereoStudio", isDirectory: true)
            .appendingPathComponent("Sidecars", isDirectory: true)
    }

    /// 画像ファイルに隣接するサイドカー URL（例: `photo.jpg` -> `photo.jpg.vstereo`）
    public static func adjacentSidecarURL(for mediaURL: URL, fileExtension: String = defaultExtension) -> URL {
        mediaURL.appendingPathExtension(fileExtension)
    }

    /// 読み取り専用フォルダ用フォールバックキャッシュ URL
    public static func fallbackCacheURL(
        for mediaURL: URL,
        fileExtension: String = defaultExtension,
        cacheDirectory: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL {
        let dir = cacheDirectory ?? defaultCacheDirectory(fileManager: fileManager)
        let digest = SHA256.hash(data: Data(mediaURL.standardizedFileURL.path.utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return dir.appendingPathComponent("\(hex).\(fileExtension)")
    }

    /// 隣接サイドカー → キャッシュサイドカーの優先順で読み込みを試みる
    public static func load<T: Decodable>(
        _ type: T.Type,
        for mediaURL: URL,
        fileExtension: String = defaultExtension,
        cacheDirectory: URL? = nil,
        fileManager: FileManager = .default
    ) -> (payload: T, sourceURL: URL)? {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        let adj = adjacentSidecarURL(for: mediaURL, fileExtension: fileExtension)
        if fileManager.fileExists(atPath: adj.path),
           let data = try? Data(contentsOf: adj),
           let decoded = try? decoder.decode(T.self, from: data) {
            return (decoded, adj)
        }

        let cached = fallbackCacheURL(for: mediaURL, fileExtension: fileExtension, cacheDirectory: cacheDirectory, fileManager: fileManager)
        if fileManager.fileExists(atPath: cached.path),
           let data = try? Data(contentsOf: cached),
           let decoded = try? decoder.decode(T.self, from: data) {
            return (decoded, cached)
        }

        return nil
    }

    /// 元フォルダが書き込み可能なら隣接 `.vstereo` へ、不可ならキャッシュへ非破壊保存する
    @discardableResult
    public static func save<T: Encodable>(
        _ payload: T,
        for mediaURL: URL,
        fileExtension: String = defaultExtension,
        cacheDirectory: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> (savedURL: URL, usedFallbackCache: Bool) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(payload)

        let adj = adjacentSidecarURL(for: mediaURL, fileExtension: fileExtension)
        let parentDir = mediaURL.deletingLastPathComponent()
        if fileManager.isWritableFile(atPath: parentDir.path) {
            do {
                try data.write(to: adj, options: .atomic)
                return (adj, false)
            } catch {
                // Fall through to cache on unexpected write failure
            }
        }

        let cacheDir = cacheDirectory ?? defaultCacheDirectory(fileManager: fileManager)
        try fileManager.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let cached = fallbackCacheURL(for: mediaURL, fileExtension: fileExtension, cacheDirectory: cacheDir, fileManager: fileManager)
        try data.write(to: cached, options: .atomic)
        return (cached, true)
    }
}

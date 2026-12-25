import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
#if os(macOS)
import AppKit
#endif

/// StereoStudio エコシステム間のハンドオフ先アプリケーション定義
public enum StudioAppTarget: String, Codable, CaseIterable {
    case viewstereo
    case splatstereo
    case depthstereo
    case panorstereo
    case twoDToStereo = "twodtostereo"

    public var urlScheme: String { rawValue }

    public var bundleIdentifier: String {
        switch self {
        case .viewstereo: return "jp.p-media.ViewStereo"
        case .splatstereo: return "jp.p-media.SplatStereo"
        case .depthstereo: return "jp.p-media.DepthStereo"
        case .panorstereo: return "jp.p-media.PanorStereo"
        case .twoDToStereo: return "jp.p-media.2DtoStereo"
        }
    }

    public var displayName: String {
        switch self {
        case .viewstereo: return "ViewStereo"
        case .splatstereo: return "SplatStereo"
        case .depthstereo: return "DepthStereo"
        case .panorstereo: return "PanorStereo"
        case .twoDToStereo: return "2DtoStereo"
        }
    }

    public var officialURL: URL {
        switch self {
        case .viewstereo: return URL(string: "https://viewstereo.p-media.jp/")!
        case .splatstereo: return URL(string: "https://splatstereo.p-media.jp/")!
        case .depthstereo: return URL(string: "https://depthstereo.p-media.jp/")!
        case .panorstereo: return URL(string: "https://panorstereo.p-media.jp/")!
        case .twoDToStereo: return URL(string: "https://2dtostereo.p-media.jp/")!
        }
    }

    /// 各アプリが標準で期待する深度・視差マップの向き
    public var preferredDepthConvention: StudioDepthConvention {
        switch self {
        case .viewstereo, .splatstereo, .twoDToStereo:
            return .disparityNearHigh
        case .depthstereo, .panorstereo:
            return .depthNearLow
        }
    }

    /// 自アプリを除いた送信先アプリ一覧を返す
    public static func otherApps(excluding selfTarget: StudioAppTarget) -> [StudioAppTarget] {
        allCases.filter { $0 != selfTarget }
    }
}

/// 深度・視差値の方向規約（アプリ間の向きの違いを自動吸収するためのメタデータ）
public enum StudioDepthConvention: String, Codable, Equatable, Sendable {
    /// 0.0 = 奥（遠景）、1.0 = 手前（近景）（ViewStereo / SplatStereo 規約）
    case disparityNearHigh = "disparity_near_high"
    /// 0.0 = 手前（近景）、1.0 = 奥（遠景）（DepthStereo / 深度マップ規約）
    case depthNearLow = "depth_near_low"

    /// 正規化済み深度配列を指定したターゲット規約へ変換する
    public static func convert(
        _ values: [Float],
        from source: StudioDepthConvention,
        to target: StudioDepthConvention
    ) -> [Float] {
        guard source != target else { return values }
        return values.map { v in
            let clamped = max(0.0, min(1.0, v))
            return 1.0 - clamped
        }
    }
}

/// `~/Library/Application Support/StereoStudio/Handoff/<UUID>/handoff.json` スキーマ
public struct StudioHandoffPayload: Codable, Equatable {
    public let id: String
    public let version: Int
    public let createdAt: Date
    public let sourceApp: String
    public let sourceTitle: String?
    public let colorFilename: String
    public let depthFilename: String?
    public let rgbdFilename: String?
    public let depthConvention: StudioDepthConvention
    public let zeroDisparityPlane: Double?
    public let imageWidth: Int
    public let imageHeight: Int
    public let metadata: [String: String]?

    public init(
        id: String,
        version: Int = 1,
        createdAt: Date = Date(),
        sourceApp: String,
        sourceTitle: String? = nil,
        colorFilename: String = "color.png",
        depthFilename: String? = "depth16.png",
        rgbdFilename: String? = nil,
        depthConvention: StudioDepthConvention,
        zeroDisparityPlane: Double? = nil,
        imageWidth: Int,
        imageHeight: Int,
        metadata: [String: String]? = nil
    ) {
        self.id = id
        self.version = version
        self.createdAt = createdAt
        self.sourceApp = sourceApp
        self.sourceTitle = sourceTitle
        self.colorFilename = colorFilename
        self.depthFilename = depthFilename
        self.rgbdFilename = rgbdFilename
        self.depthConvention = depthConvention
        self.zeroDisparityPlane = zeroDisparityPlane
        self.imageWidth = imageWidth
        self.imageHeight = imageHeight
        self.metadata = metadata
    }
}

/// 受信アプリ側が `readPackage` で取得するデコード済みハンドオフデータ
public struct LoadedHandoffPackage {
    public let payload: StudioHandoffPayload
    public let directoryURL: URL
    public let colorImageURL: URL
    public let colorImage: CGImage
    public let depthValues: [Float]?
    public let depthConvention: StudioDepthConvention
    public let rgbdImageURL: URL?

    public init(
        payload: StudioHandoffPayload,
        directoryURL: URL,
        colorImageURL: URL,
        colorImage: CGImage,
        depthValues: [Float]?,
        depthConvention: StudioDepthConvention,
        rgbdImageURL: URL?
    ) {
        self.payload = payload
        self.directoryURL = directoryURL
        self.colorImageURL = colorImageURL
        self.colorImage = colorImage
        self.depthValues = depthValues
        self.depthConvention = depthConvention
        self.rgbdImageURL = rgbdImageURL
    }
}

public enum StudioHandoffError: Error, LocalizedError {
    case invalidHandoffID
    case packageNotFound(URL)
    case colorEncodingFailed
    case colorDecodingFailed(URL)
    case depthEncodingFailed

    public var errorDescription: String? {
        switch self {
        case .invalidHandoffID:
            return "Invalid handoff package UUID."
        case .packageNotFound(let url):
            return "Handoff package not found at \(url.path)."
        case .colorEncodingFailed:
            return "Failed to encode RGB image to PNG."
        case .colorDecodingFailed(let url):
            return "Failed to decode RGB image at \(url.path)."
        case .depthEncodingFailed:
            return "Failed to encode 16-bit depth map to PNG."
        }
    }
}

/// 共有ステージングフォルダ ＋ カスタム URL スキームによるアプリ間ハンドオフ管理
public enum StudioHandoffManager {
    public static let handoffJSONFilename = "handoff.json"
    public static let defaultExpirationSeconds: TimeInterval = 24 * 60 * 60

    /// 共有ステージングルート: `~/Library/Application Support/StereoStudio/Handoff/`
    public static func defaultStagingRootURL(fileManager: FileManager = .default) -> URL {
        let appSupport = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fileManager.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport
            .appendingPathComponent("StereoStudio", isDirectory: true)
            .appendingPathComponent("Handoff", isDirectory: true)
    }

    /// 対象アプリ向けのハンドオフ URL (`<scheme>://handoff?id=<UUID>`) を構築する
    public static func handoffURL(for target: StudioAppTarget, id: String) -> URL? {
        var components = URLComponents()
        components.scheme = target.urlScheme
        components.host = "handoff"
        components.queryItems = [URLQueryItem(name: "id", value: id)]
        return components.url
    }

    /// 受信したカスタム URL (`<scheme>://handoff?id=<UUID>`) から安全な UUID 文字列を取り出す
    public static func parseHandoffID(from url: URL) -> String? {
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              components.host?.lowercased() == "handoff",
              let rawID = components.queryItems?.first(where: { $0.name == "id" })?.value,
              let parsedUUID = UUID(uuidString: rawID) else {
            return nil
        }
        return parsedUUID.uuidString
    }

    /// 24時間以上経過した一時ハンドオフフォルダを自動掃除する
    @discardableResult
    public static func cleanupExpiredPackages(
        olderThan maxAge: TimeInterval = defaultExpirationSeconds,
        stagingRootURL: URL? = nil,
        now: Date = Date(),
        fileManager: FileManager = .default
    ) -> Int {
        let root = stagingRootURL ?? defaultStagingRootURL(fileManager: fileManager)
        guard let entries = try? fileManager.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.contentModificationDateKey, .creationDateKey, .isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }

        var removedCount = 0
        for entry in entries {
            let values = try? entry.resourceValues(forKeys: [.contentModificationDateKey, .creationDateKey, .isDirectoryKey])
            guard values?.isDirectory == true else { continue }
            let timestamp = values?.contentModificationDate ?? values?.creationDate ?? now
            if now.timeIntervalSince(timestamp) >= maxAge {
                if (try? fileManager.removeItem(at: entry)) != nil {
                    removedCount += 1
                }
            }
        }
        return removedCount
    }

    /// 送信元アプリから RGB 画像と（任意で）深度マップを共有ステージングへ書き出す
    public static func writePackage(
        sourceApp: String,
        sourceTitle: String? = nil,
        colorImage: CGImage,
        depthValues: [Float]? = nil,
        depthConvention: StudioDepthConvention = .disparityNearHigh,
        zeroDisparityPlane: Double? = nil,
        includeRGBDSideBySide: Bool = false,
        metadata: [String: String]? = nil,
        stagingRootURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> (id: String, directoryURL: URL) {
        let root = stagingRootURL ?? defaultStagingRootURL(fileManager: fileManager)
        cleanupExpiredPackages(stagingRootURL: root, fileManager: fileManager)

        let id = UUID().uuidString
        let pkgDir = root.appendingPathComponent(id, isDirectory: true)
        try fileManager.createDirectory(at: pkgDir, withIntermediateDirectories: true)

        guard let colorData = RGBDImageCodec.encodeCGImageToPNGData(colorImage) else {
            throw StudioHandoffError.colorEncodingFailed
        }
        let colorName = "color.png"
        try colorData.write(to: pkgDir.appendingPathComponent(colorName), options: .atomic)

        let width = colorImage.width
        let height = colorImage.height
        var depthName: String?
        var rgbdName: String?

        if let depthValues, depthValues.count == width * height {
            guard let depthPNG = RGBDImageCodec.encodeDisparityTo16BitPNG(
                values: depthValues,
                width: width,
                height: height
            ) else {
                throw StudioHandoffError.depthEncodingFailed
            }
            depthName = "depth16.png"
            try depthPNG.write(to: pkgDir.appendingPathComponent("depth16.png"), options: .atomic)

            if includeRGBDSideBySide,
               let depthSrc = CGImageSourceCreateWithData(depthPNG as CFData, nil),
               let depthCG = CGImageSourceCreateImageAtIndex(depthSrc, 0, nil),
               let rgbdPNG = RGBDImageCodec.composeRGBDSideBySidePNG(colorImage: colorImage, depthImage: depthCG) {
                rgbdName = "rgbd.png"
                try rgbdPNG.write(to: pkgDir.appendingPathComponent("rgbd.png"), options: .atomic)
            }
        }

        let payload = StudioHandoffPayload(
            id: id,
            sourceApp: sourceApp,
            sourceTitle: sourceTitle,
            colorFilename: colorName,
            depthFilename: depthName,
            rgbdFilename: rgbdName,
            depthConvention: depthConvention,
            zeroDisparityPlane: zeroDisparityPlane,
            imageWidth: width,
            imageHeight: height,
            metadata: metadata
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let jsonData = try encoder.encode(payload)
        try jsonData.write(to: pkgDir.appendingPathComponent(handoffJSONFilename), options: .atomic)

        return (id, pkgDir)
    }

    /// 受信側アプリからハンドオフパッケージを読み込み、必要に応じて深度規約を自動変換する
    public static func readPackage(
        id: String,
        targetConvention: StudioDepthConvention? = nil,
        stagingRootURL: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> LoadedHandoffPackage {
        guard let validUUID = UUID(uuidString: id) else {
            throw StudioHandoffError.invalidHandoffID
        }
        let cleanID = validUUID.uuidString
        let root = stagingRootURL ?? defaultStagingRootURL(fileManager: fileManager)
        let pkgDir = root.appendingPathComponent(cleanID, isDirectory: true)
        let jsonURL = pkgDir.appendingPathComponent(handoffJSONFilename)

        guard fileManager.fileExists(atPath: jsonURL.path) else {
            throw StudioHandoffError.packageNotFound(pkgDir)
        }

        let jsonData = try Data(contentsOf: jsonURL)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let payload = try decoder.decode(StudioHandoffPayload.self, from: jsonData)

        let colorURL = pkgDir.appendingPathComponent(payload.colorFilename)
        guard let colorSrc = CGImageSourceCreateWithURL(colorURL as CFURL, nil),
              let colorImage = CGImageSourceCreateImageAtIndex(colorSrc, 0, nil) else {
            throw StudioHandoffError.colorDecodingFailed(colorURL)
        }

        var loadedDepth: [Float]?
        var finalConvention = payload.depthConvention

        if let depthFile = payload.depthFilename {
            let depthURL = pkgDir.appendingPathComponent(depthFile)
            if let depthSrc = CGImageSourceCreateWithURL(depthURL as CFURL, nil),
               let depthCG = CGImageSourceCreateImageAtIndex(depthSrc, 0, nil),
               let rawValues = RGBDImageCodec.extractNormalizedDisparity(from: depthCG) {
                if let targetConvention {
                    loadedDepth = StudioDepthConvention.convert(
                        rawValues,
                        from: payload.depthConvention,
                        to: targetConvention
                    )
                    finalConvention = targetConvention
                } else {
                    loadedDepth = rawValues
                }
            }
        }

        let rgbdURL = payload.rgbdFilename.map { pkgDir.appendingPathComponent($0) }
        return LoadedHandoffPackage(
            payload: payload,
            directoryURL: pkgDir,
            colorImageURL: colorURL,
            colorImage: colorImage,
            depthValues: loadedDepth,
            depthConvention: finalConvention,
            rgbdImageURL: rgbdURL
        )
    }

    #if os(macOS)
    /// 対象アプリが Mac にインストール済みか確認する
    public static func isTargetAppInstalled(_ target: StudioAppTarget) -> Bool {
        guard let probeURL = handoffURL(for: target, id: UUID().uuidString) else {
            return false
        }
        return NSWorkspace.shared.urlForApplication(toOpen: probeURL) != nil
    }

    /// 対象アプリをカスタム URL スキームで起動・前面化する
    @discardableResult
    public static func openTargetApp(_ target: StudioAppTarget, id: String) -> Bool {
        guard let url = handoffURL(for: target, id: id) else { return false }
        return NSWorkspace.shared.open(url)
    }

    /// 受信した URL が `<scheme>://handoff?id=<UUID>` の場合、パッケージを読み込んで
    /// ターゲットの深度規約へ変換した一時ファイル URL（`*_rgbd.png` または `*.png`）を返す。
    /// 通常のファイル URL 等の場合は `nil` を返す。
    public static func resolveHandoffOpenURLIfApplicable(
        _ url: URL,
        for target: StudioAppTarget,
        stagingRootURL: URL? = nil,
        fileManager: FileManager = .default
    ) -> URL? {
        guard let id = parseHandoffID(from: url) else {
            return nil
        }
        guard let loaded = try? readPackage(
            id: id,
            targetConvention: target.preferredDepthConvention,
            stagingRootURL: stagingRootURL,
            fileManager: fileManager
        ) else {
            return nil
        }

        let rawTitle = (loaded.payload.sourceTitle?.isEmpty == false ? loaded.payload.sourceTitle! : "handoff")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")

        if let depthValues = loaded.depthValues,
           let depthPNG = RGBDImageCodec.encodeDisparityTo16BitPNG(
               values: depthValues,
               width: loaded.colorImage.width,
               height: loaded.colorImage.height
           ),
           let depthSrc = CGImageSourceCreateWithData(depthPNG as CFData, nil),
           let depthCG = CGImageSourceCreateImageAtIndex(depthSrc, 0, nil),
           let rgbdPNG = RGBDImageCodec.composeRGBDSideBySidePNG(
               colorImage: loaded.colorImage,
               depthImage: depthCG
           ) {
            let outURL = loaded.directoryURL.appendingPathComponent("\(rawTitle)_rgbd.png")
            if (try? rgbdPNG.write(to: outURL, options: .atomic)) != nil {
                return outURL
            }
        }

        let fallbackURL = loaded.directoryURL.appendingPathComponent("\(rawTitle).png")
        if (try? fileManager.copyItem(at: loaded.colorImageURL, to: fallbackURL)) != nil {
            return fallbackURL
        }
        return loaded.colorImageURL
    }
    #endif
}

import SwiftUI
import Combine
import os
import AppKit

// MARK: - Brand Configuration & Version Payload

/// 各アプリのアップデートチェックおよび通知 UI を構成するためのブランド設定
public struct StudioUpdateBrandConfig {
    public let appName: String
    public let bundleIdentifier: String
    public let updateJsonURL: URL
    public let websiteURL: URL
    public let fallbackVersion: String
    public let skippedVersionDefaultsKey: String
    public let defaultDMGFileName: String

    public init(
        appName: String,
        bundleIdentifier: String,
        updateJsonURL: URL,
        websiteURL: URL,
        fallbackVersion: String,
        skippedVersionDefaultsKey: String,
        defaultDMGFileName: String
    ) {
        self.appName = appName
        self.bundleIdentifier = bundleIdentifier
        self.updateJsonURL = updateJsonURL
        self.websiteURL = websiteURL
        self.fallbackVersion = fallbackVersion
        self.skippedVersionDefaultsKey = skippedVersionDefaultsKey
        self.defaultDMGFileName = defaultDMGFileName
    }

    public static let panorStereo = StudioUpdateBrandConfig(
        appName: "PanorStereo",
        bundleIdentifier: "com.okano.PanorStereo",
        updateJsonURL: URL(string: "https://panorstereo.p-media.jp/update-macos27.json")!,
        websiteURL: URL(string: "https://panorstereo.p-media.jp")!,
        fallbackVersion: "0.6.0",
        skippedVersionDefaultsKey: "PanorStereo_SkippedVersion",
        defaultDMGFileName: "PanorStereo-macOS27.dmg"
    )

    public static let depthStereo = StudioUpdateBrandConfig(
        appName: "DepthStereo",
        bundleIdentifier: "com.okano.DepthStereo",
        updateJsonURL: URL(string: "https://depthstereo.p-media.jp/update-macos27.json")!,
        websiteURL: URL(string: "https://depthstereo.p-media.jp")!,
        fallbackVersion: "0.5.1",
        skippedVersionDefaultsKey: "DepthStereo_SkippedVersion",
        defaultDMGFileName: "DepthStereo-macOS27.dmg"
    )

    public static let splatStereo = StudioUpdateBrandConfig(
        appName: "SplatStereo",
        bundleIdentifier: "com.okano.SplatStereo",
        updateJsonURL: URL(string: "https://splatstereo.p-media.jp/update-macos27.json")!,
        websiteURL: URL(string: "https://splatstereo.p-media.jp")!,
        fallbackVersion: "2.4.1",
        skippedVersionDefaultsKey: "SplatStereo_SkippedVersion",
        defaultDMGFileName: "SplatStereo-macOS27.dmg"
    )

    public static let viewStereo = StudioUpdateBrandConfig(
        appName: "ViewStereo",
        bundleIdentifier: "jp.p-media.ViewStereo",
        updateJsonURL: URL(string: "https://viewstereo.p-media.jp/update-macos27.json")!,
        websiteURL: URL(string: "https://viewstereo.p-media.jp")!,
        fallbackVersion: "0.8.1",
        skippedVersionDefaultsKey: "ViewStereo_SkippedVersion",
        defaultDMGFileName: "ViewStereo-macOS27.dmg"
    )

    public static let twoDToStereo = StudioUpdateBrandConfig(
        appName: "2DtoStereo",
        bundleIdentifier: "jp.p-media.2DtoStereo",
        updateJsonURL: URL(string: "https://2dtostereo.p-media.jp/update-macos27.json")!,
        websiteURL: URL(string: "https://2dtostereo.p-media.jp")!,
        fallbackVersion: "0.3.0",
        skippedVersionDefaultsKey: "2DtoStereo_SkippedVersion",
        defaultDMGFileName: "2DtoStereo-macOS27.dmg"
    )

    /// 現在のメインバンドルIDからデフォルトのブランド設定を推測する
    public static func defaultForMainBundle() -> StudioUpdateBrandConfig {
        switch Bundle.main.bundleIdentifier {
        case twoDToStereo.bundleIdentifier:
            return .twoDToStereo
        case viewStereo.bundleIdentifier:
            return .viewStereo
        case depthStereo.bundleIdentifier:
            return .depthStereo
        case splatStereo.bundleIdentifier:
            return .splatStereo
        default:
            return .panorStereo
        }
    }
}

public struct StudioUpdateMetadata: Codable {
    public let latestVersion: String
    public let releaseDate: String
    public let downloadUrl: String
    public let changelog: [String: String]
    public let minimumSupportedVersion: String
    public let minimumMacOSVersion: String?

    public init(
        latestVersion: String,
        releaseDate: String,
        downloadUrl: String,
        changelog: [String: String],
        minimumSupportedVersion: String,
        minimumMacOSVersion: String? = nil
    ) {
        self.latestVersion = latestVersion
        self.releaseDate = releaseDate
        self.downloadUrl = downloadUrl
        self.changelog = changelog
        self.minimumSupportedVersion = minimumSupportedVersion
        self.minimumMacOSVersion = minimumMacOSVersion
    }

    enum CodingKeys: String, CodingKey {
        case latestVersion = "latest_version"
        case releaseDate = "release_date"
        case downloadUrl = "download_url"
        case changelog
        case minimumSupportedVersion = "minimum_supported_version"
        case minimumMacOSVersion = "minimum_macos_version"
    }
}

// MARK: - Studio Update Manager

/// Stereo Studio シリーズ共通のアップデート確認・メタデータ検証・アプリ内 DMG ダウンロード管理クラス
public final class StudioUpdateManager: NSObject, ObservableObject, URLSessionDownloadDelegate {
    public static let shared = StudioUpdateManager()

    @Published public var brand: StudioUpdateBrandConfig

    @Published public var isChecking = false
    @Published public var updateAvailable = false
    @Published public var isUpToDateAlert = false
    @Published public var latestMetadata: StudioUpdateMetadata?
    @Published public var errorMessage: String?

    // アプリ内ダウンロード進行管理用
    @Published public var isDownloading = false
    @Published public var isDownloadReady = false
    @Published public var downloadProgress: Double = 0.0
    @Published public var downloadBytesString: String = ""
    @Published public var downloadStatusText: String = ""

    private var downloadTask: URLSessionDownloadTask?
    private var downloadSession: URLSession?
    private let metadataSession: URLSession
    private var cancellables = Set<AnyCancellable>()
    private var logger: Logger

    public init(
        brand: StudioUpdateBrandConfig = .defaultForMainBundle(),
        metadataSession: URLSession = .shared
    ) {
        self.brand = brand
        self.metadataSession = metadataSession
        self.logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? brand.bundleIdentifier, category: "UpdateManager")
        super.init()
    }

    /// ホストアプリのブランド設定（update.json URL / SkippedVersion キー / フォールバック版など）を登録する
    public func configure(brand: StudioUpdateBrandConfig) {
        let apply = {
            self.brand = brand
            self.logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? brand.bundleIdentifier, category: "UpdateManager")
        }
        if Thread.isMainThread {
            apply()
        } else {
            DispatchQueue.main.async(execute: apply)
        }
    }

    /// 現在のアプリケーションバージョンを取得する
    public var currentVersion: String {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? brand.fallbackVersion
    }

    /// アップデート情報のチェック処理
    public func checkForUpdates(isUserInitiated: Bool = false) {
        guard !isChecking else {
            logger.info("checkForUpdates: Already checking.")
            return
        }

        isChecking = true
        if isUserInitiated {
            errorMessage = nil
            isUpToDateAlert = false
        }

        let url = brand.updateJsonURL
        logger.info("checkForUpdates: Fetching from \(url.absoluteString) ... (isUserInitiated: \(isUserInitiated))")
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        request.timeoutInterval = 10.0

        metadataSession.dataTaskPublisher(for: request)
            .map { $0.data }
            .decode(type: StudioUpdateMetadata.self, decoder: JSONDecoder())
            .receive(on: DispatchQueue.main)
            .sink(receiveCompletion: { completionStatus in
                self.isChecking = false
                switch completionStatus {
                case .finished:
                    self.logger.info("checkForUpdates: Successfully finished fetching.")
                case .failure(let error):
                    let errorDesc = error.localizedDescription
                    if isUserInitiated {
                        self.errorMessage = errorDesc
                    }
                    self.logger.error("Error checking updates: \(errorDesc)")
                }
            }, receiveValue: { metadata in
                self.logger.info("checkForUpdates: Received metadata. latestVersion=\(metadata.latestVersion)")
                self.validateVersion(metadata: metadata, isUserInitiated: isUserInitiated)
            })
            .store(in: &cancellables)
    }

    internal func validateVersion(
        metadata: StudioUpdateMetadata,
        isUserInitiated: Bool,
        currentOSVersion: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion
    ) {
        let current = currentVersion
        let latest = metadata.latestVersion
        let skippedVersion = UserDefaults.standard.string(forKey: brand.skippedVersionDefaultsKey) ?? ""

        logger.info("validateVersion:")
        logger.info("  - currentVersion (Bundle.main): \(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "nil")")
        logger.info("  - currentVersion (Fallback used): \(current)")
        logger.info("  - latestVersion (Server): \(latest)")
        logger.info("  - minimumMacOSVersion (Server): \(metadata.minimumMacOSVersion ?? "nil")")
        logger.info("  - skippedVersion (UserDefaults): \(skippedVersion)")

        // OS バージョン要件チェック（未指定 nil は後方互換通過、非対応・不正文字列は安全側で更新通知を抑止）
        guard Self.isMacOSVersionCompatible(
            minimumMacOSVersion: metadata.minimumMacOSVersion,
            currentOSVersion: currentOSVersion
        ) else {
            logger.info("validateVersion: Suppressed because current macOS does not satisfy minimum_macos_version.")
            self.latestMetadata = nil
            self.updateAvailable = false
            if isUserInitiated {
                self.isUpToDateAlert = true
            }
            return
        }

        self.latestMetadata = metadata

        // 自動チェック時のみスキップ判定を適用（手動チェック時はスキップをバイパスして通知）
        if !isUserInitiated && latest == skippedVersion {
            logger.info("validateVersion: Ignored because version is skipped.")
            self.updateAvailable = false
            return
        }

        if Self.compareVersions(latest, current) == .orderedDescending {
            logger.info("validateVersion: Update is available!")
            self.updateAvailable = true
        } else {
            logger.info("validateVersion: No update needed (current >= latest).")
            self.updateAvailable = false
            if isUserInitiated {
                self.isUpToDateAlert = true
            }
        }
    }

    /// OS バージョン文字列（例: `"27"`, `"27.0"`, `"27.2.1"`）を厳密に数値タプル `(major, minor, patch)` へ正規化する。
    /// 省略された minor / patch は `0` 補完し、空文字・負数・非 ASCII 数字・不正セグメント・4 セグメント超は `nil` を返す。
    public static func parseStrictOSVersionTuple(_ raw: String) -> (major: Int, minor: Int, patch: Int)? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let parts = trimmed.split(separator: ".", omittingEmptySubsequences: false)
        guard (1...3).contains(parts.count) else { return nil }

        var nums: [Int] = []
        nums.reserveCapacity(3)
        for part in parts {
            guard !part.isEmpty,
                  part.allSatisfy({ $0.isASCII && $0.isNumber }),
                  let value = Int(part),
                  value >= 0 else {
                return nil
            }
            nums.append(value)
        }
        while nums.count < 3 {
            nums.append(0)
        }
        return (nums[0], nums[1], nums[2])
    }

    /// 現在の macOS バージョンが `minimum_macos_version` 要件を満たすか数値タプル比較で判定する。
    /// - `nil`（未指定）: 後方互換として制約なし（`true`）
    /// - 不正文字列（空文字・負数・非数値等）: 安全側（更新通知抑止：`false`）
    public static func isMacOSVersionCompatible(
        minimumMacOSVersion: String?,
        currentOSVersion: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion
    ) -> Bool {
        guard let rawMinimum = minimumMacOSVersion else {
            return true
        }
        guard let required = parseStrictOSVersionTuple(rawMinimum) else {
            return false
        }
        let current = (
            currentOSVersion.majorVersion,
            currentOSVersion.minorVersion,
            currentOSVersion.patchVersion
        )
        return current >= required
    }

    /// Semver（例: "0.2.0", "v0.10.1"）を数値比較する
    public static func compareVersions(_ v1: String, _ v2: String) -> ComparisonResult {
        let clean1 = v1.trimmingCharacters(in: CharacterSet(charactersIn: "vV "))
            .split(separator: "-").first.map(String.init) ?? v1
        let clean2 = v2.trimmingCharacters(in: CharacterSet(charactersIn: "vV "))
            .split(separator: "-").first.map(String.init) ?? v2

        let parts1 = clean1.split(separator: ".").compactMap { Int($0) }
        let parts2 = clean2.split(separator: ".").compactMap { Int($0) }
        let maxLength = max(parts1.count, parts2.count)

        for i in 0..<maxLength {
            let p1 = i < parts1.count ? parts1[i] : 0
            let p2 = i < parts2.count ? parts2[i] : 0
            if p1 > p2 { return .orderedDescending }
            if p1 < p2 { return .orderedAscending }
        }
        return .orderedSame
    }

    /// 特定のバージョンを無視（スキップ）するように永続化保存する
    public func skipVersion(_ version: String) {
        UserDefaults.standard.set(version, forKey: brand.skippedVersionDefaultsKey)
        self.updateAvailable = false
    }

    // MARK: - アプリ内ダウンロード機能

    /// アプリ内で DMG インストーラの直接ダウンロードを開始する
    public func startDownload() {
        guard !isDownloading else { return }
        guard let urlStr = latestMetadata?.downloadUrl, let url = URL(string: urlStr) else {
            logger.error("startDownload: Invalid download URL.")
            errorMessage = "Invalid download URL"
            return
        }

        isDownloading = true
        isDownloadReady = false
        downloadProgress = 0.0
        downloadBytesString = ""
        downloadStatusText = studioLocalized("update_downloading")
        errorMessage = nil

        let config = URLSessionConfiguration.default
        let session = URLSession(configuration: config, delegate: self, delegateQueue: OperationQueue.main)
        self.downloadSession = session

        let task = session.downloadTask(with: url)
        self.downloadTask = task
        task.resume()
        logger.info("startDownload: Started downloading from \(urlStr)")
    }

    /// ダウンロード処理をキャンセルする
    public func cancelDownload() {
        logger.info("cancelDownload: User cancelled download.")
        downloadTask?.cancel()
        downloadTask = nil
        downloadSession?.invalidateAndCancel()
        downloadSession = nil
        isDownloading = false
        isDownloadReady = false
        downloadProgress = 0.0
        downloadBytesString = ""
        downloadStatusText = ""
    }

    /// インストーラ（DMG）による上書き更新を可能にするため、アプリを安全かつ確実に終了する
    public func quitApp() {
        logger.info("quitApp: Terminating application to allow installer overwrite.")
        NotificationCenter.default.post(name: NSApplication.willTerminateNotification, object: nil)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
            NSApp.terminate(nil)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                exit(0)
            }
        }
    }

    // MARK: - URLSessionDownloadDelegate

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        DispatchQueue.main.async {
            if totalBytesExpectedToWrite > 0 {
                self.downloadProgress = min(1.0, max(0.0, Double(totalBytesWritten) / Double(totalBytesExpectedToWrite)))
                let writtenMB = Double(totalBytesWritten) / (1024.0 * 1024.0)
                let totalMB = Double(totalBytesExpectedToWrite) / (1024.0 * 1024.0)
                self.downloadBytesString = String(format: "%.1f MB / %.1f MB", writtenMB, totalMB)
            } else {
                let writtenMB = Double(totalBytesWritten) / (1024.0 * 1024.0)
                self.downloadBytesString = String(format: "%.1f MB", writtenMB)
            }
        }
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        logger.info("didFinishDownloadingTo: Temporary download file at \(location.path)")

        guard let downloadsDir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first else {
            DispatchQueue.main.async {
                self.isDownloading = false
                self.isDownloadReady = false
                self.errorMessage = "Could not locate Downloads directory."
            }
            return
        }

        let fileName = downloadTask.originalRequest?.url?.lastPathComponent ?? brand.defaultDMGFileName
        let destinationURL = downloadsDir.appendingPathComponent(fileName)

        do {
            if FileManager.default.fileExists(atPath: destinationURL.path) {
                try FileManager.default.removeItem(at: destinationURL)
            }
            try FileManager.default.moveItem(at: location, to: destinationURL)
            logger.info("Moved downloaded file to: \(destinationURL.path)")
        } catch {
            logger.error("Failed to move downloaded file: \(error.localizedDescription)")
            DispatchQueue.main.async {
                self.isDownloading = false
                self.isDownloadReady = false
                self.errorMessage = error.localizedDescription
            }
            return
        }

        DispatchQueue.main.async {
            self.isDownloading = false
            self.isDownloadReady = true
            self.downloadProgress = 1.0
            self.downloadStatusText = studioLocalized("update_ready_title")
            self.logger.info("Opening downloaded DMG: \(destinationURL.path)")
            NSWorkspace.shared.open(destinationURL)
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error = error {
            let nsError = error as NSError
            if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
                return
            }
            logger.error("urlSession didCompleteWithError: \(error.localizedDescription)")
            DispatchQueue.main.async {
                self.isDownloading = false
                self.isDownloadReady = false
                self.errorMessage = error.localizedDescription
            }
        }
    }
}

// MARK: - Shared Update Notification Sheet

/// アップデート情報を表示する共通シート UI（パレスチナ国旗グラデーション＆ダークテーマ）
public struct StudioUpdateNotificationSheet: View {
    @ObservedObject var manager: StudioUpdateManager
    @Environment(\.dismiss) private var dismiss
    @State private var isHoveringInstall = false
    @State private var isHoveringLater = false
    @State private var isHoveringSkip = false
    @State private var isHoveringQuit = false
    @State private var isHoveringClose = false

    public init(manager: StudioUpdateManager = .shared) {
        self.manager = manager
    }

    public var body: some View {
        VStack(spacing: 16) {
            // ヘッダー部：グラデーション＆アイコン
            VStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(LinearGradient(
                            colors: [.palestineGreen, manager.isDownloadReady ? Color.palestineGreen : .palestineRed],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ))
                        .frame(width: 72, height: 72)
                        .blur(radius: 6)
                        .opacity(0.8)

                    Circle()
                        .fill(Color(red: 0.1, green: 0.1, blue: 0.12))
                        .frame(width: 68, height: 68)

                    Image(systemName: manager.isDownloadReady ? "checkmark.circle.fill" : "arrow.up.circle.fill")
                        .font(.system(size: 40))
                        .foregroundStyle(LinearGradient(
                            colors: [
                                .palestineGreen,
                                manager.isDownloadReady
                                    ? Color(red: 0.3, green: 0.9, blue: 0.5)
                                    : Color(red: 0.9, green: 0.2, blue: 0.3)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        ))
                }
                .padding(.top, 8)

                Text(manager.isDownloadReady ? studioLocalized("update_ready_title") : studioLocalized("update_available_title"))
                    .font(.system(.title2, design: .rounded))
                    .fontWeight(.bold)
                    .foregroundColor(.white)

                if let meta = manager.latestMetadata {
                    Text("Version \(meta.latestVersion) (\(meta.releaseDate))")
                        .font(.system(.subheadline, design: .rounded))
                        .foregroundColor(.secondary)
                        .fontWeight(.medium)
                }
            }

            Divider()
                .background(Color.white.opacity(0.12))

            if manager.isDownloadReady {
                VStack(spacing: 14) {
                    HStack(spacing: 8) {
                        Image(systemName: "arrow.triangle.swap")
                            .foregroundColor(.palestineGreen)
                            .font(.title3)
                        Text(studioLocalized("update_ready_instruction"))
                            .font(.system(.body, design: .rounded))
                            .foregroundColor(.white.opacity(0.9))
                            .lineSpacing(5)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(14)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Color.white.opacity(0.04)))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14)
                            .stroke(Color.palestineGreen.opacity(0.3), lineWidth: 1)
                    )
                }
                .frame(maxHeight: .infinity, alignment: .center)
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Image(systemName: "sparkles")
                            .foregroundColor(.palestineGreen)
                        Text(studioLocalized("update_changelog_header"))
                            .font(.system(.headline, design: .rounded))
                            .foregroundColor(.palestineGreen)
                    }

                    ScrollView {
                        VStack(alignment: .leading, spacing: 8) {
                            let locale = Locale.current.language.languageCode?.identifier ?? "en"
                            let logText = manager.latestMetadata?.changelog[locale]
                                ?? manager.latestMetadata?.changelog["en"]
                                ?? manager.latestMetadata?.changelog["ja"]
                                ?? ""

                            Text(logText)
                                .font(.system(.body, design: .rounded))
                                .foregroundColor(.white.opacity(0.85))
                                .lineSpacing(4)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(12)
                    }
                    .frame(height: 130)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Color.white.opacity(0.04)))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14)
                            .stroke(Color.white.opacity(0.08), lineWidth: 1)
                    )
                }
            }

            Spacer(minLength: 0)

            VStack(spacing: 10) {
                if manager.isDownloadReady {
                    Button(action: {
                        manager.quitApp()
                    }) {
                        HStack {
                            Spacer()
                            Image(systemName: "power.circle.fill")
                                .font(.headline)
                            Text(studioLocalized("update_btn_quit"))
                                .font(.system(.headline, design: .rounded))
                                .fontWeight(.bold)
                            Spacer()
                        }
                        .foregroundColor(.white)
                        .frame(height: 40)
                        .background(
                            RoundedRectangle(cornerRadius: 12)
                                .fill(isHoveringQuit ? Color.palestineGreen.opacity(0.85) : Color.palestineGreen)
                                .shadow(color: Color.palestineGreen.opacity(0.3), radius: isHoveringQuit ? 8 : 4, x: 0, y: 2)
                        )
                        .scaleEffect(isHoveringQuit ? 1.01 : 1.0)
                        .animation(.spring(response: 0.2, dampingFraction: 0.6), value: isHoveringQuit)
                    }
                    .buttonStyle(.plain)
                    .onHover { isHoveringQuit = $0 }

                    Button(action: {
                        dismiss()
                    }) {
                        Text(studioLocalized("update_btn_close"))
                            .font(.system(.subheadline, design: .rounded))
                            .fontWeight(.medium)
                            .foregroundColor(.white.opacity(0.8))
                            .frame(maxWidth: .infinity)
                            .frame(height: 36)
                            .background(
                                RoundedRectangle(cornerRadius: 10)
                                    .fill(isHoveringClose ? Color.white.opacity(0.1) : Color.white.opacity(0.06))
                            )
                    }
                    .buttonStyle(.plain)
                    .onHover { isHoveringClose = $0 }
                } else if manager.isDownloading {
                    VStack(spacing: 8) {
                        HStack {
                            Text(manager.downloadStatusText.isEmpty ? studioLocalized("update_downloading") : manager.downloadStatusText)
                                .font(.system(.subheadline, design: .rounded))
                                .fontWeight(.semibold)
                                .foregroundColor(.white)
                            Spacer()
                            Text("\(Int(manager.downloadProgress * 100))%")
                                .font(.system(.subheadline, design: .monospaced))
                                .fontWeight(.bold)
                                .foregroundColor(.palestineGreen)
                        }

                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                RoundedRectangle(cornerRadius: 6)
                                    .fill(Color.white.opacity(0.12))
                                    .frame(height: 10)
                                RoundedRectangle(cornerRadius: 6)
                                    .fill(LinearGradient(
                                        colors: [.palestineGreen, Color(red: 0.3, green: 0.85, blue: 0.5)],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    ))
                                    .frame(width: max(0, min(geo.size.width * CGFloat(manager.downloadProgress), geo.size.width)), height: 10)
                                    .animation(.linear(duration: 0.1), value: manager.downloadProgress)
                            }
                        }
                        .frame(height: 10)

                        HStack {
                            if !manager.downloadBytesString.isEmpty {
                                Text(manager.downloadBytesString)
                                    .font(.system(.caption, design: .rounded))
                                    .foregroundColor(.white.opacity(0.6))
                            }
                            Spacer()
                            Button(action: {
                                manager.cancelDownload()
                            }) {
                                Text(studioLocalized("update_cancel"))
                                    .font(.system(.caption, design: .rounded))
                                    .fontWeight(.medium)
                                    .foregroundColor(.palestineRed.opacity(0.9))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(12)
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color.white.opacity(0.05)))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .stroke(Color.white.opacity(0.08), lineWidth: 1)
                    )
                } else {
                    Button(action: {
                        manager.startDownload()
                    }) {
                        HStack {
                            Spacer()
                            Image(systemName: "arrow.down.to.line.circle.fill")
                                .font(.headline)
                            Text(studioLocalized("update_btn_install"))
                                .font(.system(.headline, design: .rounded))
                                .fontWeight(.bold)
                            Spacer()
                        }
                        .foregroundColor(.white)
                        .frame(height: 40)
                        .background(
                            RoundedRectangle(cornerRadius: 12)
                                .fill(isHoveringInstall ? Color.palestineGreen.opacity(0.85) : Color.palestineGreen)
                                .shadow(color: Color.palestineGreen.opacity(0.3), radius: isHoveringInstall ? 8 : 4, x: 0, y: 2)
                        )
                        .scaleEffect(isHoveringInstall ? 1.01 : 1.0)
                        .animation(.spring(response: 0.2, dampingFraction: 0.6), value: isHoveringInstall)
                    }
                    .buttonStyle(.plain)
                    .onHover { isHoveringInstall = $0 }

                    if let err = manager.errorMessage {
                        Text(err)
                            .font(.system(.caption, design: .rounded))
                            .foregroundColor(.palestineRed)
                            .lineLimit(2)
                    }

                    HStack(spacing: 12) {
                        Button(action: {
                            dismiss()
                        }) {
                            Text(studioLocalized("update_btn_later"))
                                .font(.system(.subheadline, design: .rounded))
                                .fontWeight(.medium)
                                .foregroundColor(.white.opacity(0.8))
                                .frame(maxWidth: .infinity)
                                .frame(height: 36)
                                .background(
                                    RoundedRectangle(cornerRadius: 10)
                                        .fill(isHoveringLater ? Color.white.opacity(0.1) : Color.white.opacity(0.06))
                                )
                        }
                        .buttonStyle(.plain)
                        .onHover { isHoveringLater = $0 }

                        Button(action: {
                            if let meta = manager.latestMetadata {
                                manager.skipVersion(meta.latestVersion)
                            }
                            dismiss()
                        }) {
                            Text(studioLocalized("update_btn_skip"))
                                .font(.system(.subheadline, design: .rounded))
                                .fontWeight(.medium)
                                .foregroundColor(.palestineRed.opacity(isHoveringSkip ? 1.0 : 0.8))
                                .frame(maxWidth: .infinity)
                                .frame(height: 36)
                                .background(
                                    RoundedRectangle(cornerRadius: 10)
                                        .fill(isHoveringSkip ? Color.palestineRed.opacity(0.12) : Color.white.opacity(0.06))
                                )
                        }
                        .buttonStyle(.plain)
                        .onHover { isHoveringSkip = $0 }
                    }
                }
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 20)
        .frame(width: 440, height: 500)
        .background(Color(red: 0.08, green: 0.08, blue: 0.10))
    }
}

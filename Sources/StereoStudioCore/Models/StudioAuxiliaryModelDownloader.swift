import Combine
import CryptoKit
import Foundation

private struct AuxHFFileEntry: Codable {
    let path: String
    let type: String
    let size: Int64?

    var fileSize: Int64 { size ?? 0 }
}

/// 補助 AI モデルダウンロード・検証エラー
public enum StudioAuxiliaryDownloadError: Error, LocalizedError, Equatable {
    case invalidURL
    case httpStatus(Int)
    case sha256Mismatch(expected: String, actual: String)
    case extractionFailed(Int32)
    case bundleNotFoundInArchive

    public var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "無効なダウンロード URL です。"
        case .httpStatus(let code):
            return "サーバーからエラー応答を受信しました (HTTP \(code))。"
        case .sha256Mismatch(let expected, let actual):
            return "SHA-256 検証に失敗しました（破損または改ざんの可能性）。期待値: \(expected.prefix(12))... / 実測値: \(actual.prefix(12))..."
        case .extractionFailed(let code):
            return "アーカイブの展開に失敗しました (ditto exit \(code))。"
        case .bundleNotFoundInArchive:
            return "展開されたアーカイブ内に Core ML パッケージが見つかりませんでした。"
        }
    }
}

/// Stereo Studio 全 5 アプリ共通の補助 AI モデル（DDColor-Large / DDColor-Tiny / LaMa）
/// オンデマンドダウンローダー ＆ 削除マネージャー。
/// - GitHub Releases 等の直接 HTTPS ZIP（SHA-256 検証必須＋`ditto` 展開）
/// - Hugging Face `.mlpackage` ツリー取得（ステージング配置による原子性保証）
/// - 既定保存先: `~/Library/Application Support/StereoStudio/Models/`
public final class StudioAuxiliaryModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate {
    @Published public var isDownloading = false
    @Published public var downloadingModel: StudioAuxiliaryModel? = nil
    @Published public var progress: Double = 0.0
    @Published public var statusMessage: String = ""
    @Published public var errorMessage: String? = nil
    @Published public var downloadPath: String = ""

    public let appFolder: String

    private var totalBytes: Int64 = 0
    private var bytesFromFinishedFiles: Int64 = 0
    private let lock = NSLock()
    private var activeTask: Task<Void, Never>? = nil
    private var activeDownloadTask: URLSessionDownloadTask? = nil
    private var downloadContinuation: CheckedContinuation<(URL, Int), Error>? = nil

    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.default
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    public init(appFolder: String = StudioModelLocator.sharedModelsFolderName) {
        self.appFolder = appFolder
        super.init()
    }

    // MARK: - SHA-256 & Verified Archive Install Helpers (Testable / Deterministic)

    /// ストリーミングでファイルの SHA-256 (小文字 hex) を算出する
    public static func computeSHA256(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            let chunk = handle.readData(ofLength: 1024 * 1024)
            if chunk.isEmpty { return false }
            hasher.update(data: chunk)
            return true
        }) {}
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// ダウンロード済み ZIP を SHA-256 検証したうえで `ditto` 展開し、`destinationRoot/<targetPackageName>` へ原子的に配置する。
    /// 検証失敗または展開失敗時は一時ファイル・ステージングディレクトリを確実に破棄し、共有フォルダを汚染しない。
    public static func installVerifiedZipArchive(
        zipURL: URL,
        expectedSHA256: String,
        targetPackageName: String,
        destinationRoot: URL,
        removeSourceZipOnFinish: Bool = true,
        fileManager: FileManager = .default
    ) throws -> URL {
        defer {
            if removeSourceZipOnFinish {
                try? fileManager.removeItem(at: zipURL)
            }
        }

        let normalizedExpected = expectedSHA256.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let actualSHA = try computeSHA256(of: zipURL).lowercased()
        guard actualSHA == normalizedExpected else {
            throw StudioAuxiliaryDownloadError.sha256Mismatch(expected: normalizedExpected, actual: actualSHA)
        }

        let tempExtractDir = fileManager.temporaryDirectory
            .appendingPathComponent("StereoAuxExtract_\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: tempExtractDir, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: tempExtractDir) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-x", "-k", zipURL.path, tempExtractDir.path]
        try proc.run()
        proc.waitUntilExit()

        guard proc.terminationStatus == 0 else {
            throw StudioAuxiliaryDownloadError.extractionFailed(proc.terminationStatus)
        }

        guard let extractedBundle = findFirstMLBundle(in: tempExtractDir, fileManager: fileManager) else {
            throw StudioAuxiliaryDownloadError.bundleNotFoundInArchive
        }

        try fileManager.createDirectory(at: destinationRoot, withIntermediateDirectories: true)
        let finalDestURL = destinationRoot.appendingPathComponent(targetPackageName, isDirectory: true)
        let stagingDestURL = destinationRoot.appendingPathComponent(".\(targetPackageName).staging_\(UUID().uuidString)", isDirectory: true)
        if fileManager.fileExists(atPath: stagingDestURL.path) {
            try? fileManager.removeItem(at: stagingDestURL)
        }
        try fileManager.moveItem(at: extractedBundle, to: stagingDestURL)

        if fileManager.fileExists(atPath: finalDestURL.path) {
            try? fileManager.removeItem(at: finalDestURL)
        }
        try fileManager.moveItem(at: stagingDestURL, to: finalDestURL)
        return finalDestURL
    }

    // MARK: - Public Download / Cancel / Delete API

    /// 指定した補助 AI モデルを共通保存先 (`~/Library/Application Support/StereoStudio/Models/`) へダウンロードする
    public func downloadModel(_ model: StudioAuxiliaryModel, completion: @escaping (String) -> Void) {
        guard !isDownloading else { return }

        isDownloading = true
        downloadingModel = model
        progress = 0.0
        bytesFromFinishedFiles = 0
        errorMessage = nil

        let targetRoot = StudioModelLocator.sharedModelsDirectory(subpath: "Models", createIfMissing: true)
        let targetPackageURL = targetRoot.appendingPathComponent(model.primaryPackageName, isDirectory: true)
        self.downloadPath = targetPackageURL.path
        self.statusMessage = "\(model.shortLabel): 準備中..."

        activeTask = Task { [weak self] in
            await self?.runDownload(model: model, targetRoot: targetRoot, completion: completion)
        }
    }

    /// 実行中のダウンロードをキャンセルして一時データをクリーンアップする
    public func cancelDownload() {
        lock.lock()
        activeTask?.cancel()
        activeTask = nil
        let taskToCancel = activeDownloadTask
        activeDownloadTask = nil
        let cont = downloadContinuation
        downloadContinuation = nil
        lock.unlock()

        taskToCancel?.cancel()
        cont?.resume(throwing: CancellationError())

        DispatchQueue.main.async {
            self.isDownloading = false
            self.downloadingModel = nil
            self.progress = 0.0
            self.statusMessage = ""
            self.errorMessage = nil
        }
    }

    /// 導入済みの補助 AI モデルを共有フォルダ等から 1 クリック削除する
    @discardableResult
    public func deleteModel(_ model: StudioAuxiliaryModel) throws -> [URL] {
        let removed = try model.removeInstalledModels(preferredAppFolder: appFolder)
        DispatchQueue.main.async {
            self.errorMessage = nil
            self.objectWillChange.send()
        }
        return removed
    }

    // MARK: - Internal Download Implementations

    private func runDownload(
        model: StudioAuxiliaryModel,
        targetRoot: URL,
        completion: @escaping (String) -> Void
    ) async {
        switch model.downloadSource {
        case .directZip(let url, let expectedSHA256, let expectedBytes):
            await downloadDirectZip(
                model: model,
                url: url,
                expectedSHA256: expectedSHA256,
                expectedBytes: expectedBytes,
                targetRoot: targetRoot,
                completion: completion
            )
        case .huggingFacePackage(let repoId, let remotePrefix, let fallbackFiles, let expectedBytes):
            await downloadHuggingFacePackage(
                model: model,
                repoId: repoId,
                remoteBundlePrefix: remotePrefix,
                fallbackRelativeFiles: fallbackFiles,
                expectedBytes: expectedBytes,
                targetRoot: targetRoot,
                completion: completion
            )
        }
    }

    private func downloadDirectZip(
        model: StudioAuxiliaryModel,
        url: URL,
        expectedSHA256: String,
        expectedBytes: Int64,
        targetRoot: URL,
        completion: @escaping (String) -> Void
    ) async {
        await MainActor.run {
            self.totalBytes = max(1, expectedBytes)
            self.bytesFromFinishedFiles = 0
            self.statusMessage = "\(model.shortLabel) をダウンロード中..."
        }

        var downloadedTempURL: URL? = nil
        do {
            let (tempZipURL, statusCode) = try await startDownload(from: url)
            downloadedTempURL = tempZipURL
            if Task.isCancelled {
                try? FileManager.default.removeItem(at: tempZipURL)
                return
            }
            guard (200...299).contains(statusCode) else {
                try? FileManager.default.removeItem(at: tempZipURL)
                throw StudioAuxiliaryDownloadError.httpStatus(statusCode)
            }

            await MainActor.run {
                self.statusMessage = "\(model.shortLabel): SHA-256 検証 ＆ 展開中..."
                self.progress = 0.96
            }

            let finalDestURL = try Self.installVerifiedZipArchive(
                zipURL: tempZipURL,
                expectedSHA256: expectedSHA256,
                targetPackageName: model.primaryPackageName,
                destinationRoot: targetRoot,
                removeSourceZipOnFinish: true
            )
            downloadedTempURL = nil

            await MainActor.run {
                self.downloadPath = finalDestURL.path
                self.isDownloading = false
                self.downloadingModel = nil
                self.progress = 1.0
                self.statusMessage = "ダウンロード完了"
                self.objectWillChange.send()
                completion(finalDestURL.path)
            }
        } catch is CancellationError {
            if let tmp = downloadedTempURL { try? FileManager.default.removeItem(at: tmp) }
            return
        } catch {
            if let tmp = downloadedTempURL { try? FileManager.default.removeItem(at: tmp) }
            if Task.isCancelled { return }
            await MainActor.run {
                self.handleError("取得失敗: \(error.localizedDescription)")
            }
        }
    }

    private func downloadHuggingFacePackage(
        model: StudioAuxiliaryModel,
        repoId: String,
        remoteBundlePrefix: String,
        fallbackRelativeFiles: [String],
        expectedBytes: Int64,
        targetRoot: URL,
        completion: @escaping (String) -> Void
    ) async {
        await MainActor.run {
            self.statusMessage = "\(model.shortLabel): ファイル一覧を取得中 (\(repoId))..."
        }

        // HF Tree API から正確なファイル一覧とサイズを取得（失敗時はフォールバック相対パス一覧を使用）
        var filesToDownload: [(remotePath: String, relativeInBundle: String, size: Int64)] = []
        if let treeURL = URL(string: "https://huggingface.co/api/models/\(repoId)/tree/main?recursive=true") {
            if let (data, response) = try? await URLSession.shared.data(from: treeURL),
               let http = response as? HTTPURLResponse,
               (200...299).contains(http.statusCode),
               let entries = try? JSONDecoder().decode([AuxHFFileEntry].self, from: data) {
                let prefixWithSlash = remoteBundlePrefix + "/"
                let matched = entries.filter { $0.type == "file" && $0.path.hasPrefix(prefixWithSlash) }
                filesToDownload = matched.map { entry in
                    (entry.path, String(entry.path.dropFirst(prefixWithSlash.count)), entry.fileSize)
                }
            }
        }

        if Task.isCancelled { return }

        if filesToDownload.isEmpty {
            let perFileEst = max(1, expectedBytes / Int64(max(1, fallbackRelativeFiles.count)))
            filesToDownload = fallbackRelativeFiles.map { rel in
                ("\(remoteBundlePrefix)/\(rel)", rel, perFileEst)
            }
        }

        let total = max(1, filesToDownload.reduce(0) { $0 + $1.size })
        await MainActor.run {
            self.totalBytes = total
            self.bytesFromFinishedFiles = 0
            self.statusMessage = "\(model.shortLabel): モデルファイルをダウンロード中..."
        }

        try? FileManager.default.createDirectory(at: targetRoot, withIntermediateDirectories: true)
        let stagingPackageURL = targetRoot.appendingPathComponent(".\(model.primaryPackageName).downloading_\(UUID().uuidString)", isDirectory: true)
        let finalDestURL = targetRoot.appendingPathComponent(model.primaryPackageName, isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: stagingPackageURL, withIntermediateDirectories: true)

            for file in filesToDownload {
                if Task.isCancelled {
                    try? FileManager.default.removeItem(at: stagingPackageURL)
                    return
                }
                await MainActor.run {
                    self.statusMessage = "\(model.shortLabel): \(URL(fileURLWithPath: file.relativeInBundle).lastPathComponent)"
                }

                let encodedPath = file.remotePath
                    .split(separator: "/")
                    .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
                    .joined(separator: "/")
                guard let url = URL(string: "https://huggingface.co/\(repoId)/resolve/main/\(encodedPath)") else {
                    throw StudioAuxiliaryDownloadError.invalidURL
                }

                let (tempURL, statusCode) = try await startDownload(from: url)
                if Task.isCancelled {
                    try? FileManager.default.removeItem(at: tempURL)
                    try? FileManager.default.removeItem(at: stagingPackageURL)
                    return
                }
                guard (200...299).contains(statusCode) else {
                    try? FileManager.default.removeItem(at: tempURL)
                    throw StudioAuxiliaryDownloadError.httpStatus(statusCode)
                }

                let localFileURL = stagingPackageURL.appendingPathComponent(file.relativeInBundle)
                try FileManager.default.createDirectory(at: localFileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                if FileManager.default.fileExists(atPath: localFileURL.path) {
                    try FileManager.default.removeItem(at: localFileURL)
                }
                try FileManager.default.moveItem(at: tempURL, to: localFileURL)

                await MainActor.run {
                    self.bytesFromFinishedFiles += file.size
                    self.progress = min(0.99, Double(self.bytesFromFinishedFiles) / Double(self.totalBytes))
                }
            }

            if FileManager.default.fileExists(atPath: finalDestURL.path) {
                try? FileManager.default.removeItem(at: finalDestURL)
            }
            try FileManager.default.moveItem(at: stagingPackageURL, to: finalDestURL)

            await MainActor.run {
                self.downloadPath = finalDestURL.path
                self.isDownloading = false
                self.downloadingModel = nil
                self.progress = 1.0
                self.statusMessage = "ダウンロード完了"
                self.objectWillChange.send()
                completion(finalDestURL.path)
            }
        } catch is CancellationError {
            try? FileManager.default.removeItem(at: stagingPackageURL)
            return
        } catch {
            try? FileManager.default.removeItem(at: stagingPackageURL)
            if Task.isCancelled { return }
            await MainActor.run {
                self.handleError("ダウンロード失敗: \(error.localizedDescription)")
            }
        }
    }

    private func startDownload(from url: URL) async throws -> (URL, Int) {
        try await withCheckedThrowingContinuation { continuation in
            let task = session.downloadTask(with: url)
            lock.lock()
            self.downloadContinuation = continuation
            self.activeDownloadTask = task
            lock.unlock()
            task.resume()
        }
    }

    private func handleError(_ message: String) {
        isDownloading = false
        downloadingModel = nil
        errorMessage = message
        statusMessage = ""
        print("StudioAuxiliaryModelDownloader Error: \(message)")
    }

    private static func findFirstMLBundle(in rootURL: URL, fileManager: FileManager = .default) -> URL? {
        guard let enumerator = fileManager.enumerator(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }

        for case let url as URL in enumerator {
            let ext = url.pathExtension.lowercased()
            if ext == "mlpackage" || ext == "mlmodelc" {
                return url
            }
        }
        return nil
    }

    // MARK: - URLSessionDownloadDelegate

    public func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        let statusCode = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let copyResult: Result<(URL, Int), Error>
        do {
            try FileManager.default.copyItem(at: location, to: destination)
            copyResult = .success((destination, statusCode))
        } catch {
            copyResult = .failure(error)
        }

        lock.lock()
        let cont = downloadContinuation
        downloadContinuation = nil
        activeDownloadTask = nil
        lock.unlock()

        switch copyResult {
        case .success(let pair):
            cont?.resume(returning: pair)
        case .failure(let err):
            cont?.resume(throwing: err)
        }
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        DispatchQueue.main.async {
            if self.bytesFromFinishedFiles == 0 && totalBytesExpectedToWrite > 0 {
                self.totalBytes = totalBytesExpectedToWrite
            }
            let currentTotalWritten = self.bytesFromFinishedFiles + totalBytesWritten
            self.progress = min(0.99, Double(currentTotalWritten) / Double(max(1, self.totalBytes)))
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error = error {
            lock.lock()
            let cont = downloadContinuation
            downloadContinuation = nil
            activeDownloadTask = nil
            lock.unlock()
            cont?.resume(throwing: error)
        }
    }
}

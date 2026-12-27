import Combine
import CryptoKit
import Foundation

/// オンデマンド言語 AI モデルダウンロード・検証エラー
public enum StudioLanguageModelDownloadError: Error, LocalizedError, Equatable, Sendable {
    case invalidURL
    case insufficientDiskSpace(requiredBytes: Int64, availableBytes: Int64)
    case httpStatus(Int)
    case sha256Mismatch(expected: String, actual: String)
    case fileMoveFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "無効なダウンロード URL です。"
        case .insufficientDiskSpace(let req, let avail):
            let reqGB = String(format: "%.1f", Double(req) / 1_073_741_824.0)
            let availGB = String(format: "%.1f", Double(avail) / 1_073_741_824.0)
            return "ディスク空き容量が不足しています（必要: \(reqGB) GB 以上 / 空き: \(availGB) GB）。"
        case .httpStatus(let code):
            return "サーバーからエラー応答を受信しました (HTTP \(code))。"
        case .sha256Mismatch(let expected, let actual):
            return "SHA-256 検証に失敗しました（破損または改ざんの可能性）。期待値: \(expected.prefix(12))... / 実測値: \(actual.prefix(12))..."
        case .fileMoveFailed(let reason):
            return "モデルファイルの配置に失敗しました: \(reason)"
        case .cancelled:
            return "ダウンロードがキャンセルされました。"
        }
    }
}

/// 大容量オンデマンド言語 AI モデル（~3.20 GB）用ダウンローダー。
/// - 事前空きディスク容量チェック（最低 6 GB）
/// - `resumeData` による中断・再開対応
/// - 完了時は `copyItem` を使わず同一ボリュームへの `moveItem`（ゼロコピー）で配置
/// - ストリーミング SHA-256 検証による原子性保証
public final class StudioLanguageModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate {
    @Published public var isDownloading = false
    @Published public var isPaused = false
    @Published public var downloadingModel: StudioLanguageModel? = nil
    @Published public var progress: Double = 0.0
    @Published public var downloadedBytes: Int64 = 0
    @Published public var totalBytes: Int64 = 0
    @Published public var bytesPerSecond: Double = 0.0
    @Published public var statusMessage: String = ""
    @Published public var errorMessage: String? = nil

    public let appFolder: String
    private let overrideAppSupportBaseURL: URL?

    private let lock = NSLock()
    private var activeTask: Task<Void, Never>? = nil
    private var activeDownloadTask: URLSessionDownloadTask? = nil
    private var downloadContinuation: CheckedContinuation<(URL, Int), Error>? = nil
    private var resumeDataStorage: Data? = nil
    private var pendingStagingURL: URL? = nil
    private var lastProgressDispatchTime: CFAbsoluteTime = 0
    private var lastSpeedSampleTime: CFAbsoluteTime = 0
    private var lastSpeedSampleBytes: Int64 = 0
    private var smoothedBytesPerSecond: Double = 0.0
    private static let progressDispatchMinInterval: CFAbsoluteTime = 0.20

    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    public init(
        appFolder: String = StudioModelLocator.sharedModelsFolderName,
        overrideAppSupportBaseURL: URL? = nil
    ) {
        self.appFolder = appFolder
        self.overrideAppSupportBaseURL = overrideAppSupportBaseURL
        super.init()
    }

    // MARK: - Deterministic Helpers (Testable)

    /// 指定ディレクトリ配下の利用可能空き容量（重要用途向け）を検証する
    public static func checkAvailableDiskSpace(
        at directoryURL: URL,
        requiredBytes: Int64,
        availableBytesOverride: Int64? = nil,
        fileManager: FileManager = .default
    ) throws -> Int64 {
        let available: Int64
        if let override = availableBytesOverride {
            available = override
        } else {
            try? fileManager.createDirectory(at: directoryURL, withIntermediateDirectories: true)
            let values = try directoryURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
            if let important = values.volumeAvailableCapacityForImportantUsage {
                available = important
            } else if let standard = values.volumeAvailableCapacity {
                available = Int64(standard)
            } else {
                available = 0
            }
        }
        guard available >= requiredBytes else {
            throw StudioLanguageModelDownloadError.insufficientDiskSpace(
                requiredBytes: requiredBytes,
                availableBytes: available
            )
        }
        return available
    }

    /// 1 MB チャンク単位でストリーミング SHA-256 (小文字 hex) を算出する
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
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// ステージング済み単一モデルファイルを SHA-256 検証し、`moveItem` で原子的に最終配置する。
    /// 検証失敗時はステージングファイルを確実に削除し、共有フォルダを汚染しない。
    @discardableResult
    public static func verifyAndInstallSingleFile(
        stagedFileURL: URL,
        expectedSHA256: String,
        destinationURL: URL,
        fileManager: FileManager = .default
    ) throws -> URL {
        let normalizedExpected = expectedSHA256.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let actualSHA: String
        do {
            actualSHA = try computeSHA256(of: stagedFileURL).lowercased()
        } catch {
            try? fileManager.removeItem(at: stagedFileURL)
            throw error
        }

        guard actualSHA == normalizedExpected else {
            try? fileManager.removeItem(at: stagedFileURL)
            throw StudioLanguageModelDownloadError.sha256Mismatch(expected: normalizedExpected, actual: actualSHA)
        }

        do {
            try fileManager.createDirectory(at: destinationURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fileManager.fileExists(atPath: destinationURL.path) {
                try fileManager.removeItem(at: destinationURL)
            }
            try fileManager.moveItem(at: stagedFileURL, to: destinationURL)
            return destinationURL
        } catch {
            try? fileManager.removeItem(at: stagedFileURL)
            throw StudioLanguageModelDownloadError.fileMoveFailed(error.localizedDescription)
        }
    }

    // MARK: - Download Lifecycle API

    public func downloadModel(
        _ model: StudioLanguageModel = .gemma4E2BCoreAI32K,
        completion: (@Sendable (Result<URL, Error>) -> Void)? = nil
    ) {
        guard !isDownloading else { return }

        let targetDir = StudioLanguageModel.modelsDirectory(
            createIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )

        do {
            _ = try Self.checkAvailableDiskSpace(at: targetDir, requiredBytes: model.requiredFreeDiskBytes)
        } catch {
            DispatchQueue.main.async {
                self.errorMessage = error.localizedDescription
            }
            completion?(.failure(error))
            return
        }

        isDownloading = true
        isPaused = false
        downloadingModel = model
        progress = 0.0
        downloadedBytes = 0
        totalBytes = model.expectedBytes
        bytesPerSecond = 0.0
        errorMessage = nil
        statusMessage = "\(model.displayName): ダウンロード準備中..."
        lock.withLock {
            lastProgressDispatchTime = 0
            lastSpeedSampleTime = CFAbsoluteTimeGetCurrent()
            lastSpeedSampleBytes = 0
            smoothedBytesPerSecond = 0.0
        }

        activeTask = Task { [weak self] in
            await self?.runDownload(model: model, targetDir: targetDir, resumeData: nil, completion: completion)
        }
    }

    /// 実行中のダウンロードを一時停止し、`resumeData` を保持する
    public func pauseDownload() {
        lock.lock()
        let taskToPause = activeDownloadTask
        activeDownloadTask = nil
        let cont = downloadContinuation
        downloadContinuation = nil
        smoothedBytesPerSecond = 0.0
        lock.unlock()

        guard let taskToPause else { return }
        taskToPause.cancel { [weak self] resumeData in
            guard let self else { return }
            self.lock.lock()
            self.resumeDataStorage = resumeData
            self.lock.unlock()
            cont?.resume(throwing: StudioLanguageModelDownloadError.cancelled)
            DispatchQueue.main.async {
                self.isDownloading = false
                self.isPaused = (resumeData != nil)
                self.bytesPerSecond = 0.0
                self.statusMessage = resumeData != nil ? "一時停止中（再開可能）" : "停止しました"
            }
        }
    }

    /// 一時停止中のダウンロードを `resumeData` から再開する
    public func resumeDownload(completion: (@Sendable (Result<URL, Error>) -> Void)? = nil) {
        lock.lock()
        let savedResumeData = resumeDataStorage
        resumeDataStorage = nil
        lastProgressDispatchTime = 0
        lastSpeedSampleTime = CFAbsoluteTimeGetCurrent()
        lastSpeedSampleBytes = downloadedBytes
        smoothedBytesPerSecond = 0.0
        lock.unlock()

        guard !isDownloading, let model = downloadingModel else { return }
        let targetDir = StudioLanguageModel.modelsDirectory(
            createIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )

        isDownloading = true
        isPaused = false
        bytesPerSecond = 0.0
        errorMessage = nil
        statusMessage = "\(model.displayName): ダウンロードを再開中..."

        activeTask = Task { [weak self] in
            await self?.runDownload(model: model, targetDir: targetDir, resumeData: savedResumeData, completion: completion)
        }
    }

    public func cancelDownload() {
        lock.lock()
        activeTask?.cancel()
        activeTask = nil
        let taskToCancel = activeDownloadTask
        activeDownloadTask = nil
        let cont = downloadContinuation
        downloadContinuation = nil
        resumeDataStorage = nil
        let staging = pendingStagingURL
        pendingStagingURL = nil
        lastProgressDispatchTime = 0
        lastSpeedSampleTime = 0
        lastSpeedSampleBytes = 0
        smoothedBytesPerSecond = 0.0
        lock.unlock()

        taskToCancel?.cancel()
        cont?.resume(throwing: StudioLanguageModelDownloadError.cancelled)
        if let staging { try? FileManager.default.removeItem(at: staging) }

        DispatchQueue.main.async {
            self.isDownloading = false
            self.isPaused = false
            self.downloadingModel = nil
            self.progress = 0.0
            self.downloadedBytes = 0
            self.bytesPerSecond = 0.0
            self.statusMessage = ""
            self.errorMessage = nil
        }
    }

    @discardableResult
    public func deleteModelAndCache(_ model: StudioLanguageModel = .gemma4E2BCoreAI32K) throws -> [URL] {
        let removed = try model.removeInstalledModelAndCache(
            preferredAppFolder: appFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )
        DispatchQueue.main.async {
            self.errorMessage = nil
            self.objectWillChange.send()
        }
        return removed
    }

    // MARK: - Internal Download Execution

    private func runDownload(
        model: StudioLanguageModel,
        targetDir: URL,
        resumeData: Data?,
        completion: (@Sendable (Result<URL, Error>) -> Void)?
    ) async {
        let stagingURL = targetDir.appendingPathComponent(".\(model.primaryFileName).staging_\(UUID().uuidString)", isDirectory: false)
        lock.withLock {
            pendingStagingURL = stagingURL
        }

        await MainActor.run {
            self.statusMessage = "\(model.displayName): ダウンロード中..."
        }

        do {
            let (movedStagingURL, statusCode) = try await startDownload(url: model.downloadURL, resumeData: resumeData)
            if Task.isCancelled {
                try? FileManager.default.removeItem(at: movedStagingURL)
                return
            }
            guard (200...299).contains(statusCode) else {
                try? FileManager.default.removeItem(at: movedStagingURL)
                throw StudioLanguageModelDownloadError.httpStatus(statusCode)
            }

            await MainActor.run {
                self.bytesPerSecond = 0.0
                self.downloadedBytes = self.totalBytes
                self.statusMessage = "\(model.displayName): SHA-256 検証中..."
                self.progress = 0.97
            }

            let destinationURL = targetDir.appendingPathComponent(model.primaryFileName, isDirectory: false)
            let installedURL = try Self.verifyAndInstallSingleFile(
                stagedFileURL: movedStagingURL,
                expectedSHA256: model.expectedSHA256,
                destinationURL: destinationURL
            )

            // キャッシュディレクトリを事前作成し Time Machine 除外属性を付与
            _ = model.cacheDirectoryURL(
                createIfMissing: true,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )

            lock.withLock {
                pendingStagingURL = nil
            }

            await MainActor.run {
                self.isDownloading = false
                self.isPaused = false
                self.downloadingModel = nil
                self.bytesPerSecond = 0.0
                self.progress = 1.0
                self.statusMessage = "ダウンロード完了"
                self.objectWillChange.send()
            }
            completion?(.success(installedURL))
        } catch StudioLanguageModelDownloadError.cancelled {
            return
        } catch is CancellationError {
            return
        } catch {
            let stagingToRemove: URL? = lock.withLock {
                let s = pendingStagingURL
                pendingStagingURL = nil
                return s
            }
            if let stagingToRemove {
                try? FileManager.default.removeItem(at: stagingToRemove)
            }
            await MainActor.run {
                self.isDownloading = false
                self.isPaused = false
                self.downloadingModel = nil
                self.bytesPerSecond = 0.0
                self.errorMessage = error.localizedDescription
                self.statusMessage = ""
            }
            completion?(.failure(error))
        }
    }

    private func startDownload(url: URL, resumeData: Data?) async throws -> (URL, Int) {
        try await withCheckedThrowingContinuation { continuation in
            let task: URLSessionDownloadTask
            if let resumeData {
                task = session.downloadTask(withResumeData: resumeData)
            } else {
                task = session.downloadTask(with: url)
            }
            lock.lock()
            self.downloadContinuation = continuation
            self.activeDownloadTask = task
            lock.unlock()
            task.resume()
        }
    }

    // MARK: - URLSessionDownloadDelegate

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let statusCode = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200

        lock.lock()
        let staging = pendingStagingURL
        let cont = downloadContinuation
        downloadContinuation = nil
        activeDownloadTask = nil
        lock.unlock()

        guard let staging else {
            cont?.resume(throwing: StudioLanguageModelDownloadError.cancelled)
            return
        }

        // copyItem を使わず同一ボリュームへの moveItem でゼロコピー配置（3.2 GB 複製回避）
        do {
            try FileManager.default.createDirectory(at: staging.deletingLastPathComponent(), withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: staging.path) {
                try FileManager.default.removeItem(at: staging)
            }
            try FileManager.default.moveItem(at: location, to: staging)
            cont?.resume(returning: (staging, statusCode))
        } catch {
            cont?.resume(throwing: StudioLanguageModelDownloadError.fileMoveFailed(error.localizedDescription))
        }
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didResumeAtOffset fileOffset: Int64,
        expectedTotalBytes: Int64
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.withLock {
            lastSpeedSampleTime = now
            lastSpeedSampleBytes = fileOffset
            smoothedBytesPerSecond = 0.0
            lastProgressDispatchTime = now
        }
        DispatchQueue.main.async {
            let expected = expectedTotalBytes > 0 ? expectedTotalBytes : max(1, self.totalBytes)
            self.totalBytes = expected
            self.downloadedBytes = max(self.downloadedBytes, fileOffset)
            self.bytesPerSecond = 0.0
            self.progress = min(0.96, Double(self.downloadedBytes) / Double(expected))
        }
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        var shouldPublish = false
        var currentSpeed: Double = 0.0

        lock.lock()
        let dtSpeed = now - lastSpeedSampleTime
        if dtSpeed >= 0.40 {
            let deltaBytes = max(0, totalBytesWritten - lastSpeedSampleBytes)
            let instant = Double(deltaBytes) / dtSpeed
            if smoothedBytesPerSecond <= 0.0 {
                smoothedBytesPerSecond = instant
            } else {
                smoothedBytesPerSecond = smoothedBytesPerSecond * 0.70 + instant * 0.30
            }
            lastSpeedSampleTime = now
            lastSpeedSampleBytes = totalBytesWritten
        }
        currentSpeed = smoothedBytesPerSecond

        let isNearComplete = (totalBytesExpectedToWrite > 0 && totalBytesWritten >= totalBytesExpectedToWrite)
        if isNearComplete || (now - lastProgressDispatchTime) >= Self.progressDispatchMinInterval {
            lastProgressDispatchTime = now
            shouldPublish = true
        }
        lock.unlock()

        guard shouldPublish else { return }
        DispatchQueue.main.async {
            let expected = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : max(1, self.totalBytes)
            self.totalBytes = expected
            self.downloadedBytes = totalBytesWritten
            self.bytesPerSecond = currentSpeed
            self.progress = min(0.96, Double(totalBytesWritten) / Double(expected))
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        let nsError = error as NSError
        if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
            if let resumeData = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
                lock.lock()
                if resumeDataStorage == nil { resumeDataStorage = resumeData }
                lock.unlock()
            }
            lock.lock()
            let cont = downloadContinuation
            downloadContinuation = nil
            activeDownloadTask = nil
            lock.unlock()
            cont?.resume(throwing: StudioLanguageModelDownloadError.cancelled)
            return
        }

        lock.lock()
        let cont = downloadContinuation
        downloadContinuation = nil
        activeDownloadTask = nil
        lock.unlock()
        cont?.resume(throwing: error)
    }
}

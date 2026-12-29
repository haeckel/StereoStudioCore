import Combine
import Foundation

/// オンデマンド実写ステレオ深度モデル（`StudioStereoDepthModel`）のダウンローダー ＆ ライフサイクル管理。
/// - 事前空きディスク容量チェック（`StudioLanguageModelDownloader.checkAvailableDiskSpace` 再利用）
/// - SHA-256 検証付き ZIP 展開（`StudioAuxiliaryModelDownloader.installVerifiedZipArchive` 再利用）
/// - 展開後のバックグラウンド非同期 ANE プリウォーム（キャンセル可能、未完了でも `.cpuAndGPU` で即利用可能）
/// - 1 クリック削除（オンメモリ解放＋`.mlpackage`＋`Cache/CoreML/*.mlmodelc`＋マーカー全削除）
public final class StudioStereoDepthModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate {
    @Published public var isDownloading: Bool = false
    @Published public var isPrewarmingANE: Bool = false
    @Published public var downloadingModel: StudioStereoDepthModel? = nil
    @Published public var progress: Double = 0.0
    @Published public var statusMessage: String = ""
    @Published public var errorMessage: String? = nil
    @Published public var downloadPath: String = ""

    public let appFolder: String
    private let overrideAppSupportBaseURL: URL?

    private let lock = NSLock()
    private var activeTask: Task<Void, Never>? = nil
    private var prewarmTask: Task<Void, Never>? = nil
    private var activeDownloadTask: URLSessionDownloadTask? = nil
    private var downloadContinuation: CheckedContinuation<(URL, Int), Error>? = nil
    private var totalBytes: Int64 = 1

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

    // MARK: - Public Download / Prewarm / Cancel / Delete API

    public func downloadModel(
        _ model: StudioStereoDepthModel = .waftStereoDAv2S640FP16,
        prewarmANEAfterInstall: Bool = true,
        completion: @escaping (String) -> Void = { _ in }
    ) {
        guard !isDownloading else { return }

        guard model.hasConfiguredReleaseDigest else {
            DispatchQueue.main.async {
                self.errorMessage = "配布パッケージの SHA-256 ダイジェストが未設定です。リリース完了後に再度お試しください。"
            }
            return
        }

        let targetRoot = StudioStereoDepthModel.modelsDirectory(
            createIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )
        do {
            _ = try StudioLanguageModelDownloader.checkAvailableDiskSpace(
                at: targetRoot,
                requiredBytes: model.requiredFreeDiskBytes
            )
        } catch {
            DispatchQueue.main.async {
                self.errorMessage = error.localizedDescription
            }
            return
        }

        isDownloading = true
        downloadingModel = model
        progress = 0.0
        errorMessage = nil
        totalBytes = max(1, model.expectedBytes)
        let targetURL = targetRoot.appendingPathComponent(model.primaryPackageName, isDirectory: true)
        downloadPath = targetURL.path
        statusMessage = "\(model.shortLabel): ダウンロード準備中..."

        activeTask = Task { [weak self] in
            await self?.runDownload(
                model: model,
                targetRoot: targetRoot,
                prewarmANEAfterInstall: prewarmANEAfterInstall,
                completion: completion
            )
        }
    }

    /// ダウンロードまたは ANE プリウォームをキャンセルする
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

    /// バックグラウンド ANE プリウォームのみをキャンセルする（導入済みモデル本体は保持され `.cpuAndGPU` で即利用可能）
    public func cancelPrewarm() {
        lock.lock()
        prewarmTask?.cancel()
        prewarmTask = nil
        lock.unlock()

        DispatchQueue.main.async {
            self.isPrewarmingANE = false
            if self.statusMessage.contains("Neural Engine") {
                self.statusMessage = "モデル導入済み（初回のみ GPU で実行されます）"
            }
        }
    }

    /// 導入済みモデルをバックグラウンドで ANE プリウォームする（通常ダウンロード完了後に自動呼び出し）
    public func startBackgroundANEPrewarm(
        for model: StudioStereoDepthModel = .waftStereoDAv2S640FP16
    ) {
        lock.lock()
        prewarmTask?.cancel()
        let baseURL = overrideAppSupportBaseURL
        let folder = appFolder
        let task = Task { @MainActor [weak self] in
            self?.isPrewarmingANE = true
            self?.statusMessage = "\(model.shortLabel): Neural Engine 最適化中（スキップ可）..."
            do {
                try Task.checkCancellation()
                try await Task.detached(priority: .utility) {
                    try await StudioWAFTStereoEngine.shared.prewarmANECache(
                        model: model,
                        preferredAppFolder: folder,
                        overrideAppSupportBaseURL: baseURL
                    )
                }.value
                try Task.checkCancellation()
                self?.isPrewarmingANE = false
                self?.statusMessage = "Neural Engine 最適化完了"
                self?.objectWillChange.send()
            } catch is CancellationError {
                self?.isPrewarmingANE = false
            } catch {
                self?.isPrewarmingANE = false
                self?.statusMessage = "モデル導入済み（GPU モードで動作します）"
            }
        }
        prewarmTask = task
        lock.unlock()
    }

    /// 導入済みモデル本体・コンパイルキャッシュ・マーカーをすべて削除する
    @discardableResult
    public func deleteModel(_ model: StudioStereoDepthModel = .waftStereoDAv2S640FP16) throws -> [URL] {
        cancelPrewarm()
        StudioWAFTStereoEngine.shared.releaseCachedModels()
        let removed = try model.removeInstalledModelAndCache(
            preferredAppFolder: appFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )
        DispatchQueue.main.async {
            self.errorMessage = nil
            self.statusMessage = ""
            self.objectWillChange.send()
        }
        return removed
    }

    // MARK: - Internal Download Flow

    private func runDownload(
        model: StudioStereoDepthModel,
        targetRoot: URL,
        prewarmANEAfterInstall: Bool,
        completion: @escaping (String) -> Void
    ) async {
        await MainActor.run {
            self.statusMessage = "\(model.shortLabel) をダウンロード中..."
        }

        var downloadedTempURL: URL? = nil
        do {
            let (tempZipURL, statusCode) = try await startDownload(from: model.downloadURL)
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
                self.progress = 0.94
            }

            let finalDestURL = try StudioAuxiliaryModelDownloader.installVerifiedZipArchive(
                zipURL: tempZipURL,
                expectedSHA256: model.expectedSHA256,
                targetPackageName: model.primaryPackageName,
                destinationRoot: targetRoot,
                removeSourceZipOnFinish: true
            )
            downloadedTempURL = nil

            await MainActor.run {
                self.statusMessage = "\(model.shortLabel): Core ML コンパイル準備中..."
                self.progress = 0.98
            }

            // 既存の古いコンパイルキャッシュ・マーカーを一度消してから再コンパイル
            let oldCompiled = model.compiledModelCacheURL(
                createParentIfMissing: false,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )
            if FileManager.default.fileExists(atPath: oldCompiled.path) {
                try? FileManager.default.removeItem(at: oldCompiled)
            }
            let oldMarker = model.cacheMarkerURL(
                createParentIfMissing: false,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )
            if FileManager.default.fileExists(atPath: oldMarker.path) {
                try? FileManager.default.removeItem(at: oldMarker)
            }

            _ = try? StudioWAFTStereoEngine.shared.ensureCompiledModelURL(
                model: model,
                packageURL: finalDestURL,
                overrideAppSupportBaseURL: overrideAppSupportBaseURL
            )

            await MainActor.run {
                self.downloadPath = finalDestURL.path
                self.isDownloading = false
                self.downloadingModel = nil
                self.progress = 1.0
                self.statusMessage = "ダウンロード完了"
                self.objectWillChange.send()
                completion(finalDestURL.path)
            }

            if prewarmANEAfterInstall && !Task.isCancelled {
                startBackgroundANEPrewarm(for: model)
            }
        } catch is CancellationError {
            if let tmp = downloadedTempURL { try? FileManager.default.removeItem(at: tmp) }
            return
        } catch {
            if let tmp = downloadedTempURL { try? FileManager.default.removeItem(at: tmp) }
            if Task.isCancelled { return }
            await MainActor.run {
                self.isDownloading = false
                self.downloadingModel = nil
                self.progress = 0.0
                self.errorMessage = "取得失敗: \(error.localizedDescription)"
            }
        }
    }

    private func startDownload(from url: URL) async throws -> (URL, Int) {
        try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            self.downloadContinuation = continuation
            let task = session.downloadTask(with: url)
            self.activeDownloadTask = task
            lock.unlock()
            task.resume()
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
        let denom = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : totalBytes
        let frac = min(0.92, max(0.0, Double(totalBytesWritten) / Double(max(1, denom)) * 0.92))
        DispatchQueue.main.async {
            guard self.isDownloading else { return }
            self.progress = frac
        }
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let statusCode = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        let safeTemp = FileManager.default.temporaryDirectory
            .appendingPathComponent("StereoWAFTStereo_\(UUID().uuidString).zip")
        do {
            try FileManager.default.moveItem(at: location, to: safeTemp)
            lock.lock()
            let cont = downloadContinuation
            downloadContinuation = nil
            activeDownloadTask = nil
            lock.unlock()
            cont?.resume(returning: (safeTemp, statusCode))
        } catch {
            lock.lock()
            let cont = downloadContinuation
            downloadContinuation = nil
            activeDownloadTask = nil
            lock.unlock()
            cont?.resume(throwing: error)
        }
    }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        guard let error = error else { return }
        lock.lock()
        let cont = downloadContinuation
        downloadContinuation = nil
        activeDownloadTask = nil
        lock.unlock()
        cont?.resume(throwing: error)
    }
}

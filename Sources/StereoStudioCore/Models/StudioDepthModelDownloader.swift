import Combine
import Foundation

private struct HuggingFaceFileEntry: Codable {
    let path: String
    let type: String
    let size: Int64?

    var fileSize: Int64 {
        size ?? 0
    }
}

/// Stereo Studio シリーズ共通の Hugging Face Core ML 深度モデルオンデマンドダウンローダー。
/// `.mlpackage` / `.mlmodelc` ディレクトリ単位取得および `.mlpackage.zip` アーカイブ自動解凍、
/// 複数リポジトリへの自動フォールバック、キャンセル、進捗通知をサポートする。
public final class StudioDepthModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate {
    @Published public var isDownloading = false
    @Published public var downloadingEngine: StudioDepthEngine? = nil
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
    private var downloadContinuation: CheckedContinuation<URL, Error>? = nil

    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.default
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    public init(appFolder: String) {
        self.appFolder = appFolder
        super.init()
    }

    /// 指定した深度エンジンの Core ML モデルを Hugging Face からダウンロードする
    public func downloadModel(for engine: StudioDepthEngine, completion: @escaping (String) -> Void) {
        guard !isDownloading else { return }

        isDownloading = true
        downloadingEngine = engine
        progress = 0.0
        bytesFromFinishedFiles = 0
        errorMessage = nil

        let targetRoot = StudioModelLocator.preferredStorageDirectory(
            appFolder: appFolder,
            subpath: "Models",
            createIfMissing: true
        )
        let targetPackageURL = targetRoot.appendingPathComponent(engine.primaryPackageName, isDirectory: true)
        self.downloadPath = targetPackageURL.path
        self.statusMessage = "\(engine.shortLabel): ファイル一覧を取得中..."

        activeTask = Task { [weak self] in
            await self?.resolveAndDownload(engine: engine, targetRoot: targetRoot, completion: completion)
        }
    }

    /// 実行中のダウンロードをキャンセルしてクリーンアップする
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
            self.downloadingEngine = nil
            self.progress = 0.0
            self.statusMessage = ""
            self.errorMessage = nil
        }
    }

    private func resolveAndDownload(
        engine: StudioDepthEngine,
        targetRoot: URL,
        completion: @escaping (String) -> Void
    ) async {
        let candidateRepos = engine.candidateHuggingFaceRepos
        var lastErrorMsg = "対象モデルファイルが見つかりませんでした"

        for repoId in candidateRepos {
            if Task.isCancelled { return }
            await MainActor.run {
                self.statusMessage = "\(engine.shortLabel): ファイル一覧を取得中 (\(repoId))..."
            }

            let treeUrlStr = "https://huggingface.co/api/models/\(repoId)/tree/main?recursive=true"
            guard let treeUrl = URL(string: treeUrlStr) else { continue }

            do {
                let (data, response) = try await URLSession.shared.data(from: treeUrl)
                if Task.isCancelled { return }
                if let httpResp = response as? HTTPURLResponse, !(200...299).contains(httpResp.statusCode) {
                    lastErrorMsg = "HTTP \(httpResp.statusCode) (\(repoId))"
                    continue
                }

                let allEntries = try JSONDecoder().decode([HuggingFaceFileEntry].self, from: data)
                let allFiles = allEntries.filter { $0.type == "file" }

                // 1. リポジトリ内に .mlpackage/ または .mlmodelc/ バンドルがある場合を優先検索
                if let selectedBundle = selectBestMLPackagePrefix(from: allFiles, for: engine) {
                    let bundleFiles = allFiles.filter { $0.path.hasPrefix(selectedBundle.prefix + "/") }
                    if !bundleFiles.isEmpty {
                        await startBatchDownload(
                            files: bundleFiles,
                            remoteBundlePrefix: selectedBundle.prefix,
                            localPackageName: engine.primaryPackageName,
                            targetRoot: targetRoot,
                            repoId: repoId,
                            engine: engine,
                            completion: completion
                        )
                        return
                    }
                }

                // 2. .mlpackage.zip 等の ZIP アーカイブ配布モデルを検索
                let zipCandidates = allFiles.filter {
                    $0.path.lowercased().hasSuffix(".mlpackage.zip") ||
                    $0.path.lowercased().hasSuffix(".mlmodelc.zip") ||
                    ($0.path.lowercased().hasSuffix(".zip") && $0.fileSize > 10_000_000)
                }
                if let zipEntry = zipCandidates.first(where: { $0.path == engine.remoteZipFileName }) ?? zipCandidates.first {
                    await startZipArchiveDownload(
                        repoId: repoId,
                        zipFilePath: zipEntry.path,
                        expectedSize: zipEntry.fileSize,
                        targetRoot: targetRoot,
                        engine: engine,
                        completion: completion
                    )
                    return
                }

                lastErrorMsg = "Core ML パッケージ (.mlpackage) がリポジトリ内に見つかりませんでした (\(repoId))"
            } catch is CancellationError {
                return
            } catch {
                lastErrorMsg = error.localizedDescription
                continue
            }
        }

        if Task.isCancelled { return }

        if let explicitZip = engine.remoteZipFileName {
            await startZipArchiveDownload(
                repoId: engine.huggingFaceRepoId,
                zipFilePath: explicitZip,
                expectedSize: 650_000_000,
                targetRoot: targetRoot,
                engine: engine,
                completion: completion
            )
            return
        }

        let finalErrorMsg = lastErrorMsg
        await MainActor.run {
            self.handleError("取得失敗: \(finalErrorMsg)")
        }
    }

    private func selectBestMLPackagePrefix(
        from files: [HuggingFaceFileEntry],
        for engine: StudioDepthEngine
    ) -> (prefix: String, score: Int)? {
        var bundlePrefixes = Set<String>()
        for file in files {
            let components = file.path.split(separator: "/").map(String.init)
            guard components.count >= 2 else { continue }
            var currentPath = ""
            for comp in components.dropLast() {
                currentPath = currentPath.isEmpty ? comp : "\(currentPath)/\(comp)"
                if comp.hasSuffix(".mlpackage") || comp.hasSuffix(".mlmodelc") {
                    bundlePrefixes.insert(currentPath)
                    break
                }
            }
        }

        guard !bundlePrefixes.isEmpty else { return nil }

        let candidateNamesLower = Set(([engine.primaryPackageName] + engine.candidateFileNames).map { $0.lowercased() })

        let scored: [(prefix: String, score: Int)] = bundlePrefixes.map { prefix in
            let bundleName = URL(fileURLWithPath: prefix).lastPathComponent
            let lower = bundleName.lowercased()
            var score = 0
            if lower == engine.primaryPackageName.lowercased() {
                score += 200
            } else if candidateNamesLower.contains(lower) {
                score += 120
            }
            if lower.contains("f16") || lower.contains("fp16") {
                score += 35
            }
            if lower.contains("box") || lower.contains("518x518") || lower.contains("504") {
                score += 25
            }
            if lower.contains("normal") && engine.isMoGeEngine {
                score += 20
            }
            if lower.contains("int4") || lower.contains("int8") || lower.contains("palett") {
                score -= 15
            } else {
                score += 10
            }
            return (prefix, score)
        }

        return scored.max(by: { $0.score < $1.score })
    }

    private func startZipArchiveDownload(
        repoId: String,
        zipFilePath: String,
        expectedSize: Int64,
        targetRoot: URL,
        engine: StudioDepthEngine,
        completion: @escaping (String) -> Void
    ) async {
        try? FileManager.default.createDirectory(at: targetRoot, withIntermediateDirectories: true)
        await MainActor.run {
            self.totalBytes = max(1, expectedSize > 0 ? expectedSize : 650_000_000)
            self.bytesFromFinishedFiles = 0
            self.statusMessage = "\(engine.shortLabel) をダウンロード中..."
        }

        do {
            let encodedPath = zipFilePath
                .split(separator: "/")
                .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
                .joined(separator: "/")
            let downloadUrlStr = "https://huggingface.co/\(repoId)/resolve/main/\(encodedPath)"
            guard let url = URL(string: downloadUrlStr) else {
                throw NSError(domain: "StudioDepthModelDownloader", code: -1, userInfo: [NSLocalizedDescriptionKey: "無効なダウンロード URL です"])
            }

            let tempZipURL = try await startDownload(from: url)
            if Task.isCancelled {
                try? FileManager.default.removeItem(at: tempZipURL)
                return
            }

            await MainActor.run {
                self.statusMessage = "\(engine.shortLabel) を展開中..."
                self.progress = 0.96
            }

            let tempExtractDir = FileManager.default.temporaryDirectory.appendingPathComponent("DepthExtract_\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: tempExtractDir, withIntermediateDirectories: true)

            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            proc.arguments = ["-x", "-k", tempZipURL.path, tempExtractDir.path]
            try proc.run()
            proc.waitUntilExit()
            try? FileManager.default.removeItem(at: tempZipURL)

            guard proc.terminationStatus == 0 else {
                try? FileManager.default.removeItem(at: tempExtractDir)
                throw NSError(domain: "StudioDepthModelDownloader", code: Int(proc.terminationStatus), userInfo: [NSLocalizedDescriptionKey: "ZIP アーカイブの展開に失敗しました"])
            }

            let extractedPackageURL = Self.findFirstMLBundle(in: tempExtractDir)
            let finalDestURL = targetRoot.appendingPathComponent(engine.primaryPackageName, isDirectory: true)
            if let sourceBundleURL = extractedPackageURL {
                if FileManager.default.fileExists(atPath: finalDestURL.path) {
                    try? FileManager.default.removeItem(at: finalDestURL)
                }
                try FileManager.default.moveItem(at: sourceBundleURL, to: finalDestURL)
            } else {
                try? FileManager.default.removeItem(at: tempExtractDir)
                throw NSError(domain: "StudioDepthModelDownloader", code: -2, userInfo: [NSLocalizedDescriptionKey: "展開内に Core ML バンドルが見つかりませんでした"])
            }
            try? FileManager.default.removeItem(at: tempExtractDir)

            await MainActor.run {
                self.downloadPath = finalDestURL.path
                self.isDownloading = false
                self.downloadingEngine = nil
                self.progress = 1.0
                self.statusMessage = "ダウンロード完了"
                self.objectWillChange.send()
                completion(finalDestURL.path)
            }
        } catch is CancellationError {
            return
        } catch {
            if Task.isCancelled { return }
            await MainActor.run {
                self.handleError("ダウンロード失敗: \(error.localizedDescription)")
            }
        }
    }

    private func startBatchDownload(
        files: [HuggingFaceFileEntry],
        remoteBundlePrefix: String,
        localPackageName: String,
        targetRoot: URL,
        repoId: String,
        engine: StudioDepthEngine,
        completion: @escaping (String) -> Void
    ) async {
        let total = max(1, files.reduce(0) { $0 + $1.fileSize })
        await MainActor.run {
            self.totalBytes = total
            self.bytesFromFinishedFiles = 0
            self.statusMessage = "\(engine.shortLabel): モデルファイルをダウンロード中..."
        }

        try? FileManager.default.createDirectory(at: targetRoot, withIntermediateDirectories: true)

        // 途中でキャンセル/失敗した場合に破損パッケージが残らないようステージングディレクトリに落とす
        let stagingPackageURL = targetRoot.appendingPathComponent(".\(localPackageName).downloading_\(UUID().uuidString)", isDirectory: true)
        let finalDestURL = targetRoot.appendingPathComponent(localPackageName, isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: stagingPackageURL, withIntermediateDirectories: true)

            for file in files {
                if Task.isCancelled {
                    try? FileManager.default.removeItem(at: stagingPackageURL)
                    return
                }
                await MainActor.run {
                    self.statusMessage = "\(engine.shortLabel): \(URL(fileURLWithPath: file.path).lastPathComponent)"
                }

                let encodedRemotePath = file.path
                    .split(separator: "/")
                    .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
                    .joined(separator: "/")
                let downloadUrlStr = "https://huggingface.co/\(repoId)/resolve/main/\(encodedRemotePath)"
                guard let url = URL(string: downloadUrlStr) else { continue }

                let relativeInBundle: String
                if file.path.hasPrefix(remoteBundlePrefix + "/") {
                    relativeInBundle = String(file.path.dropFirst(remoteBundlePrefix.count + 1))
                } else {
                    relativeInBundle = file.path
                }
                let localFileUrl = stagingPackageURL.appendingPathComponent(relativeInBundle)
                let localDirUrl = localFileUrl.deletingLastPathComponent()
                try FileManager.default.createDirectory(at: localDirUrl, withIntermediateDirectories: true)

                let tempUrl = try await startDownload(from: url)
                if Task.isCancelled {
                    try? FileManager.default.removeItem(at: tempUrl)
                    try? FileManager.default.removeItem(at: stagingPackageURL)
                    return
                }

                if FileManager.default.fileExists(atPath: localFileUrl.path) {
                    try FileManager.default.removeItem(at: localFileUrl)
                }
                try FileManager.default.moveItem(at: tempUrl, to: localFileUrl)

                await MainActor.run {
                    self.bytesFromFinishedFiles += file.fileSize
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
                self.downloadingEngine = nil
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

    private func startDownload(from url: URL) async throws -> URL {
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
        downloadingEngine = nil
        errorMessage = message
        statusMessage = ""
        print("StudioDepthModelDownloader Error: \(message)")
    }

    private static func findFirstMLBundle(in rootURL: URL) -> URL? {
        guard let enumerator = FileManager.default.enumerator(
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
        let tempDir = FileManager.default.temporaryDirectory
        let destination = tempDir.appendingPathComponent(UUID().uuidString)
        let copyResult: Result<URL, Error>
        do {
            try FileManager.default.copyItem(at: location, to: destination)
            copyResult = .success(destination)
        } catch {
            copyResult = .failure(error)
        }

        lock.lock()
        let cont = downloadContinuation
        downloadContinuation = nil
        activeDownloadTask = nil
        lock.unlock()

        switch copyResult {
        case .success(let url):
            cont?.resume(returning: url)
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

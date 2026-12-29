import Dispatch
import Foundation

/// 言語 AI ワーカー（XPC Service）の常駐・アイドル自動停止・メモリ圧迫退避・同期終了を統括するライフサイクル状態
public enum StudioLLMLifecycleState: Sendable, Equatable {
    case unloaded
    case warmingUp(isFirstCompile: Bool)
    case active
    case idleWarm
}

/// `StudioLLMServing` を包む Actor ベースのライフサイクル制御コントローラ。
/// - 1 リクエストごとの即終了はせず、セッション中は保持（ウォーム起動 `~2s` 浪費を防止）
/// - アイドルタイムアウト（既定 `180s`）、メモリ警告（`.warning` / `.critical`）、
///   高メモリ推論開始前（`evictForHeavyWorkload`）、および同期終了（`terminateImmediatelySync()`）で
///   XPC プロセスを終了し Unified Memory を 0 MB へ完全リセットする。
public actor StudioLLMLifecycleController {
    public static let defaultIdleUnloadSeconds: TimeInterval = 180.0
    public static let firstCompileTimeoutSeconds: Double = 600.0
    /// OS / アプリ更新直後や新 Bundle ID 初回時の `mlir<anec> Validation`（実測 ~84s・M1 世代余裕込み）を吸収するため 150s を確保
    public static let warmStartTimeoutSeconds: Double = 150.0
    private static let sixteenGiBBytes: UInt64 = 16 * 1024 * 1024 * 1024

    /// 同期終了パス（`applicationWillTerminate` / 同期 `releaseCachedModels()`）から
    /// actor を待たずに XPC を即座に落とすためのロック保護ホルダー
    private final class SyncTerminationBridge: @unchecked Sendable {
        private let lock = NSLock()
        private var server: (any StudioLLMServing)?
        private var idleTimerWorkItem: DispatchWorkItem?

        init(server: any StudioLLMServing) {
            self.server = server
        }

        func setIdleWorkItem(_ item: DispatchWorkItem?) {
            lock.lock()
            idleTimerWorkItem?.cancel()
            idleTimerWorkItem = item
            lock.unlock()
        }

        func terminateImmediatelySync() {
            lock.lock()
            idleTimerWorkItem?.cancel()
            idleTimerWorkItem = nil
            let target = server
            lock.unlock()
            target?.terminateImmediatelySync()
        }
    }

    private let server: any StudioLLMServing
    private let model: StudioLanguageModel
    private let preferredAppFolder: String
    private let overrideAppSupportBaseURL: URL?
    private let syncBridge: SyncTerminationBridge
    private let monitorMemoryPressure: Bool

    public private(set) var state: StudioLLMLifecycleState = .unloaded
    public private(set) var activeVisionMode: StudioLLMVisionMode = .textOnly
    public private(set) var idleUnloadSeconds: TimeInterval
    private var activeRequestCount: Int = 0
    private var isInBatchSession: Bool = false
    private var memoryPressureSource: DispatchSourceMemoryPressure? = nil
    private var idleTask: Task<Void, Never>? = nil
    private var stateChangeHandler: (@Sendable (StudioLLMLifecycleState) -> Void)? = nil

    private func updateState(_ newState: StudioLLMLifecycleState) {
        guard state != newState else { return }
        state = newState
        stateChangeHandler?(newState)
    }

    public func setStateChangeHandler(_ handler: (@Sendable (StudioLLMLifecycleState) -> Void)?) {
        self.stateChangeHandler = handler
        handler?(state)
    }

    public init(
        server: any StudioLLMServing,
        model: StudioLanguageModel = .gemma4E2BCoreAI32K,
        preferredAppFolder: String = "ViewStereo",
        idleUnloadSeconds: TimeInterval = StudioLLMLifecycleController.defaultIdleUnloadSeconds,
        monitorMemoryPressure: Bool = true,
        overrideAppSupportBaseURL: URL? = nil
    ) {
        self.server = server
        self.model = model
        self.preferredAppFolder = preferredAppFolder
        self.idleUnloadSeconds = max(0, idleUnloadSeconds)
        self.monitorMemoryPressure = monitorMemoryPressure
        self.overrideAppSupportBaseURL = overrideAppSupportBaseURL
        self.syncBridge = SyncTerminationBridge(server: server)
    }

    /// OS メモリ圧迫イベント（`.warning` / `.critical`）監視を開始する
    public func startMemoryPressureMonitoring() {
        guard monitorMemoryPressure, memoryPressureSource == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: DispatchQueue.global(qos: .utility)
        )
        source.setEventHandler { [weak self] in
            guard let self else { return }
            Task {
                await self.shutdown()
            }
        }
        source.resume()
        self.memoryPressureSource = source
    }

    public func setIdleUnloadSeconds(_ seconds: TimeInterval) {
        self.idleUnloadSeconds = max(0, seconds)
        if state == .idleWarm {
            scheduleIdleUnload()
        }
    }

    public static func timeoutSeconds(isFirstCompile: Bool) -> Double {
        isFirstCompile ? firstCompileTimeoutSeconds : warmStartTimeoutSeconds
    }

    /// 必要ならモデルをウォームアップ（別モード実行中なら必ず XPC を終了→再起動）し、`active` 状態にして推論を実行する
    public func run<T: Sendable>(
        mode: StudioLLMVisionMode = .textOnly,
        _ operation: @Sendable (any StudioLLMServing) async throws -> T
    ) async throws -> T {
        cancelIdleTimer()
        try await ensureWarmedUp(mode: mode)

        activeRequestCount += 1
        updateState(.active)
        defer {
            activeRequestCount = max(0, activeRequestCount - 1)
            if activeRequestCount == 0 && state == .active {
                updateState(.idleWarm)
                if !isInBatchSession {
                    scheduleIdleUnload()
                }
            }
        }
        return try await operation(server)
    }

    /// バッチ抽出セッションを開始し、完了までアイドル自動停止を抑止する
    public func beginBatchSession() {
        isInBatchSession = true
        cancelIdleTimer()
    }

    /// バッチ抽出セッションを終了する（`releaseAfterGeneration == true` なら即停止して 0 MB 化）
    public func endBatchSession(releaseAfterGeneration: Bool) async {
        isInBatchSession = false
        if releaseAfterGeneration && activeRequestCount == 0 {
            await shutdown()
        } else if activeRequestCount == 0 && state == .idleWarm {
            scheduleIdleUnload()
        }
    }

    /// 進行中の推論または起動をキャンセル要求する
    public func cancelCurrentOperation() async {
        await server.cancelCurrentGeneration()
        if case .warmingUp = state {
            await shutdown()
        }
    }

    /// Pass 1 ハイブリッド構造化メタデータ抽出を実行する（通常は低メモリな `textOnly` モード）
    public func extractArchivalMetadata(from input: ArchivalOCRInput) async throws -> StudioArchivalExtractionResult {
        try await run(mode: .textOnly) { server in
            let coordinator = StudioArchivalLLMCoordinator(server: server)
            return await coordinator.extractArchivalMetadata(from: input)
        }
    }

    /// Pass 2 全文日本語訳を実行する（`textOnly` モード）
    public func translateText(_ rawText: String) async throws -> StudioTranslationResult {
        try await run(mode: .textOnly) { server in
            let coordinator = StudioArchivalLLMCoordinator(server: server)
            return try await coordinator.translateText(rawText)
        }
    }

    /// オンデマンド VLM（`visionGPU` / 280 tokens 固定）で Diplomatic 原本翻刻を実行する
    public func transcribeDiplomaticFromImage(imagePath: String) async throws -> StudioArchivalDiplomaticOCRResult {
        try await run(mode: .visionGPU) { server in
            let coordinator = StudioArchivalLLMCoordinator(server: server)
            return try await coordinator.transcribeDiplomaticFromImage(imagePath: imagePath)
        }
    }

    /// オンデマンド VLM（`visionGPU` / 280 tokens 固定）で無銘カードの視覚解説・IPTC タグ候補を生成する
    public func describeUnmarkedCardFromImage(imagePath: String) async throws -> StudioArchivalVisualTagResult {
        try await run(mode: .visionGPU) { server in
            let coordinator = StudioArchivalLLMCoordinator(server: server)
            return try await coordinator.describeUnmarkedCardFromImage(imagePath: imagePath)
        }
    }

    /// エンジンを事前ウォームアップし、初回コンパイル成功時はモード別の有効性マーカーを記録する。
    /// 既に別モード（`textOnly` ⇔ `visionGPU`）で常駐中の場合は GPU 領域残留（~681 MB）を防ぐため
    /// 同一 XPC 再利用を禁止し、必ず `shutdown()` で旧プロセスを終了してから新プロセスで起動する。
    public func ensureWarmedUp(mode: StudioLLMVisionMode = .textOnly) async throws {
        if (state == .idleWarm || state == .active) && activeVisionMode == mode {
            return
        }

        if state != .unloaded && activeVisionMode != mode {
            await shutdown()
        }

        guard let located = model.locateInstalledModel(
            preferredAppFolder: preferredAppFolder,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        ) else {
            throw StudioLLMError.modelNotInstalled(model.displayName)
        }

        let cacheDir = model.cacheDirectoryURL(
            createIfMissing: true,
            overrideAppSupportBaseURL: overrideAppSupportBaseURL
        )
        guard StudioLanguageModel.validateCacheDirectoryPath(cacheDir.path) else {
            throw StudioLLMError.invalidCacheDirectory(cacheDir.path)
        }

        let expectedMarker = StudioLanguageModelWarmupMarker.currentEnvironment(for: model)
        let isWarmCached: Bool
        switch mode {
        case .textOnly:
            isWarmCached = StudioLanguageModelWarmupMarker.isWarmupCacheValid(
                in: cacheDir,
                expected: expectedMarker
            )
        case .visionGPU:
            isWarmCached = StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(
                in: cacheDir,
                expected: expectedMarker
            )
        }
        let isFirstCompile = !isWarmCached
        let timeout = Self.timeoutSeconds(isFirstCompile: isFirstCompile)

        updateState(.warmingUp(isFirstCompile: isFirstCompile))
        do {
            _ = try await server.warmUp(
                modelPath: located.url.path,
                cacheDir: cacheDir.path,
                maxNumTokens: model.maxNumTokens,
                visionBackend: mode.visionBackendArgument,
                maxVisionTokens: mode.fixedMaxVisionTokens,
                timeoutSeconds: timeout
            )
            // マーカー書き込み（textOnly は NPU マーカー、visionGPU は NPU + MLDrift マーカーを分離更新）
            if mode == .textOnly || !StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: cacheDir, expected: expectedMarker) {
                try? expectedMarker.write(to: cacheDir)
            }
            if mode == .visionGPU {
                try? expectedMarker.writeVisionGPUMarker(to: cacheDir)
            }
            activeVisionMode = mode
            updateState(.idleWarm)
            if !isInBatchSession {
                scheduleIdleUnload()
            }
        } catch {
            activeVisionMode = .textOnly
            updateState(.unloaded)
            throw error
        }
    }

    /// 高メモリ推論（Depth Pro 2 Large / SAM 3 / バッチ復元等）開始前の自動退避フック
    /// - Returns: 実際に LLM を停止・退避させた場合 `true`
    @discardableResult
    public func evictForHeavyWorkload(
        estimatedBytes: Int64,
        releaseAfterGeneration: Bool,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) async -> Bool {
        guard state != .unloaded else { return false }

        let shouldEvict: Bool
        if activeVisionMode == .visionGPU {
            // Vision GPU モードは ~2.8 GB（phys_footprint ~1.49 GB + neural 1.34 GB）＋ GPU 占有のため高負荷前に必ず退避
            shouldEvict = true
        } else if physicalMemoryBytes <= Self.sixteenGiBBytes {
            // 16 GB 以下機では高メモリ推論前に無条件退避
            shouldEvict = true
        } else if releaseAfterGeneration {
            // 24 GB 以上機でも releaseAIModelsAfterGeneration == true 時は退避
            shouldEvict = true
        } else {
            // 連続併用モード時は推定ピークが 3.5 GB 以上（Depth Pro 2 Large 等）なら退避
            shouldEvict = estimatedBytes >= (3_500 * 1024 * 1024)
        }

        if shouldEvict {
            await shutdown()
            return true
        }
        return false
    }

    /// 非同期で安全に XPC プロセスを終了し 0 MB へリセットする
    public func shutdown() async {
        cancelIdleTimer()
        await server.terminate()
        activeRequestCount = 0
        isInBatchSession = false
        activeVisionMode = .textOnly
        updateState(.unloaded)
    }

    /// `applicationWillTerminate` および同期 `releaseCachedModels()` から即座に呼べる同期終了パス
    public nonisolated func terminateImmediatelySync() {
        syncBridge.terminateImmediatelySync()
    }

    /// 同期終了パス後に Actor 側状態を `.unloaded` へ同期するための補助メソッド
    public func markUnloadedAfterSyncTermination() {
        cancelIdleTimer()
        activeRequestCount = 0
        isInBatchSession = false
        activeVisionMode = .textOnly
        updateState(.unloaded)
    }

    // MARK: - Idle Timer

    private func cancelIdleTimer() {
        idleTask?.cancel()
        idleTask = nil
        syncBridge.setIdleWorkItem(nil)
    }

    private func scheduleIdleUnload() {
        cancelIdleTimer()
        let delay = idleUnloadSeconds
        guard delay > 0 else { return }
        idleTask = Task { [weak self] in
            let nanos = UInt64(delay * 1_000_000_000.0)
            try? await Task.sleep(nanoseconds: nanos)
            guard !Task.isCancelled else { return }
            await self?.shutdownIfIdle()
        }
    }

    private func shutdownIfIdle() async {
        guard state == .idleWarm, activeRequestCount == 0 else { return }
        await shutdown()
    }
}

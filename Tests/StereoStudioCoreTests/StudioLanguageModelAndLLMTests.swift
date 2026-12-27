import Foundation
import XCTest
@testable import StereoStudioCore

private final class MockLLMServer: StudioLLMServing, @unchecked Sendable {
    private let lock = NSLock()
    var warmUpCalls: [(modelPath: String, cacheDir: String, maxNumTokens: Int, timeout: Double)] = []
    var requests: [StudioLLMGenerationRequest] = []
    var queuedResponses: [Result<StudioLLMGenerationResponse, Error>] = []
    var terminateCount = 0
    var terminateSyncCount = 0

    func warmUp(modelPath: String, cacheDir: String, maxNumTokens: Int, timeoutSeconds: Double) async throws -> Double {
        lock.withLock {
            warmUpCalls.append((modelPath, cacheDir, maxNumTokens, timeoutSeconds))
        }
        return 0.05
    }

    func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse {
        let next: Result<StudioLLMGenerationResponse, Error>? = lock.withLock {
            requests.append(request)
            return queuedResponses.isEmpty ? nil : queuedResponses.removeFirst()
        }
        guard let next else {
            return StudioLLMGenerationResponse(text: "{}", finishReason: "stop", elapsedSeconds: 0.01)
        }
        return try next.get()
    }

    func cancelCurrentGeneration() async {}

    func terminate() async {
        lock.withLock {
            terminateCount += 1
        }
    }

    func terminateImmediatelySync() {
        lock.withLock {
            terminateSyncCount += 1
        }
    }
}

final class StudioLanguageModelAndLLMTests: XCTestCase {

    // MARK: - 1. Tolerant JSON Decoder & Business Rules (Step 1 real output quirks)

    func testTolerantDecoderAcceptsDictionaryOCRCorrectionsTrailingCommaAndMissingArrays() throws {
        // Step 1 で実測された 2B モデル特有の揺れ: コードフェンス + 末尾カンマ + ocrCorrections辞書配列 + subjects省略
        let raw = """
        ```json
        {
          "schemaVersion": 1,
          "catalogNumber": "42",
          "seriesName": "Japan Through the Stereoscope",
          "titleOriginal": "A Buddhist Cemetery.",
          "titleJa": "仏教の墓地",
          "captionSummaryJa": "1890年著作権の仏教墓地のステレオ写真。",
          "locationOriginal": "Kyoto, Japan",
          "countryISO": "jp",
          "dateRange": {
            "startYear": 1890,
            "endYear": null,
            "circa": false,
            "basis": "Copyright 1890",
          },
          "publisher": {
            "name": "Strohmeyer & Wyman",
            "patentOrCopyright": "Copyright 1890"
          },
          "languageDetected": "en",
          "ocrCorrections": [
            {"titleOriginal": "Strontever & Wyman", "correction": "Strohmeyer & Wyman"},
            "Cemeterv -> Cemetery",
          ],
          "evidence": {
            "titleSpan": "A Buddhist Cemeterv.",
            "dateSpan": "Copyright 1890",
            "publisherSpan": "Strontever & Wyman",
            "locationSpan": "Kyoto, Japan",
          },
        }
        ```
        """

        let meta = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: raw, rawSourceHash: "abc123")
        XCTAssertEqual(meta.schemaVersion, 1)
        XCTAssertEqual(meta.catalogNumber, "42")
        XCTAssertEqual(meta.titleJa, "仏教の墓地")
        XCTAssertEqual(meta.countryISO, "JP")
        XCTAssertEqual(meta.dateRange?.startYear, 1890)
        XCTAssertEqual(meta.dateRange?.circa, false)
        XCTAssertEqual(meta.publisher?.offices, [])
        XCTAssertEqual(meta.subjects, [])
        XCTAssertEqual(meta.ocrCorrections, ["Strontever & Wyman -> Strohmeyer & Wyman", "Cemeterv -> Cemetery"])
        XCTAssertEqual(meta.rawSourceHash, "abc123")
    }

    func testDecoderRejectsHistoricalMonumentYearAndCatalogNumberAsPhotoYear() {
        let badYearJSON = """
        {
          "schemaVersion": 1,
          "titleOriginal": "The Great Buddha at Kamakura",
          "titleJa": "鎌倉の大仏",
          "countryISO": "JP",
          "dateRange": {"startYear": 1252, "endYear": 1495, "circa": false, "basis": "cast in 1252"},
          "evidence": {"titleSpan": "The Great Buddha"}
        }
        """
        XCTAssertThrowsError(try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: badYearJSON)) { error in
            guard case ArchivalOCRValidationError.ruleViolations(let list) = error else {
                return XCTFail("Expected ruleViolations, got \(error)")
            }
            XCTAssertTrue(list.contains(where: { $0.contains("startYear out of historical photo range") }))
            XCTAssertTrue(list.contains(where: { $0.contains("endYear out of historical photo range") }))
        }
    }

    func testDecoderRejectsInvalidCircaTypeInvalidISOMissingTitleJaAndTooManySubjects() {
        let badJSON = """
        {
          "schemaVersion": 1,
          "titleOriginal": "Kiyomizu Temple",
          "titleJa": null,
          "countryISO": "Japan",
          "dateRange": {"startYear": 1905, "endYear": 1900, "circa": "maybe", "basis": null},
          "subjects": ["a","b","c","d","e","f","g","h","i"],
          "evidence": {}
        }
        """
        XCTAssertThrowsError(try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: badJSON)) { error in
            guard case ArchivalOCRValidationError.ruleViolations(let list) = error else {
                return XCTFail("Expected ruleViolations, got \(error)")
            }
            XCTAssertTrue(list.contains(where: { $0.contains("countryISO") }))
            XCTAssertTrue(list.contains(where: { $0.contains("startYear (1905) > endYear (1900)") }))
            XCTAssertTrue(list.contains(where: { $0.contains("subjects exceeds max count") }))
            XCTAssertTrue(list.contains(where: { $0.contains("titleJa must be non-empty") }))
            XCTAssertTrue(list.contains(where: { $0.contains("dateRange.circa must be a boolean") }))
        }
    }

    func testDeterministicLineBreakNormalizationRestoresHyphenationAndPreservesParagraphs() {
        let raw = "supported by massive ke-\nyaki pillars rising fifty feet.\n\nNotice also the timber\njoinery   without nails."
        let normalized = ArchivalOCRTextNormalizer.normalizeLineBreaks(raw)
        XCTAssertEqual(
            normalized,
            "supported by massive keyaki pillars rising fifty feet.\n\nNotice also the timber joinery without nails."
        )
    }

    func testUnexpectedUnicodeScriptDetectorCatchesThaiAndCyrillicButAllowsJapaneseAndLatin() {
        let clean = "1904年の清水寺（Kiyomizu-dera）と桜並木。Underwood & Underwood 発行。"
        XCTAssertTrue(ArchivalTranslationQualityChecker.detectUnexpectedScripts(in: clean).isEmpty)

        // Step 1 実測で発生したタイ文字混入パターン + キリル文字
        let polluted = "巨大な座像は、อมิ大仏であり、Киотоの寺院である。"
        let hits = ArchivalTranslationQualityChecker.detectUnexpectedScripts(in: polluted)
        XCTAssertEqual(hits.map(\.scriptName), ["Cyrillic", "Thai"])
        XCTAssertEqual(hits.first(where: { $0.scriptName == "Thai" })?.sample, "อมิ")
    }

    func testRuleBasedFallbackParserExtractsPublisherYearAndCatalogNumber() {
        let input = ArchivalOCRInput(
            frontMarginLeft: "Underwood & Underwood, Publishers.",
            frontMarginRight: "Copyright 1904 by Underwood & Underwood.",
            frontCaption: "(42) Kiyomizu Temple, Kyoto, Japan."
        )
        let meta = RuleBasedArchivalOCRParser.parse(input)
        XCTAssertEqual(meta.publisher?.name, "Underwood & Underwood")
        XCTAssertEqual(meta.dateRange?.startYear, 1904)
        XCTAssertEqual(meta.catalogNumber, "42")
        XCTAssertEqual(meta.rawSourceHash, input.rawSourceHash())
    }

    // MARK: - 2. StudioLanguageModel Cache Marker, Backup Exclusion & Disk Space

    func testCacheDirValidationRejectsMemoryAndRelativePaths() {
        XCTAssertFalse(StudioLanguageModel.validateCacheDirectoryPath(":memory"))
        XCTAssertFalse(StudioLanguageModel.validateCacheDirectoryPath(":nocache"))
        XCTAssertFalse(StudioLanguageModel.validateCacheDirectoryPath(""))
        XCTAssertFalse(StudioLanguageModel.validateCacheDirectoryPath("relative/cache"))
        XCTAssertTrue(StudioLanguageModel.validateCacheDirectoryPath("/Users/test/Library/Application Support/StereoStudio/Cache/LiteRT/gemma4-e2b-ane-32k"))
    }

    func testCacheDirectoryIsExcludedFromBackupAndMarkerRequiresPhysicalCacheFolder() throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("StudioLLMTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let model = StudioLanguageModel.gemma4E2BCoreAI32K
        let cacheDir = model.cacheDirectoryURL(createIfMissing: true, overrideAppSupportBaseURL: tempRoot)
        let values = try cacheDir.resourceValues(forKeys: [.isExcludedFromBackupKey])
        XCTAssertEqual(values.isExcludedFromBackup, true)

        let expected = StudioLanguageModelWarmupMarker(
            modelSHA256: model.expectedSHA256,
            osBuildVersion: "Version 27.2.1 (Build 26B131)",
            chipModel: "Apple M4",
            liteRTVersion: model.liteRTVersion
        )
        try expected.write(to: cacheDir)

        // マーカーだけでは false（実 litert_coreai_cache_* フォルダが必要）
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: cacheDir, expected: expected))

        // 実キャッシュフォルダ＋中身を作成すると true
        let coreaiSub = cacheDir.appendingPathComponent("litert_coreai_cache_abc123", isDirectory: true)
        try FileManager.default.createDirectory(at: coreaiSub, withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: coreaiSub.appendingPathComponent("main.aimodel"))
        XCTAssertTrue(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: cacheDir, expected: expected))

        // OS BuildVersion が変わると無効化（false）
        let upgradedOS = StudioLanguageModelWarmupMarker(
            modelSHA256: model.expectedSHA256,
            osBuildVersion: "Version 27.3.0 (Build 26C10)",
            chipModel: "Apple M4",
            liteRTVersion: model.liteRTVersion
        )
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: cacheDir, expected: upgradedOS))
    }

    func testDiskSpaceCheckAndSHA256VerifiedInstall() throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("StudioLLMDLTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)

        // 6 GB 未満はエラー
        XCTAssertThrowsError(
            try StudioLanguageModelDownloader.checkAvailableDiskSpace(
                at: tempRoot,
                requiredBytes: StudioLanguageModel.gemma4E2BCoreAI32K.requiredFreeDiskBytes,
                availableBytesOverride: 4 * 1024 * 1024 * 1024
            )
        ) { err in
            guard case StudioLanguageModelDownloadError.insufficientDiskSpace = err else {
                return XCTFail("Expected insufficientDiskSpace, got \(err)")
            }
        }

        // 6 GB 以上は通過
        let avail = try StudioLanguageModelDownloader.checkAvailableDiskSpace(
            at: tempRoot,
            requiredBytes: StudioLanguageModel.gemma4E2BCoreAI32K.requiredFreeDiskBytes,
            availableBytesOverride: 8 * 1024 * 1024 * 1024
        )
        XCTAssertEqual(avail, 8 * 1024 * 1024 * 1024)

        // SHA-256 検証＆原子的配置
        let staged = tempRoot.appendingPathComponent(".staged.bin")
        let dest = tempRoot.appendingPathComponent("final.litertlm")
        try Data("hello-litert".utf8).write(to: staged)
        let sha = try StudioLanguageModelDownloader.computeSHA256(of: staged)

        // 不一致時は例外＋ステージング削除
        XCTAssertThrowsError(
            try StudioLanguageModelDownloader.verifyAndInstallSingleFile(
                stagedFileURL: staged,
                expectedSHA256: String(repeating: "0", count: 64),
                destinationURL: dest
            )
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: dest.path))

        // 一致時は dest へ移動完了
        try Data("hello-litert".utf8).write(to: staged)
        _ = try StudioLanguageModelDownloader.verifyAndInstallSingleFile(
            stagedFileURL: staged,
            expectedSHA256: sha,
            destinationURL: dest
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: dest.path))
    }

    // MARK: - 3. Lifecycle Controller & Pass 1 Hybrid Flow

    func testLifecycleStateTransitionsTimeoutEvictionAndSyncTermination() async throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("StudioLLMLifeTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let model = StudioLanguageModel.gemma4E2BCoreAI32K
        let modelURL = model.defaultModelFileURL(createParentIfMissing: true, overrideAppSupportBaseURL: tempRoot)
        try Data("dummy-model".utf8).write(to: modelURL)

        let mock = MockLLMServer()
        let controller = StudioLLMLifecycleController(
            server: mock,
            model: model,
            preferredAppFolder: "ViewStereo",
            idleUnloadSeconds: 0.25,
            monitorMemoryPressure: false,
            overrideAppSupportBaseURL: tempRoot
        )

        let initialState = await controller.state
        XCTAssertEqual(initialState, .unloaded)

        // 初回は未キャッシュなので 600s タイムアウトが渡される
        try await controller.ensureWarmedUp()
        XCTAssertEqual(mock.warmUpCalls.count, 1)
        XCTAssertEqual(mock.warmUpCalls.first?.timeout, 600.0)
        let warmState = await controller.state
        XCTAssertEqual(warmState, .idleWarm)

        // 16 GB 機では高メモリ推論前に無条件退避
        let evicted16 = await controller.evictForHeavyWorkload(
            estimatedBytes: 1_000_000_000,
            releaseAfterGeneration: false,
            physicalMemoryBytes: 16 * 1024 * 1024 * 1024
        )
        XCTAssertTrue(evicted16)
        let afterEvictState = await controller.state
        XCTAssertEqual(afterEvictState, .unloaded)
        XCTAssertEqual(mock.terminateCount, 1)

        // 実キャッシュフォルダを作った後の再ウォームは 150s タイムアウトになる（更新後 ANE 再検証余裕込み）
        let cacheDir = model.cacheDirectoryURL(createIfMissing: true, overrideAppSupportBaseURL: tempRoot)
        let coreaiSub = cacheDir.appendingPathComponent("litert_coreai_cache_warm", isDirectory: true)
        try FileManager.default.createDirectory(at: coreaiSub, withIntermediateDirectories: true)
        try Data("aimodel".utf8).write(to: coreaiSub.appendingPathComponent("main.aimodel"))

        try await controller.ensureWarmedUp()
        XCTAssertEqual(mock.warmUpCalls.count, 2)
        XCTAssertEqual(mock.warmUpCalls.last?.timeout, 150.0)

        // 24 GB 機で releaseAfterGeneration=false & 軽量負荷なら退避しない
        let evicted24Light = await controller.evictForHeavyWorkload(
            estimatedBytes: 1_000_000_000,
            releaseAfterGeneration: false,
            physicalMemoryBytes: 24 * 1024 * 1024 * 1024
        )
        XCTAssertFalse(evicted24Light)

        // アイドルタイムアウト（0.25s）で自動停止
        try await Task.sleep(nanoseconds: 450_000_000)
        let afterIdleState = await controller.state
        XCTAssertEqual(afterIdleState, .unloaded)
        XCTAssertEqual(mock.terminateCount, 2)

        // 同期終了パスが actor を待たずに即座に呼べる
        controller.terminateImmediatelySync()
        XCTAssertEqual(mock.terminateSyncCount, 1)
    }

    func testPass1HybridFlowRetriesWithJSONSchemaOnlyOnFailureAndKeepsTemperatureZero() async {
        let mock = MockLLMServer()
        // 1回目: 不正な年号 (1252) でルール違反 → 2回目: 制約付きで正常修復
        mock.queuedResponses = [
            .success(StudioLLMGenerationResponse(
                text: #"{"schemaVersion":1,"titleOriginal":"Daibutsu","titleJa":"大仏","countryISO":"JP","dateRange":{"startYear":1252,"endYear":null,"circa":false,"basis":"cast"},"evidence":{}}"#
            )),
            .success(StudioLLMGenerationResponse(
                text: #"{"schemaVersion":1,"catalogNumber":"26415","seriesName":null,"titleOriginal":"Daibutsu","titleJa":"鎌倉の大仏","captionSummaryJa":"鎌倉大仏の写真。","locationOriginal":"Kamakura, Japan","countryISO":"JP","dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Keystone View Company","offices":[],"patentOrCopyright":null},"subjects":["Kamakura"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"Daibutsu","dateSpan":null,"publisherSpan":"Keystone","locationSpan":"Kamakura"}}"#
            ))
        ]

        let coordinator = StudioArchivalLLMCoordinator(server: mock)
        let input = ArchivalOCRInput(
            frontMarginLeft: "Keystone View Company",
            frontCaption: "26415 — Daibutsu at Kamakura, Japan."
        )
        let result = await coordinator.extractArchivalMetadata(from: input)

        XCTAssertEqual(result.strategy, .constrainedRetry)
        XCTAssertEqual(result.metadata.catalogNumber, "26415")
        XCTAssertNil(result.metadata.dateRange?.startYear)
        XCTAssertEqual(mock.requests.count, 2)
        // 1回目はプロンプトのみ（schema == nil）、2回目は LLGuidance schema 制約付き、かつ両方 temperature == 0.0
        XCTAssertNil(mock.requests[0].jsonSchema)
        XCTAssertNotNil(mock.requests[1].jsonSchema)
        XCTAssertEqual(mock.requests[0].temperature, 0.0)
        XCTAssertEqual(mock.requests[1].temperature, 0.0)
    }

    func testDeterministicFrontCaptionFallbackSetsTitleOriginalSourceAndTriggersTitleJaRetry() async throws {
        let input = ArchivalOCRInput(
            frontMarginLeft: "Underwood & Underwood",
            frontCaption: "(42)-4128 Kiyomizu Temple,\nKyoto, Japan."
        )
        // モデルが titleOriginal と titleJa の両方を null にして返した場合
        let rawMissingTitle = #"{"schemaVersion":1,"catalogNumber":"4128","titleOriginal":null,"titleJa":null,"locationOriginal":"Kyoto, Japan","countryISO":"JP","dateRange":{"startYear":1904,"endYear":null,"circa":false,"basis":"copyright"},"publisher":{"name":"Underwood & Underwood","offices":[],"patentOrCopyright":null},"subjects":["Kyoto"],"ocrCorrections":[],"evidence":{"titleSpan":null,"dateSpan":"1904","publisherSpan":"Underwood","locationSpan":"Kyoto"}}"#

        // requireTitleJaWhenTitlePresent = false 時は FRONT_CAPTION から決定論的補完され出所が記録される
        let decoded = try ArchivalOCRMetadataDecoder.decodeAndValidate(
            rawOutput: rawMissingTitle,
            rawSourceHash: input.rawSourceHash(),
            sourceInput: input,
            requireTitleJaWhenTitlePresent: false
        )
        XCTAssertEqual(decoded.titleOriginal, "(42)-4128 Kiyomizu Temple, Kyoto, Japan.")
        XCTAssertEqual(decoded.titleOriginalSource, "deterministic_front_caption")
        XCTAssertEqual(decoded.evidence.titleSpan, "(42)-4128 Kiyomizu Temple, Kyoto, Japan.")
        XCTAssertTrue(decoded.ocrCorrections.contains(where: { $0.contains("FRONT_CAPTION") }))

        // requireTitleJaWhenTitlePresent = true（1次試行）では titleOriginal が補完されるため titleJa 必須違反となり、
        // コーディネータが自動で 2 次リトライ（schema 制約）を起動して日本語タイトルを補う
        let mock = MockLLMServer()
        mock.queuedResponses = [
            .success(StudioLLMGenerationResponse(text: rawMissingTitle)),
            .success(StudioLLMGenerationResponse(
                text: #"{"schemaVersion":1,"catalogNumber":"4128","seriesName":null,"titleOriginal":"Kiyomizu Temple, Kyoto, Japan","titleJa":"京都・清水寺","captionSummaryJa":"清水寺の風景。","locationOriginal":"Kyoto, Japan","countryISO":"JP","dateRange":{"startYear":1904,"endYear":null,"circa":false,"basis":"copyright"},"publisher":{"name":"Underwood & Underwood","offices":[],"patentOrCopyright":null},"subjects":["京都","清水寺"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"Kiyomizu Temple, Kyoto, Japan","dateSpan":"1904","publisherSpan":"Underwood & Underwood","locationSpan":"Kyoto, Japan"}}"#
            ))
        ]
        let coordinator = StudioArchivalLLMCoordinator(server: mock)
        let res = await coordinator.extractArchivalMetadata(from: input)
        XCTAssertEqual(res.strategy, .constrainedRetry)
        XCTAssertEqual(res.metadata.titleOriginal, "Kiyomizu Temple, Kyoto, Japan")
        XCTAssertEqual(res.metadata.titleOriginalSource, "llm")
        XCTAssertEqual(res.metadata.titleJa, "京都・清水寺")
        XCTAssertEqual(mock.requests.count, 2)
    }

    func testBatchSessionRetainsWorkerAcrossIdleWindowThenShutsDownOnEnd() async throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("StudioLLMBatchTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let model = StudioLanguageModel.gemma4E2BCoreAI32K
        let modelURL = model.defaultModelFileURL(createParentIfMissing: true, overrideAppSupportBaseURL: tempRoot)
        try Data("dummy-model".utf8).write(to: modelURL)

        let mock = MockLLMServer()
        let controller = StudioLLMLifecycleController(
            server: mock,
            model: model,
            preferredAppFolder: "ViewStereo",
            idleUnloadSeconds: 0.15,
            monitorMemoryPressure: false,
            overrideAppSupportBaseURL: tempRoot
        )

        await controller.beginBatchSession()
        try await controller.ensureWarmedUp()
        // バッチ中はアイドル時間（0.15s）を過ぎても自動停止しない
        try await Task.sleep(nanoseconds: 300_000_000)
        let stateDuringBatch = await controller.state
        XCTAssertEqual(stateDuringBatch, .idleWarm)
        XCTAssertEqual(mock.terminateCount, 0)

        // バッチ終了時に releaseAfterGeneration = true で即停止
        await controller.endBatchSession(releaseAfterGeneration: true)
        let stateAfterBatch = await controller.state
        XCTAssertEqual(stateAfterBatch, .unloaded)
        XCTAssertEqual(mock.terminateCount, 1)
    }

    func testPass2InputValidatorAndRefusalBoilerplateFilter() async {
        // 1. 空入力 -> 拒否 (.empty)
        let emptyRes = ArchivalTranslationInputValidator.validate(input: ArchivalOCRInput())
        XCTAssertFalse(emptyRes.isValid)
        XCTAssertEqual(emptyRes.reason, .empty)

        // 2. 左マージンの誤読ゴミ単体（キャプション・タイトルなし）-> 拒否 (.missingCaptionOrTitle)
        let marginOnlyRes = ArchivalTranslationInputValidator.validate(
            input: ArchivalOCRInput(frontMarginLeft: "Sonntanal in de")
        )
        XCTAssertFalse(marginOnlyRes.isValid)
        XCTAssertEqual(marginOnlyRes.reason, .missingCaptionOrTitle)

        // 3. 短すぎる番号のみキャプション -> 拒否 (.insufficientSubstantiveText)
        let shortNumRes = ArchivalTranslationInputValidator.validate(
            input: ArchivalOCRInput(frontCaption: "4441.")
        )
        XCTAssertFalse(shortNumRes.isValid)
        XCTAssertEqual(shortNumRes.reason, .insufficientSubstantiveText)

        // 4. 有効な英語キャプション -> 許可
        let validRes = ArchivalTranslationInputValidator.validate(
            input: ArchivalOCRInput(frontCaption: "586-d. Admiral Dewey in the Parade at St. Louis, May 5th, 1900.")
        )
        XCTAssertTrue(validRes.isValid)
        XCTAssertNil(validRes.reason)
        XCTAssertTrue(validRes.effectiveText.contains("Admiral Dewey"))

        // 5. チャット調の拒否・催促定型文を検出する
        XCTAssertTrue(ArchivalTranslationQualityChecker.isRefusalOrChatBoilerplate(
            "（提供されたテキストがありません。翻訳をご希望のステレオビューのテキストをご提示ください。）"
        ))
        XCTAssertTrue(ArchivalTranslationQualityChecker.isRefusalOrChatBoilerplate(
            "Please provide the text you would like me to translate."
        ))
        XCTAssertFalse(ArchivalTranslationQualityChecker.isRefusalOrChatBoilerplate(
            "1900年5月5日、セントルイスのパレードにおけるデューイ提督。"
        ))

        // 6. StudioArchivalLLMCoordinator.translateText は拒否応答を throw して保存を阻止する
        let mock = MockLLMServer()
        mock.queuedResponses = [
            .success(StudioLLMGenerationResponse(
                text: "（提供されたテキストがありません。翻訳をご希望のステレオビューのテキストをご提示ください。）"
            ))
        ]
        let coordinator = StudioArchivalLLMCoordinator(server: mock)
        do {
            _ = try await coordinator.translateText("586-d. Admiral Dewey in the Parade at St. Louis.")
            XCTFail("Expected refusal boilerplate to throw error")
        } catch let err as StudioLLMError {
            if case .generationFailed = err {
                // OK
            } else {
                XCTFail("Unexpected StudioLLMError: \(err)")
            }
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    // MARK: - 4. Margin Borrowing Guard, Clean Caption Extraction & Storage Formatting

    func testMarginBorrowingGuardReplacesManuractuanWithCleanJossBellAndRetriesTitleJa() async throws {
        // 1s47955u 実パターン: モデルが左マージン誤読語 "Manuractuan and Pellishors" を titleOriginal に拾ったケース
        let input = ArchivalOCRInput(
            frontMarginLeft: "Keystone Tiera Company, / Manuractuan and Pellishors",
            frontMarginRight: "Capraht 1900, bre B. L. Singless / Meadville, / St. Louis, Moo.",
            frontCaption: "12021-Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China"
        )
        let badMarginTitleJSON = """
        {"schemaVersion":1,"catalogNumber":"12021","seriesName":null,"titleOriginal":"Manuractuan and Pellishors","titleJa":"マヌラクタンとペリショアズ","captionSummaryJa":"天津のジョスベル。","locationOriginal":"Tien-Tsin, China","countryISO":"CN","dateRange":{"startYear":1900,"endYear":null,"circa":false,"basis":"Capraht 1900"},"publisher":{"name":"Keystone View Company","offices":["Meadville, Pa.," "St. Louis, Mo."],"patentOrCopyright":"Capraht 1900"},"subjects":["Tien-Tsin","China"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"Manuractuan and Pellishors","dateSpan":"1900","publisherSpan":"Keystone","locationSpan":"Tien-Tsin"}}
        """

        // 2次試行相当（requireTitleJaWhenTitlePresent = false）:
        // 配列内カンマ崩れ修復 + titleOriginal を FRONT_CAPTION からクリーン差し替え + 誤訳 titleJa をクリア
        let decoded = try ArchivalOCRMetadataDecoder.decodeAndValidate(
            rawOutput: badMarginTitleJSON,
            rawSourceHash: input.rawSourceHash(),
            sourceInput: input,
            requireTitleJaWhenTitlePresent: false
        )
        XCTAssertEqual(decoded.titleOriginal, "Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China")
        XCTAssertEqual(decoded.titleOriginalSource, "deterministic_front_caption_override")
        XCTAssertNil(decoded.titleJa)
        XCTAssertEqual(decoded.publisher?.offices, ["Meadville, Pa.", "St. Louis, Mo."])
        XCTAssertTrue(decoded.ocrCorrections.contains(where: { $0.contains("replaced margin text: Manuractuan and Pellishors") }))

        // 1次試行相当（Coordinator経由）: 誤流用検出でリトライを誘発し、修正後タイトルに合わせた titleJa を取得する
        let repairedJSON = """
        {"schemaVersion":1,"catalogNumber":"12021","seriesName":null,"titleOriginal":"Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China","titleJa":"1900年7月14日、連合軍に捕獲された天津の鐘","captionSummaryJa":"1900年、中国・天津で連合軍が捕獲した鐘の写真。","locationOriginal":"Tien-Tsin, China","countryISO":"CN","dateRange":{"startYear":1900,"endYear":null,"circa":false,"basis":"Capraht 1900"},"publisher":{"name":"Keystone View Company","offices":["Meadville, Pa.", "St. Louis, Mo."],"patentOrCopyright":"Capraht 1900"},"subjects":["Tien-Tsin","Joss Bell"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"12021-Joss Bell Captured July 14, 1900","dateSpan":"1900","publisherSpan":"Keystone","locationSpan":"Tien-Tsin, China"}}
        """
        let mock = MockLLMServer()
        mock.queuedResponses = [
            .success(StudioLLMGenerationResponse(text: badMarginTitleJSON)),
            .success(StudioLLMGenerationResponse(text: repairedJSON))
        ]
        let coordinator = StudioArchivalLLMCoordinator(server: mock)
        let res = await coordinator.extractArchivalMetadata(from: input)
        XCTAssertEqual(res.strategy, .constrainedRetry)
        XCTAssertEqual(res.metadata.titleOriginal, "Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China")
        XCTAssertEqual(res.metadata.titleJa, "1900年7月14日、連合軍に捕獲された天津の鐘")
        XCTAssertEqual(mock.requests.count, 2)
        XCTAssertTrue(mock.requests[1].userPrompt.contains("came from FRONT_MARGIN"))
    }

    func testExtractCleanTitleHandlesLeadingCopyrightAndCatalogNumberPatterns() {
        // 1s45718u パターン: 先頭 COPYRIGHT + 社名 + 番号
        let galveston = ArchivalOCRMetadataDecoder.extractCleanTitleFromFrontCaption(
            "COPYRIGHT 190D M.GRAVES PHILA 5441 Galveston Flood. Sept.. 1900. Commissary Dent."
        )
        XCTAssertEqual(galveston, "Galveston Flood. Sept.. 1900. Commissary Dent.")

        // 1s47044u パターン: 先頭番号 586-d. + 末尾 Copyright 句
        let dewey = ArchivalOCRMetadataDecoder.extractCleanTitleFromFrontCaption(
            "586-d. Admiral Dewey in the Parade at St, Louis, May sth, 1900. Copyright, 190o, by C. L. Wasson."
        )
        XCTAssertEqual(dewey, "Admiral Dewey in the Parade at St, Louis, May sth, 1900.")

        // 1s47955u パターン: 先頭番号 12021-
        let jossBell = ArchivalOCRMetadataDecoder.extractCleanTitleFromFrontCaption(
            "12021-Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China"
        )
        XCTAssertEqual(jossBell, "Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China")

        // 削りすぎて空になりそうな文字列は元文字列を安全に保持する
        let onlyCopyright = ArchivalOCRMetadataDecoder.extractCleanTitleFromFrontCaption("Copyright 1900")
        XCTAssertEqual(onlyCopyright, "Copyright 1900")

        // ラベル付きテキストの往復分解
        let original = ArchivalOCRInput(
            frontMarginLeft: "Keystone View Company",
            frontMarginRight: "Meadville, Pa.",
            frontTopCenter: "42",
            frontCaption: "(42) Kiyomizu Temple, Kyoto."
        )
        let parsed = ArchivalOCRInput.parseLabeledText(original.formattedLabeledText())
        XCTAssertEqual(parsed, original)
    }

    func testMarginBorrowingGuardNegativeCasesNeverOverwriteLegitimateTitles() throws {
        // ネガティブ 1: 正当に FRONT_CAPTION と一致しているタイトルは上書きしない
        let input1 = ArchivalOCRInput(
            frontMarginLeft: "Keystone Tiera Company, / Manuractuan and Pellishors",
            frontCaption: "12021-Joss Bell Captured July 14, 1900, by Allied Forces, Tien-Tsin, China"
        )
        let validJSON1 = """
        {"schemaVersion":1,"titleOriginal":"Joss Bell Captured July 14, 1900","titleJa":"1900年7月14日捕獲のジョス・ベル","countryISO":"CN","dateRange":{"startYear":1900,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Keystone View Company","offices":[],"patentOrCopyright":null},"subjects":[],"ocrCorrections":[],"evidence":{}}
        """
        let decoded1 = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: validJSON1, sourceInput: input1)
        XCTAssertEqual(decoded1.titleOriginal, "Joss Bell Captured July 14, 1900")
        XCTAssertEqual(decoded1.titleOriginalSource, "llm")
        XCTAssertEqual(decoded1.titleJa, "1900年7月14日捕獲のジョス・ベル")

        // ネガティブ 2: 出版社名と重複していても FRONT_CAPTION 自体に含まれる正当なタイトルは上書きしない
        let input2 = ArchivalOCRInput(
            frontMarginLeft: "Underwood & Underwood, Publishers.",
            frontCaption: "Underwood & Underwood Pavilion at the World's Fair, 1904."
        )
        let validJSON2 = """
        {"schemaVersion":1,"titleOriginal":"Underwood & Underwood Pavilion","titleJa":"アンダーウッド＆アンダーウッド・パビリオン","countryISO":"US","dateRange":{"startYear":1904,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Underwood & Underwood","offices":[],"patentOrCopyright":null},"subjects":[],"ocrCorrections":[],"evidence":{}}
        """
        let decoded2 = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: validJSON2, sourceInput: input2)
        XCTAssertEqual(decoded2.titleOriginal, "Underwood & Underwood Pavilion")
        XCTAssertEqual(decoded2.titleOriginalSource, "llm")
    }

    func testStorageBytesAndDownloadProgressFormatConsistency() {
        XCTAssertEqual(StudioLanguageModel.formatStorageBytes(3_199_664_784), "3.20 GB")
        XCTAssertEqual(StudioLanguageModel.formatStorageBytes(1_110_000_000), "1.11 GB")
        XCTAssertEqual(StudioLanguageModel.formatStorageBytes(0), "0 KB")
        XCTAssertEqual(StudioLanguageModel.formatStorageBytes(-10), "0 KB")
        XCTAssertEqual(StudioLanguageModel.formatStorageBytes(512_000_000), "512.0 MB")

        XCTAssertEqual(
            StudioLanguageModel.formatDownloadProgress(
                downloadedBytes: 1_850_000_000,
                totalBytes: 3_199_664_784,
                bytesPerSecond: 14_200_000,
                isJapanese: true
            ),
            "1.85 / 3.20 GB (58%)・14.2 MB/s"
        )
        XCTAssertEqual(
            StudioLanguageModel.formatDownloadProgress(
                downloadedBytes: 1_850_000_000,
                totalBytes: 3_199_664_784,
                bytesPerSecond: 0,
                isJapanese: false
            ),
            "1.85 / 3.20 GB (58%)"
        )
    }

    func testJSONParserPreservesEscapedQuotesWithCommasAndRepairsMalformedArrayCommas() throws {
        // (a) 文字列値の中にカンマ＋エスケープ引用符を含む正常 JSON が、素パース優先により無傷で通ること
        let validEscapedJSON = #"""
        {"schemaVersion":1,"catalogNumber":"42","seriesName":null,"titleOriginal":"Inscription \"Peace,\" \"Hope\" at Kyoto","titleJa":"京都の「平和」「希望」の銘文","captionSummaryJa":"説明文 \"A,\" \"B\" を含む。","locationOriginal":"Kyoto, Japan","countryISO":"JP","dateRange":{"startYear":1904,"endYear":null,"circa":false,"basis":"Copyright 1904"},"publisher":{"name":"Underwood & Underwood","offices":["New York","London"],"patentOrCopyright":null},"subjects":["Kyoto"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"\"Peace,\" \"Hope\"","dateSpan":"1904","publisherSpan":"Underwood","locationSpan":"Kyoto"}}
        """#
        // 素パース前に sanitizeRawJSON がエスケープ引用符を破壊していないこと
        let sanitized = ArchivalOCRMetadataDecoder.sanitizeRawJSON(validEscapedJSON)
        XCTAssertTrue(sanitized.contains(#"\"Peace,\" \"Hope\""#))

        let decodedValid = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: validEscapedJSON)
        XCTAssertEqual(decodedValid.titleOriginal, #"Inscription "Peace," "Hope" at Kyoto"#)
        XCTAssertEqual(decodedValid.captionSummaryJa, #"説明文 "A," "B" を含む。"#)

        // (b) ["foo," "bar"] のような配列内カンマ崩れ JSON が、素パース失敗後のフォールバック修復で通ること
        let malformedArrayJSON = #"""
        {"schemaVersion":1,"catalogNumber":null,"seriesName":null,"titleOriginal":"Sample View","titleJa":"サンプル風景","captionSummaryJa":"説明。","locationOriginal":"Meadville, Pa.","countryISO":"US","dateRange":{"startYear":1900,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Keystone View Company","offices":["foo," "bar"],"patentOrCopyright":null},"subjects":["foo," "bar"],"languageDetected":"en","ocrCorrections":[],"evidence":{}}
        """#
        let decodedRepaired = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: malformedArrayJSON)
        XCTAssertEqual(decodedRepaired.publisher?.offices, ["foo", "bar"])
        XCTAssertEqual(decodedRepaired.subjects, ["foo", "bar"])
    }
}

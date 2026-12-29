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

    // MARK: - Phase B (Step 1): Verso Rules, Catalog List, Institutional Noise & Pass 2 Chunking

    func testPass1Rule5ThreeTierTitleExtractionAndCatalogListGuard() throws {
        // 1) FRONT_CAPTION 非空 -> 表面優先
        let frontInput = ArchivalOCRInput(
            frontMarginLeft: "Keystone View Company",
            frontCaption: "16648 The Full Moon",
            versoBody: "16648\nTHE FULL MOON\nThis stereograph shows clearly that the moon is an almost perfect sphere."
        )
        let frontJSON = """
        {"schemaVersion":1,"catalogNumber":"16648","seriesName":null,"titleOriginal":"The Full Moon","titleJa":"満月","captionSummaryJa":"満月の立体写真。","locationOriginal":null,"countryISO":null,"dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Keystone View Company","offices":[],"patentOrCopyright":null},"subjects":["Full Moon"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"16648 The Full Moon","dateSpan":null,"publisherSpan":"Keystone View Company","locationSpan":null}}
        """
        let decodedFront = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: frontJSON, sourceInput: frontInput)
        XCTAssertEqual(decodedFront.titleOriginal, "The Full Moon")
        XCTAssertEqual(decodedFront.titleJa, "満月")

        // 2) FRONT_CAPTION 空 かつ VERSO_BODY 非空（E. Anthony 貼付紙ラベル・非一覧表）-> 裏面タイトル抽出可
        let versoLabelInput = ArchivalOCRInput(
            frontCaption: "",
            versoBody: """
            ANTHONY'S INSTANTANEOUS VIEWS, No. 433.
            FOURTH OF JULY IN AND ABOUT NEW YORK.
            The Highlanders marching in Tryon Row, July 4th, 1860.
            Published by E. Anthony, 501 Broadway, New-York.
            """
        )
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isLikelyCatalogList(versoLabelInput.versoBody))
        let versoLabelJSON = """
        {"schemaVersion":1,"catalogNumber":"433","seriesName":"Anthony's Instantaneous Views","titleOriginal":"The Highlanders marching in Tryon Row, July 4th, 1860","titleJa":"1860年7月4日、トライオン・ロウを行進するハイランダーズ","captionSummaryJa":"1860年独立記念日にニューヨークを行進する兵士たち。","locationOriginal":"New York","countryISO":"US","dateRange":{"startYear":1860,"endYear":null,"circa":false,"basis":"July 4th, 1860"},"publisher":{"name":"E. Anthony","offices":["501 Broadway, New-York"],"patentOrCopyright":null},"subjects":["Fourth of July","New York"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"The Highlanders marching in Tryon Row","dateSpan":"July 4th, 1860","publisherSpan":"E. Anthony","locationSpan":"New York"}}
        """
        let decodedLabel = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: versoLabelJSON, sourceInput: versoLabelInput)
        XCTAssertEqual(decodedLabel.titleOriginal, "The Highlanders marching in Tryon Row, July 4th, 1860")
        XCTAssertEqual(decodedLabel.titleJa, "1860年7月4日、トライオン・ロウを行進するハイランダーズ")
        XCTAssertEqual(decodedLabel.catalogNumber, "433")

        // 3) FRONT_CAPTION 空 かつ VERSO_BODY がシリーズ一覧表 -> titleOriginal/titleJa のみ強制 nil、seriesName/publisher/location/countryISO は保持
        let numberedCatalogVerso = """
        Catskill Mountain Scenery.
        FIRST SERIES.
        200 Mountain House.
        201 Laurel House.
        202 Cauterskill Falls.
        203 Cauterskill Fall, (Upper Fall.)
        204 “ “ from above the Steps.
        The subject published on this Card is underlined.
        PHOTOGRAPHED BY J. LOEFFLER, Tompkinsville, Staten Island, N. Y.
        """
        let catalogInput = ArchivalOCRInput(frontCaption: "", versoBody: numberedCatalogVerso)
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isLikelyCatalogList(numberedCatalogVerso))
        let wrongCatalogJSON = """
        {"schemaVersion":1,"catalogNumber":null,"seriesName":"Catskill Mountain Scenery - First Series","titleOriginal":"Mountain House","titleJa":"マウンテン・ハウス","captionSummaryJa":"キャッツキル山地のシリーズ目録。","locationOriginal":"Catskill Mountains, New York","countryISO":"US","dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"J. Loeffler","offices":["Tompkinsville, Staten Island, N. Y."],"patentOrCopyright":null},"subjects":["Catskill Mountains"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"200 Mountain House.","dateSpan":null,"publisherSpan":"J. LOEFFLER","locationSpan":"Catskill Mountain"}}
        """
        let decodedCatalog = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: wrongCatalogJSON, sourceInput: catalogInput)
        XCTAssertNil(decodedCatalog.titleOriginal)
        XCTAssertNil(decodedCatalog.titleJa)
        XCTAssertEqual(decodedCatalog.seriesName, "Catskill Mountain Scenery - First Series")
        XCTAssertEqual(decodedCatalog.publisher?.name, "J. Loeffler")
        XCTAssertEqual(decodedCatalog.locationOriginal, "Catskill Mountains, New York")
        XCTAssertEqual(decodedCatalog.countryISO, "US")

        // 4) FRONT_CAPTION・VERSO_BODY 両方空（マージンのみ）-> マージン語が混入しても titleOriginal/titleJa を強制 nil
        let marginsOnlyInput = ArchivalOCRInput(
            frontMarginLeft: "Underwood & Underwood, Publishers.",
            frontMarginRight: "New York, London, Toronto-Canada."
        )
        let wrongMarginJSON = """
        {"schemaVersion":1,"catalogNumber":null,"seriesName":null,"titleOriginal":"Underwood & Underwood, Publishers","titleJa":"アンダーウッド出版社","captionSummaryJa":null,"locationOriginal":null,"countryISO":null,"dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Underwood & Underwood","offices":["New York"],"patentOrCopyright":null},"subjects":[],"languageDetected":"en","ocrCorrections":[],"evidence":{}}
        """
        let decodedMarginsOnly = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: wrongMarginJSON, sourceInput: marginsOnlyInput)
        XCTAssertNil(decodedMarginsOnly.titleOriginal)
        XCTAssertNil(decodedMarginsOnly.titleJa)
        XCTAssertEqual(decodedMarginsOnly.publisher?.name, "Underwood & Underwood")
    }

    func testUnnumberedMultiColumnCatalogListWithDittoMarksDetection() {
        let unnumberedThreeColVerso = """
        STEREOSCOPIC VIEWS, PROVINCETOWN, MASS.
        Provincetown, from High Pole Hill.
        “ “ from Mt. Gilboa.
        “ “ from Steamboat wharf.
        “ “ from Miller's Hill.
        Pilgrim House.
        Centenary Church.
        Masonic Hall.
        Sun Fish.
        Mackerel.
        Steamboat Wharf.
        Finback Whale.
        “ Whale, cutting off Blubber.
        “ Whale, and Boat.
        Blackfish, (fourteen different views.)
        F. Percy Goss, Printer.
        """
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isLikelyCatalogList(unnumberedThreeColVerso))

        // 通常の散文解説裏面は誤爆しないこと
        let normalProseVerso = """
        27828
        THE NEW AGE IN COPENHAGEN—GRUNDTVIGS CHURCH
        In the northwestern part of the city of Copenhagen, between Bispebjerg Cemetery and the Bispebjerg Hospital grounds lies a community of homes from the center of which is rising this modern structure, the New Church, one of the architectural attractions of Europe and of Copenhagen.
        Copyright by Keystone View Company
        """
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isLikelyCatalogList(normalProseVerso))
    }

    func testMuseumAccessionNumbersAndLibraryStampsExcludedWithoutHarmingOriginalCatalogNumbers() throws {
        // アクセッション番号判定
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("84.XC.729."))
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("84.XC.979 1 0 2 8"))
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("84.XC.1158.398"))
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("433"))
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("No. 433"))
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("27828"))
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isMuseumAccessionNumber("P189"))

        // 図書館スタンプ判定
        XCTAssertTrue(ArchivalVersoTextPreprocessor.isInstitutionalLibraryStamp("Glencoe Public Library"))
        XCTAssertFalse(ArchivalVersoTextPreprocessor.isInstitutionalLibraryStamp("Keystone View Company"))

        // decodeAndValidate ポストバリデーション：アクセッション番号・図書館スタンプを除去
        let pollutedJSON = """
        {"schemaVersion":1,"catalogNumber":"84.XC.979 1 0 2 8","seriesName":null,"titleOriginal":"The New Age in Copenhagen","titleJa":"コペンハーゲンの新時代","captionSummaryJa":"説明。","locationOriginal":"Glencoe Public Library","countryISO":"DK","dateRange":{"startYear":1928,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"Glencoe Public Library","offices":[],"patentOrCopyright":null},"subjects":["Copenhagen"],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":"The New Age in Copenhagen","dateSpan":null,"publisherSpan":"Glencoe Public Library","locationSpan":"Glencoe Public Library"}}
        """
        let cleaned = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: pollutedJSON)
        XCTAssertNil(cleaned.catalogNumber)
        XCTAssertNil(cleaned.publisher)
        XCTAssertNil(cleaned.locationOriginal)

        // ルールベースパーサー：アクセッション番号を除外して本来の No. 433 を抽出
        let anthonyInput = ArchivalOCRInput(
            versoBody: """
            ANTHONY'S INSTANTANEOUS VIEWS, No. 433. 84.XC.979 1 0 2 8
            FOURTH OF JULY IN AND ABOUT NEW YORK.
            The Highlanders marching in Tryon Row, July 4th, 1860.
            Glencoe Public Library
            """
        )
        let ruleParsed = RuleBasedArchivalOCRParser.parse(anthonyInput)
        XCTAssertEqual(ruleParsed.catalogNumber, "433")
        XCTAssertEqual(ruleParsed.dateRange?.startYear, 1860)
        XCTAssertNotNil(ruleParsed.titleOriginal)
        XCTAssertFalse(ruleParsed.titleOriginal?.contains("84.XC.979") ?? true)
    }

    func testKeystoneSixLanguageTitleBandWithCyrillicIsStrippedBeforePass2() {
        let underwoodVerso = """
        You are looking north from a point almost three hundred feet above the Tennessee River; it is a part of the great Moccasin Bend.
        The battlefield of Chickamauga, where more than thirty-three thousand brave men died in '63, is only about seven miles distant at your right.
        From Descriptive Bulletin No. 4, copyrighted, 1904, by Underwood & Underwood.

        Confederate Signal Station, Lookout Mt., Chattanooga, Tenn.
        Station à signales Confédérés, Mont Lookout, Chattanooga, Tenn.
        Signalstation der Konföderierten, Lookout Mountain, Chattanooga, Tennessee.
        Estación de señales Confederada, Monte Lookout, Chattanooga, Tenn.
        Gemensam Signalstation, Lookout Mt., Chattanooga, Tenn.
        Сигнальная станція конфедератной арміи; Чатануга, Тенн.
        84.XC.1158.147
        """

        let filtered = ArchivalVersoTextPreprocessor.filterForTranslation(underwoodVerso)
        XCTAssertTrue(filtered.primaryBody.contains("Tennessee River"))
        XCTAssertTrue(filtered.primaryBody.contains("Chickamauga"))
        XCTAssertFalse(filtered.primaryBody.contains("Сигнальная"))
        XCTAssertFalse(filtered.primaryBody.contains("Station à signales"))
        XCTAssertFalse(filtered.primaryBody.contains("84.XC.1158.147"))
        XCTAssertNotNil(filtered.strippedMultilingualBand)
        XCTAssertTrue(filtered.strippedMultilingualBand?.contains("Сигнальная") ?? false)
        XCTAssertFalse(filtered.strippedInstitutionalNoise.isEmpty)
        XCTAssertTrue(ArchivalTranslationQualityChecker.detectUnexpectedScripts(in: filtered.primaryBody).isEmpty)
    }

    func testPass2LongTextTwoChunkSplittingAndCombinedUnexpectedScriptCheck() async throws {
        XCTAssertEqual(ArchivalOCRPromptBuilder.pass2MaxOutputTokens, 2048)

        // 2,200 文字超の複数段落テキストが 2 チャンクに分割されること
        let para1 = String(repeating: "This historical stereoview shows the ancient wooden bridge across the river in great detail. ", count: 16)
        let para2 = String(repeating: "Crowds of travelers and merchants gathered along the embankment during the autumn festival of 1904. ", count: 16)
        let longText = para1 + "\n\n" + para2
        XCTAssertGreaterThan(longText.count, 2200)

        let chunks = ArchivalVersoTextPreprocessor.splitForPass2IfNeeded(longText, maxCharsPerChunk: 2200)
        XCTAssertEqual(chunks.count, 2)
        XCTAssertTrue(chunks[0].contains("ancient wooden bridge"))
        XCTAssertTrue(chunks[1].contains("autumn festival"))

        // モックサーバーで 2 チャンク実行・結合・結合後 Unicode スクリプト検出を検証
        actor RecordingMockLLMServer: StudioLLMServing {
            var receivedPrompts: [String] = []
            private let responses: [String]
            private var index = 0

            init(responses: [String]) {
                self.responses = responses
            }

            func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse {
                receivedPrompts.append(request.userPrompt)
                let out = index < responses.count ? responses[index] : "翻訳結果"
                index += 1
                return StudioLLMGenerationResponse(text: out, elapsedSeconds: 0.25)
            }

            func warmUp(modelPath: String, cacheDir: String, maxNumTokens: Int, timeoutSeconds: Double) async throws -> Double { 0.0 }
            func cancelCurrentGeneration() async {}
            func terminate() async {}
            nonisolated func terminateImmediatelySync() {}
        }

        let mock = RecordingMockLLMServer(responses: [
            "この歴史的なステレオ写真は川に架かる古い木橋を詳細に捉えています。",
            "1904年の秋祭りでは多くの旅人と商人が堤防に集まりました（テスト混入: Сигнальная）。"
        ])
        let coordinator = StudioArchivalLLMCoordinator(server: mock)
        let result = try await coordinator.translateText(longText)

        let prompts = await mock.receivedPrompts
        XCTAssertEqual(prompts.count, 2)
        XCTAssertTrue(result.translatedJapanese.contains("古い木橋"))
        XCTAssertTrue(result.translatedJapanese.contains("1904年の秋祭り"))
        XCTAssertEqual(result.elapsedSeconds, 0.5, accuracy: 0.001)
        XCTAssertEqual(result.unexpectedScripts.map(\.scriptName), ["Cyrillic"])
    }

    // MARK: - Phase B (Step 3b): Pass 1 Preprocessor, Noise Removal, Catalog Compression & Prose Heading Guard

    func testPrepareForPass1StripsMultilingualBandNoiseAndTrimsLongVersoWithEnglishTitlePreserved() {
        let longBody = String(repeating: "You are looking north from Lookout Mountain across the Tennessee River and Moccasin Bend. ", count: 22)
        let fullVerso = """
        \(longBody)
        From Descriptive Bulletin No. 4, copyrighted, 1904, by Underwood & Underwood.

        Confederate Signal Station, Lookout Mt., Chattanooga, Tenn.
        Station à signales Confédérés, Mont Lookout, Chattanooga, Tenn.
        Signalstation der Konföderierten, Lookout Mountain, Chattanooga, Tennessee.
        Estación de señales Confederada, Monte Lookout, Chattanooga, Tenn.
        Gemensam Signalstation, Lookout Mt., Chattanooga, Tenn.
        Сигнальная станція конфедератной арміи; Чатануга, Тенн.
        84.XC.1158.147
        Glencoe Public Library
        """

        let prepared = ArchivalVersoTextPreprocessor.prepareForPass1(fullVerso, maxChars: 1400)
        XCTAssertLessThanOrEqual(prepared.count, 1400)
        // キリル文字・他言語帯・アクセッション番号・図書館スタンプは除去
        XCTAssertFalse(prepared.contains("Сигнальная"))
        XCTAssertFalse(prepared.contains("Station à signales"))
        XCTAssertFalse(prepared.contains("84.XC.1158.147"))
        XCTAssertFalse(prepared.contains("Glencoe Public Library"))
        // 帯先頭の英語タイトル行は保全
        XCTAssertTrue(prepared.contains("Confederate Signal Station, Lookout Mt., Chattanooga, Tenn."))
    }

    func testPrepareForPass1StripsAccessionNumberBeforeLLMWhilePreservingNo433AndCompressesCatalogList() {
        // 3484daa5: 84.XC.979 1 0 2 8 が除去され No. 433. が保全されること
        let anthonyVerso = """
        ANTHONY'S INSTANTANEOUS VIEWS. 84.XC.979 1 0 2 8
        No. 433.
        FOURTH OF JULY IN AND ABOUT NEW YORK.
        The Highlanders marching in Tryon Row, July 4th, 1860.
        Published by E. Anthony, 501 Broadway, New-York.
        """
        let preparedAnthony = ArchivalVersoTextPreprocessor.prepareForPass1(anthonyVerso)
        XCTAssertFalse(preparedAnthony.contains("84.XC.979"))
        XCTAssertTrue(preparedAnthony.contains("No. 433"))
        XCTAssertTrue(preparedAnthony.contains("E. Anthony"))

        // 7b571e1a / abb87c33: 一覧表が安全圧縮され奥付が保全されること
        var catalogLines = ["STEREOSCOPIC VIEWS, PROVINCETOWN, MASS."]
        for i in 1...35 {
            catalogLines.append("View Point \(i), Provincetown.")
        }
        catalogLines.append("F. Percy Goss, Printer.")
        let catalogVerso = catalogLines.joined(separator: "\n")
        let preparedCatalog = ArchivalVersoTextPreprocessor.prepareForPass1(catalogVerso)
        XCTAssertTrue(preparedCatalog.contains("STEREOSCOPIC VIEWS, PROVINCETOWN, MASS."))
        XCTAssertTrue(preparedCatalog.contains("catalog list items omitted"))
        XCTAssertTrue(preparedCatalog.contains("F. Percy Goss, Printer."))
        XCTAssertLessThan(preparedCatalog.count, catalogVerso.count / 2)
    }

    func testRuleBasedParserRejectsTruncatedProseLineAsTitleAndCapsOCRCorrections() throws {
        // 散文の途中切れ（"You are looking ne"）を原題に誤採用せず nil（または明確な見出し行のみ採用）にする
        let proseOnlyInput = ArchivalOCRInput(
            versoBody: """
            You are looking ne
            forth, from a point almost three hundred feet above the Tennessee River.
            """
        )
        let parsedProse = RuleBasedArchivalOCRParser.parse(proseOnlyInput)
        XCTAssertNil(parsedProse.titleOriginal)

        // decodeAndValidate が冗長な ocrCorrections（20 件）を最大 5 件へトリムすること
        let twentyFixes = (1...20).map { "\"w\($0) -> f\($0)\"" }.joined(separator: ",")
        let verboseJSON = """
        {"schemaVersion":1,"catalogNumber":null,"seriesName":"Provincetown Views","titleOriginal":null,"titleJa":null,"captionSummaryJa":"説明。","locationOriginal":"Provincetown, Mass.","countryISO":"US","dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":"F. Percy Goss","offices":[],"patentOrCopyright":null},"subjects":["Provincetown"],"languageDetected":"en","ocrCorrections":[\(twentyFixes)],"evidence":{}}
        """
        let decoded = try ArchivalOCRMetadataDecoder.decodeAndValidate(rawOutput: verboseJSON)
        XCTAssertLessThanOrEqual(decoded.ocrCorrections.count, 5)
    }

    // MARK: - Step 2: MLDrift Vision GPU Marker, Mode-Switch Isolation, Diplomatic/Visual Parsers & FoundationModels 3-Tier Fallback

    func testVisionGPUMarkerRequiresBothNPUAndAllThreeMLDriftFilesAndDetectsOSChange() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("VisionGPUMarkerTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let model = StudioLanguageModel.gemma4E2BCoreAI32K
        let expected = StudioLanguageModelWarmupMarker.currentEnvironment(
            for: model,
            osBuildVersion: "Version 27.2.1 (Build 26B131)",
            chipModel: "Apple M4"
        )

        // 1. NPU キャッシュ（text_only）のみ存在
        let coreAIDir = tmp.appendingPathComponent("litert_coreai_cache_abc123", isDirectory: true)
        try FileManager.default.createDirectory(at: coreAIDir, withIntermediateDirectories: true)
        try Data("mlirb".utf8).write(to: coreAIDir.appendingPathComponent("main.mlirb"))
        try expected.write(to: tmp)

        XCTAssertTrue(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: tmp, expected: expected))
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: expected))

        // 2. Vision GPU マーカーだけ書いても 3 種物理キャッシュ欠落なら false
        try expected.writeVisionGPUMarker(to: tmp)
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: expected))

        // 3. 2 ファイルのみ＋1 ファイル欠落または 0 バイトなら false
        let wURL = tmp.appendingPathComponent("model.vision_encoder_123_mldrift_weight_cache.bin")
        let pURL = tmp.appendingPathComponent("model.vision_encoder_123_mldrift_program_cache.bin")
        let aURL = tmp.appendingPathComponent("model_123.vision_adapter.xnnpack_cache")
        try Data([0x01, 0x02]).write(to: wURL)
        try Data([0x03, 0x04]).write(to: pURL)
        try Data().write(to: aURL) // 0 バイトは無効
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: expected))

        // 4. 3 種すべて非空なら true（かつ text_only マーカーもそのまま有効）
        try Data([0x05, 0x06]).write(to: aURL)
        XCTAssertTrue(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: tmp, expected: expected))
        XCTAssertTrue(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: expected))

        // 5. OS 更新（別 Build）では両方とも無効化され再生成フローへ戻る
        let nextOS = StudioLanguageModelWarmupMarker.currentEnvironment(
            for: model,
            osBuildVersion: "Version 27.3.0 (Build 26C57)",
            chipModel: "Apple M4"
        )
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isWarmupCacheValid(in: tmp, expected: nextOS))
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: nextOS))

        // 6. NPU キャッシュフォルダが消えた場合、MLDrift が残っていても Vision GPU 総合有効性は false
        try FileManager.default.removeItem(at: coreAIDir)
        XCTAssertFalse(StudioLanguageModelWarmupMarker.isVisionGPUWarmupCacheValid(in: tmp, expected: expected))
    }

    func testLifecycleControllerModeSwitchForcesShutdownBeforeReWarmUpAndEvictsVisionGPU() async throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("LifecycleVisionSwitchTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let model = StudioLanguageModel.gemma4E2BCoreAI32K
        let modelURL = model.defaultModelFileURL(createParentIfMissing: true, overrideAppSupportBaseURL: tmp)
        try Data("stub".utf8).write(to: modelURL)

        actor ModeTrackingServer: StudioLLMServing {
            var events: [String] = []
            func warmUp(modelPath: String, cacheDir: String, maxNumTokens: Int, timeoutSeconds: Double) async throws -> Double {
                events.append("warmUp:nil:nil")
                return 0.01
            }
            func warmUp(
                modelPath: String,
                cacheDir: String,
                maxNumTokens: Int,
                visionBackend: String?,
                maxVisionTokens: Int?,
                timeoutSeconds: Double
            ) async throws -> Double {
                events.append("warmUp:\(visionBackend ?? "nil"):\(maxVisionTokens.map(String.init) ?? "nil")")
                return 0.01
            }
            func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse {
                events.append("generate:img=\(request.imagePath != nil)")
                if request.imagePath != nil {
                    return StudioLLMGenerationResponse(
                        text: "Antient Publick Ruins\n\n**Rubber Stamp Text:**\nARCHIVES 1894",
                        elapsedSeconds: 0.05
                    )
                }
                return StudioLLMGenerationResponse(
                    text: "{\"schemaVersion\":1,\"titleOriginal\":\"Test Card\",\"titleJa\":\"テストカード\",\"captionSummaryJa\":\"解説。\",\"subjects\":[\"test\"],\"ocrCorrections\":[],\"evidence\":{}}",
                    elapsedSeconds: 0.02
                )
            }
            func cancelCurrentGeneration() async {}
            func terminate() async { events.append("terminate") }
            nonisolated func terminateImmediatelySync() {}
        }

        let server = ModeTrackingServer()
        let controller = StudioLLMLifecycleController(
            server: server,
            model: model,
            preferredAppFolder: "ViewStereo",
            idleUnloadSeconds: 300,
            monitorMemoryPressure: false,
            overrideAppSupportBaseURL: tmp
        )

        // 1. textOnly 起動 → 連続 textOnly は再利用（terminate なし）
        _ = try await controller.extractArchivalMetadata(from: ArchivalOCRInput(frontCaption: "Test Card"))
        _ = try await controller.extractArchivalMetadata(from: ArchivalOCRInput(frontCaption: "Test Card 2"))

        // 2. visionGPU へ切替 → 必ず terminate → warmUp:gpu:280 の順で再起動
        let dip = try await controller.transcribeDiplomaticFromImage(imagePath: "/tmp/card_back.jpg")
        XCTAssertEqual(dip.diplomaticText, "Antient Publick Ruins")
        XCTAssertEqual(dip.stampText, "ARCHIVES 1894")
        let modeAfterVision = await controller.activeVisionMode
        XCTAssertEqual(modeAfterVision, .visionGPU)

        // 3. Vision GPU 常駐時は 24GB 以上機＋連続併用モード（600 MB 推定）でも高負荷前に必ず退避する
        let evicted = await controller.evictForHeavyWorkload(
            estimatedBytes: 600 * 1024 * 1024,
            releaseAfterGeneration: false,
            physicalMemoryBytes: 32 * 1024 * 1024 * 1024
        )
        XCTAssertTrue(evicted)

        // 4. 再度 textOnly 起動
        _ = try await controller.extractArchivalMetadata(from: ArchivalOCRInput(frontCaption: "Test Card 3"))

        let events = await server.events
        XCTAssertEqual(events, [
            "warmUp:nil:nil",
            "generate:img=false",
            "generate:img=false",
            "terminate",
            "warmUp:gpu:280",
            "generate:img=true",
            "terminate",
            "warmUp:nil:nil",
            "generate:img=false"
        ])
    }

    func testDiplomaticAndVisualTagParsersPreserveArchaicSpellingAndParseUnmarkedJSON() throws {
        // Diplomatic 翻刻パーサー：旧綴り 6 語を 1 文字も改変せずスタンプを分離
        let rawDiplomatic = """
        No. 482. — THE ANTIENT RUINS OF PALMYRA.
        Published for the Publick Exhibition — shew, chuse, shewn, connexion.

        **Rubber Stamp Text:**
        PUBLICK ARCHIVE COLLECTION NO. 1894-B
        """
        let dip = StudioArchivalVisionPrompts.parseDiplomaticResponse(rawDiplomatic, elapsedSeconds: 0.98)
        XCTAssertTrue(dip.diplomaticText.contains("ANTIENT"))
        XCTAssertTrue(dip.diplomaticText.contains("Publick"))
        XCTAssertTrue(dip.diplomaticText.contains("shew, chuse, shewn, connexion"))
        XCTAssertEqual(dip.stampText, "PUBLICK ARCHIVE COLLECTION NO. 1894-B")

        let noStamp = StudioArchivalVisionPrompts.parseDiplomaticResponse(
            "Antient inscription.\n\n**Rubber Stamps:**\nNone identified."
        )
        XCTAssertEqual(noStamp.diplomaticText, "Antient inscription.")
        XCTAssertNil(noStamp.stampText)

        // 無銘カード視覚解析 JSON パーサー（コードフェンス＋重複タグ排除＋uncertain 既定値）
        let rawVisual = """
        ```json
        {
          "subject_description_en": "A sepia stereograph showing a crowd before a classical columned facade.",
          "subject_description_ja": "古典列柱建築の前の群衆を写したセピア調のステレオ写真。",
          "iptc_keywords": ["stereograph", "crowd", "Crowd", "architecture"],
          "estimated_era": "Late 19th century (1880s-1900s), uncertainty: Moderate",
          "estimated_region": "",
          "confidence_notes": "No legible signage."
        }
        ```
        """
        let parsed = try StudioArchivalVisionPrompts.parseVisualTagResponse(rawVisual, elapsedSeconds: 1.5)
        XCTAssertTrue(parsed.subjectDescriptionEn.contains("classical columned facade"))
        XCTAssertTrue(parsed.subjectDescriptionJa.contains("古典列柱建築"))
        XCTAssertEqual(parsed.iptcKeywords, ["stereograph", "crowd", "architecture"])
        XCTAssertEqual(parsed.estimatedRegion, "uncertain")
        XCTAssertEqual(parsed.confidenceNotes, "No legible signage.")

        // 末尾切れ不完全 JSON は明示エラー
        XCTAssertThrowsError(try StudioArchivalVisionPrompts.parseVisualTagResponse("```json\n{\"subject_description_en\": \"cut off"))
    }

    func testFoundationModelsServerHandlesAvailableModelNotReadyContextOverflowAndGuardrailBranches() async {
        final class MockFMBackend: FoundationModelsBackendProviding, @unchecked Sendable {
            private let lock = NSLock()
            var status: FoundationModelsBackendAvailability
            var limit: Int
            var estimatedTokens: Int
            var outcome: Result<String, Error>
            private(set) var respondCalls: Int = 0

            init(
                status: FoundationModelsBackendAvailability,
                limit: Int = 4096,
                estimatedTokens: Int = 512,
                outcome: Result<String, Error>
            ) {
                self.status = status
                self.limit = limit
                self.estimatedTokens = estimatedTokens
                self.outcome = outcome
            }

            func availability() -> FoundationModelsBackendAvailability { status }
            func contextSize() -> Int { limit }
            func estimateInputTokens(systemPrompt: String, userPrompt: String) async throws -> Int { estimatedTokens }
            func respond(systemPrompt: String, userPrompt: String, maxOutputTokens: Int) async throws -> String {
                lock.withLock { respondCalls += 1 }
                return try outcome.get()
            }
        }

        let input = ArchivalOCRInput(
            frontMarginLeft: "Underwood & Underwood",
            frontCaption: "Confederate Signal Station, Lookout Mt., Chattanooga, Tenn.",
            versoBody: "When the Chattanooga campaign began (August 1863) the forces occupied Lookout Mountain."
        )
        let validJSON = """
        {"schemaVersion":1,"catalogNumber":"5745","seriesName":null,"titleOriginal":"Confederate Signal Station, Lookout Mt., Chattanooga, Tenn.","titleJa":"ルックアウト山の南軍信号所","captionSummaryJa":"南北戦争チャタヌーガ戦役の解説。","locationOriginal":"Chattanooga, Tenn.","countryISO":"US","dateRange":{"startYear":1863,"endYear":1863,"circa":false,"basis":"text"},"publisher":{"name":"Underwood & Underwood","offices":[],"patentOrCopyright":null},"subjects":["Civil War"],"languageDetected":"en","ocrCorrections":[],"evidence":{}}
        """

        // 1. .available → 正常構造化抽出（.foundationModelsPrimary）
        let okBackend = MockFMBackend(status: .available, outcome: .success(validJSON))
        let okServer = FoundationModelsLLMServer(backend: okBackend)
        let okCoord = StudioArchivalLLMCoordinator(server: okServer, primaryStrategyOverride: .foundationModelsPrimary)
        let okRes = await okCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(okRes.strategy, .foundationModelsPrimary)
        XCTAssertEqual(okRes.metadata.titleJa, "ルックアウト山の南軍信号所")
        XCTAssertNil(okRes.warningMessage)
        XCTAssertEqual(okBackend.respondCalls, 1)

        // 2. .modelNotReady → respond を呼ばず即座に RuleBasedArchivalOCRParser へ（警告なし）
        let notReadyBackend = MockFMBackend(status: .modelNotReady, outcome: .success(validJSON))
        let notReadyServer = FoundationModelsLLMServer(backend: notReadyBackend)
        XCTAssertFalse(notReadyServer.isAvailable)
        let notReadyCoord = StudioArchivalLLMCoordinator(server: notReadyServer, primaryStrategyOverride: .foundationModelsPrimary)
        let notReadyRes = await notReadyCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(notReadyRes.strategy, .ruleBasedFallback)
        XCTAssertNil(notReadyRes.warningMessage)
        XCTAssertEqual(notReadyBackend.respondCalls, 0)

        // 3. .guardrailViolation → リトライせず 1 回で即座に RuleBasedArchivalOCRParser へ
        let guardBackend = MockFMBackend(
            status: .available,
            outcome: .failure(StudioLLMError.guardrailBlocked("guardrailViolation"))
        )
        let guardCoord = StudioArchivalLLMCoordinator(
            server: FoundationModelsLLMServer(backend: guardBackend),
            primaryStrategyOverride: .foundationModelsPrimary
        )
        let guardRes = await guardCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(guardRes.strategy, .ruleBasedFallback)
        XCTAssertNil(guardRes.warningMessage)
        XCTAssertEqual(guardBackend.respondCalls, 1)

        // 4. .refusal → 同上（即座にルールベースへ退避）
        let refusalBackend = MockFMBackend(
            status: .available,
            outcome: .failure(StudioLLMError.guardrailBlocked("refusal"))
        )
        let refusalCoord = StudioArchivalLLMCoordinator(
            server: FoundationModelsLLMServer(backend: refusalBackend),
            primaryStrategyOverride: .foundationModelsPrimary
        )
        let refusalRes = await refusalCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(refusalRes.strategy, .ruleBasedFallback)
        XCTAssertEqual(refusalBackend.respondCalls, 1)

        // 5. 事前 tokenCount(for:) > contextSize 超過 → respond を 0 回で即座にルールベースへ退避
        let preOverflowBackend = MockFMBackend(
            status: .available,
            limit: 4096,
            estimatedTokens: 4050,
            outcome: .success(validJSON)
        )
        let preOverflowCoord = StudioArchivalLLMCoordinator(
            server: FoundationModelsLLMServer(backend: preOverflowBackend),
            primaryStrategyOverride: .foundationModelsPrimary
        )
        let preOverflowRes = await preOverflowCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(preOverflowRes.strategy, .ruleBasedFallback)
        XCTAssertEqual(preOverflowBackend.respondCalls, 0)

        // 6. 実行時 .contextSizeExceeded → リトライせず即座にルールベースへ退避
        let runOverflowBackend = MockFMBackend(
            status: .available,
            limit: 4096,
            estimatedTokens: 1000,
            outcome: .failure(StudioLLMError.contextSizeExceeded(estimatedTokens: 4096, contextSize: 4096))
        )
        let runOverflowCoord = StudioArchivalLLMCoordinator(
            server: FoundationModelsLLMServer(backend: runOverflowBackend),
            primaryStrategyOverride: .foundationModelsPrimary
        )
        let runOverflowRes = await runOverflowCoord.extractArchivalMetadata(from: input)
        XCTAssertEqual(runOverflowRes.strategy, .ruleBasedFallback)
        XCTAssertEqual(runOverflowBackend.respondCalls, 1)
    }
}

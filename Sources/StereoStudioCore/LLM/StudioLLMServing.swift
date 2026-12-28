import Foundation

/// オンデバイス言語 AI ランタイムの利用可能状態
public enum StudioLLMRuntimeAvailability: Sendable, Equatable {
    case available
    case unsupportedOS(current: String, required: String)
    case modelNotInstalled
    case xpcUnavailable(String)

    public var isAvailable: Bool {
        if case .available = self { return true }
        return false
    }
}

/// 言語 AI 推論リクエスト
public struct StudioLLMGenerationRequest: Sendable, Equatable {
    public var systemPrompt: String
    public var userPrompt: String
    /// 非 nil 時は LLGuidance JSON Schema 制約を有効化する
    public var jsonSchema: String?
    public var maxOutputTokens: Int
    public var temperature: Float
    public var topK: Int

    public init(
        systemPrompt: String = "",
        userPrompt: String,
        jsonSchema: String? = nil,
        maxOutputTokens: Int = 512,
        temperature: Float = 0.0,
        topK: Int = 1
    ) {
        self.systemPrompt = systemPrompt
        self.userPrompt = userPrompt
        self.jsonSchema = jsonSchema
        self.maxOutputTokens = maxOutputTokens
        self.temperature = temperature
        self.topK = topK
    }
}

/// 言語 AI 推論レスポンス
public struct StudioLLMGenerationResponse: Sendable, Equatable {
    public var text: String
    public var finishReason: String
    public var elapsedSeconds: Double

    public init(text: String, finishReason: String = "stop", elapsedSeconds: Double = 0.0) {
        self.text = text
        self.finishReason = finishReason
        self.elapsedSeconds = elapsedSeconds
    }
}

/// 言語 AI 実行エラー
public enum StudioLLMError: Error, LocalizedError, Sendable, Equatable {
    case unsupportedOS(required: String)
    case modelNotInstalled(String)
    case invalidCacheDirectory(String)
    case warmupTimedOut(seconds: Int)
    case generationFailed(String)
    case xpcConnectionFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .unsupportedOS(let req):
            return "Apple Neural Engine 言語 AI の実行には \(req) 以上が必要です。"
        case .modelNotInstalled(let name):
            return "言語モデル（\(name)）がインストールされていません。"
        case .invalidCacheDirectory(let path):
            return "無効なキャッシュディレクトリが指定されました: \(path)"
        case .warmupTimedOut(let sec):
            return "言語 AI の初期化がタイムアウトしました（\(sec)秒）。"
        case .generationFailed(let msg):
            return "言語 AI の推論に失敗しました: \(msg)"
        case .xpcConnectionFailed(let msg):
            return "言語 AI ワーカー（XPC）との接続に失敗しました: \(msg)"
        case .cancelled:
            return "言語 AI の処理がキャンセルされました。"
        }
    }
}

/// XPC Service やテスト用モックを差し替え可能にする推論抽象プロトコル
public protocol StudioLLMServing: Sendable {
    /// エンジンを初期化（または既存セッションを再利用）する。返り値は初期化所要時間（秒）。
    func warmUp(
        modelPath: String,
        cacheDir: String,
        maxNumTokens: Int,
        timeoutSeconds: Double
    ) async throws -> Double

    /// テキスト推論を実行する
    func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse

    /// 実行中の推論をキャンセル要求する
    func cancelCurrentGeneration() async

    /// XPC 接続を閉じてワーカープロセスを終了し、メモリを 0 MB へリセットする
    func terminate() async

    /// `applicationWillTerminate` や同期 `releaseCachedModels()` から即座に呼べる同期終了パス
    func terminateImmediatelySync()
}

// MARK: - Pass 1 / Pass 2 High-Level Results & Coordinator

public struct StudioArchivalExtractionResult: Sendable, Equatable {
    public enum StrategyUsed: String, Sendable, Equatable {
        case promptOnlyPrimary
        case constrainedPrimary
        case constrainedRetry
        case ruleBasedFallback
        case rawOCRPreservedOnFailure
    }

    public let metadata: VersoArchivalMetadata
    public let strategy: StrategyUsed
    public let elapsedSeconds: Double
    public let warningMessage: String?

    public init(
        metadata: VersoArchivalMetadata,
        strategy: StrategyUsed,
        elapsedSeconds: Double,
        warningMessage: String? = nil
    ) {
        self.metadata = metadata
        self.strategy = strategy
        self.elapsedSeconds = elapsedSeconds
        self.warningMessage = warningMessage
    }
}

public struct StudioTranslationResult: Sendable, Equatable {
    public let translatedJapanese: String
    public let elapsedSeconds: Double
    public let unexpectedScripts: [UnexpectedUnicodeScriptHit]

    public var hasUnexpectedScriptWarning: Bool {
        !unexpectedScripts.isEmpty
    }

    public init(
        translatedJapanese: String,
        elapsedSeconds: Double,
        unexpectedScripts: [UnexpectedUnicodeScriptHit]
    ) {
        self.translatedJapanese = translatedJapanese
        self.elapsedSeconds = elapsedSeconds
        self.unexpectedScripts = unexpectedScripts
    }
}

/// Pass 1 ハイブリッド抽出（1次: 高速プロンプト単体 → 失敗時のみ LLGuidance JSON Schema 制約＋エラー追記プロンプトで 1 回リトライ → 失敗時は生 OCR 保持）
/// および Pass 2（全文日本語訳＋想定外 Unicode スクリプト検出）を統括するコーディネータ。
public struct StudioArchivalLLMCoordinator: Sendable {
    public enum Pass1ExecutionMode: String, Sendable, Equatable {
        case hybridZeroShot
        case hybridOneShot
        case directConstrainedZeroShot
        case directConstrainedOneShot
    }

    public static let defaultPass1Mode: Pass1ExecutionMode = .hybridOneShot

    private let server: any StudioLLMServing
    private let pass1Mode: Pass1ExecutionMode

    public init(
        server: any StudioLLMServing,
        pass1Mode: Pass1ExecutionMode = StudioArchivalLLMCoordinator.defaultPass1Mode
    ) {
        self.server = server
        self.pass1Mode = pass1Mode
    }

    public func extractArchivalMetadata(from input: ArchivalOCRInput) async -> StudioArchivalExtractionResult {
        let sourceHash = input.rawSourceHash()
        let t0 = CFAbsoluteTimeGetCurrent()

        // Pass 1 投入前処理: 美術館アクセッション番号・現代図書館スタンプ・6 ヶ国語帯・一覧表膨張・長文超過を安全整形
        let preparedInput = ArchivalOCRInput(
            frontMarginLeft: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontMarginLeft).cleaned,
            frontMarginRight: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontMarginRight).cleaned,
            frontTopCenter: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontTopCenter).cleaned,
            frontCaption: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontCaption).cleaned,
            versoBody: ArchivalVersoTextPreprocessor.prepareForPass1(input.versoBody)
        )

        let systemPrompt: String
        let primarySchema: String?
        let primaryStrategy: StudioArchivalExtractionResult.StrategyUsed
        switch pass1Mode {
        case .hybridZeroShot:
            systemPrompt = ArchivalOCRPromptBuilder.pass1SystemPromptZeroShot
            primarySchema = nil
            primaryStrategy = .promptOnlyPrimary
        case .hybridOneShot:
            systemPrompt = ArchivalOCRPromptBuilder.pass1SystemPromptOneShot
            primarySchema = nil
            primaryStrategy = .promptOnlyPrimary
        case .directConstrainedZeroShot:
            systemPrompt = ArchivalOCRPromptBuilder.pass1SystemPromptZeroShot
            primarySchema = ArchivalOCRPromptBuilder.pass1JSONSchemaString
            primaryStrategy = .constrainedPrimary
        case .directConstrainedOneShot:
            systemPrompt = ArchivalOCRPromptBuilder.pass1SystemPromptOneShot
            primarySchema = ArchivalOCRPromptBuilder.pass1JSONSchemaString
            primaryStrategy = .constrainedPrimary
        }

        // 1 次試行
        let primaryReq = StudioLLMGenerationRequest(
            systemPrompt: systemPrompt,
            userPrompt: preparedInput.formattedLabeledText(),
            jsonSchema: primarySchema,
            maxOutputTokens: ArchivalOCRPromptBuilder.pass1MaxOutputTokens,
            temperature: 0.0,
            topK: 1
        )

        var firstOutputText = ""
        var firstValidationErrors: [String] = []

        do {
            let primaryResp = try await server.generate(primaryReq)
            firstOutputText = primaryResp.text
            let decoded = try ArchivalOCRMetadataDecoder.decodeAndValidate(
                rawOutput: primaryResp.text,
                rawSourceHash: sourceHash,
                sourceInput: input
            )
            return StudioArchivalExtractionResult(
                metadata: decoded,
                strategy: primaryStrategy,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: nil
            )
        } catch let err as ArchivalOCRValidationError {
            switch err {
            case .ruleViolations(let list):
                firstValidationErrors = list
            default:
                firstValidationErrors = [err.localizedDescription]
            }
        } catch {
            // 推論自体が失敗した場合は生 OCR を保持して安全にフォールバック
            let fallback = RuleBasedArchivalOCRParser.parse(input)
            return StudioArchivalExtractionResult(
                metadata: fallback,
                strategy: .rawOCRPreservedOnFailure,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: "AI 構造化に失敗（生テキストを保持）: \(error.localizedDescription)"
            )
        }

        // 2 次試行（失敗時のみ 1 回自動リトライ）:
        // Issue #5240 により temperature 変更はせず、プロンプトと完全整合させた LLGuidance JSON Schema 制約＋エラー追記で修復
        let repairPrompt = ArchivalOCRPromptBuilder.makePass1RepairPrompt(
            originalInput: preparedInput,
            previousOutput: firstOutputText,
            validationErrors: firstValidationErrors
        )
        let retryReq = StudioLLMGenerationRequest(
            systemPrompt: systemPrompt,
            userPrompt: repairPrompt,
            jsonSchema: ArchivalOCRPromptBuilder.pass1JSONSchemaString,
            maxOutputTokens: ArchivalOCRPromptBuilder.pass1MaxOutputTokens,
            temperature: 0.0,
            topK: 1
        )

        do {
            let retryResp = try await server.generate(retryReq)
            let decoded = try ArchivalOCRMetadataDecoder.decodeAndValidate(
                rawOutput: retryResp.text,
                rawSourceHash: sourceHash,
                sourceInput: input,
                requireTitleJaWhenTitlePresent: false,
                dropOutOfRangeYears: true
            )
            return StudioArchivalExtractionResult(
                metadata: decoded,
                strategy: .constrainedRetry,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: nil
            )
        } catch {
            let fallback = RuleBasedArchivalOCRParser.parse(input)
            return StudioArchivalExtractionResult(
                metadata: fallback,
                strategy: .rawOCRPreservedOnFailure,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: "AI 構造化に失敗（生テキストを保持）: \(error.localizedDescription)"
            )
        }
    }

    public func translateText(_ rawText: String) async throws -> StudioTranslationResult {
        // 多言語タイトル帯（Keystone/Underwood 6 ヶ国語）および美術館収蔵番号・図書館スタンプを事前除外
        let filtered = ArchivalVersoTextPreprocessor.filterForTranslation(rawText)
        let effectiveSource = filtered.primaryBody.isEmpty
            ? ArchivalOCRPromptBuilder.makePass2UserPrompt(text: rawText)
            : filtered.primaryBody
        let chunks = ArchivalVersoTextPreprocessor.splitForPass2IfNeeded(effectiveSource, maxCharsPerChunk: 2200)
        guard !chunks.isEmpty else {
            throw StudioLLMError.generationFailed("翻訳対象の有効な本文が不足しているため、翻訳ドラフトを生成できませんでした。")
        }

        var translatedChunks: [String] = []
        var totalElapsed: Double = 0

        for chunk in chunks {
            let req = StudioLLMGenerationRequest(
                systemPrompt: ArchivalOCRPromptBuilder.pass2SystemPrompt,
                userPrompt: ArchivalOCRPromptBuilder.makePass2UserPrompt(text: chunk),
                jsonSchema: nil,
                maxOutputTokens: ArchivalOCRPromptBuilder.pass2MaxOutputTokens,
                temperature: 0.0,
                topK: 1
            )
            let resp = try await server.generate(req)
            totalElapsed += resp.elapsedSeconds
            let trimmed = resp.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if ArchivalTranslationQualityChecker.isRefusalOrChatBoilerplate(trimmed) {
                throw StudioLLMError.generationFailed("翻訳対象の有効な本文が不足しているため、翻訳ドラフトを生成できませんでした。")
            }
            translatedChunks.append(trimmed)
        }

        let combined = translatedChunks.joined(separator: "\n\n")
        let hits = ArchivalTranslationQualityChecker.detectUnexpectedScripts(in: combined)
        return StudioTranslationResult(
            translatedJapanese: combined,
            elapsedSeconds: totalElapsed,
            unexpectedScripts: hits
        )
    }
}

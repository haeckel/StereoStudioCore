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

/// Gemma 4 E2B ワーカーの動作モード（同一 XPC 内でのモード切替は GPU 残留防止のため禁止）
public enum StudioLLMVisionMode: String, Sendable, Equatable {
    case textOnly
    case visionGPU

    /// `gemma-4-E2B-it_coreai_4k_32k.litertlm` + `CLiteRTLM_mac` v0.21.0 の固定バジェット上限
    public static let fixedGemma4MaxVisionTokens: Int = 280

    public var visionBackendArgument: String? {
        switch self {
        case .textOnly: return nil
        case .visionGPU: return "gpu"
        }
    }

    public var fixedMaxVisionTokens: Int? {
        switch self {
        case .textOnly: return nil
        case .visionGPU: return Self.fixedGemma4MaxVisionTokens
        }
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
    /// 非 nil 時は Vision 対応バックエンドへ正立化済み画像ファイルを同時投入する
    public var imagePath: String?
    /// 画像入力時のトークンバジェット（Gemma 4 CoreAI v0.21.0 では 280 固定）
    public var maxVisionTokens: Int?

    public init(
        systemPrompt: String = "",
        userPrompt: String,
        jsonSchema: String? = nil,
        maxOutputTokens: Int = 512,
        temperature: Float = 0.0,
        topK: Int = 1,
        imagePath: String? = nil,
        maxVisionTokens: Int? = nil
    ) {
        self.systemPrompt = systemPrompt
        self.userPrompt = userPrompt
        self.jsonSchema = jsonSchema
        self.maxOutputTokens = maxOutputTokens
        self.temperature = temperature
        self.topK = topK
        self.imagePath = imagePath
        self.maxVisionTokens = maxVisionTokens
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
    case modelNotReady(String)
    case invalidCacheDirectory(String)
    case warmupTimedOut(seconds: Int)
    case contextSizeExceeded(estimatedTokens: Int, contextSize: Int)
    case guardrailBlocked(String)
    case visionModeSwitchRequired(String)
    case generationFailed(String)
    case xpcConnectionFailed(String)
    case cancelled

    /// `FoundationModels` の利用不可・コンテキスト超過・ガードレール／拒否など、
    /// リトライせず即座に `RuleBasedArchivalOCRParser` へフォールバックすべきエラーか
    public var requiresImmediateRuleBasedFallback: Bool {
        switch self {
        case .modelNotReady, .contextSizeExceeded, .guardrailBlocked:
            return true
        default:
            return false
        }
    }

    public var errorDescription: String? {
        switch self {
        case .unsupportedOS(let req):
            return "Apple Neural Engine 言語 AI の実行には \(req) 以上が必要です。"
        case .modelNotInstalled(let name):
            return "言語モデル（\(name)）がインストールされていません。"
        case .modelNotReady(let reason):
            return "オンデバイス言語モデルの準備が完了していません: \(reason)"
        case .invalidCacheDirectory(let path):
            return "無効なキャッシュディレクトリが指定されました: \(path)"
        case .warmupTimedOut(let sec):
            return "言語 AI の初期化がタイムアウトしました（\(sec)秒）。"
        case .contextSizeExceeded(let est, let limit):
            return "入力テキストがコンテキスト上限を超えました（推定 \(est) / 上限 \(limit) トークン）。"
        case .guardrailBlocked(let reason):
            return "モデル安全ガードにより応答が制限されました（\(reason)）。"
        case .visionModeSwitchRequired(let msg):
            return "推論モード切替のため XPC 再起動が必要です: \(msg)"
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

    /// Vision バックエンド指定付きウォームアップ（後方互換デフォルト実装あり）
    func warmUp(
        modelPath: String,
        cacheDir: String,
        maxNumTokens: Int,
        visionBackend: String?,
        maxVisionTokens: Int?,
        timeoutSeconds: Double
    ) async throws -> Double

    /// テキストまたはマルチモーダル推論を実行する
    func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse

    /// 実行中の推論をキャンセル要求する
    func cancelCurrentGeneration() async

    /// XPC 接続を閉じてワーカープロセスを終了し、メモリを 0 MB へリセットする
    func terminate() async

    /// `applicationWillTerminate` や同期 `releaseCachedModels()` から即座に呼べる同期終了パス
    func terminateImmediatelySync()
}

public extension StudioLLMServing {
    func warmUp(
        modelPath: String,
        cacheDir: String,
        maxNumTokens: Int,
        visionBackend: String?,
        maxVisionTokens: Int?,
        timeoutSeconds: Double
    ) async throws -> Double {
        if visionBackend == nil {
            return try await warmUp(
                modelPath: modelPath,
                cacheDir: cacheDir,
                maxNumTokens: maxNumTokens,
                timeoutSeconds: timeoutSeconds
            )
        }
        throw StudioLLMError.generationFailed("Vision backend '\(visionBackend ?? "")' is not supported by this server.")
    }
}

// MARK: - Pass 1 / Pass 2 High-Level Results & Coordinator

public struct StudioArchivalExtractionResult: Sendable, Equatable {
    public enum StrategyUsed: String, Sendable, Equatable {
        case promptOnlyPrimary
        case constrainedPrimary
        case constrainedRetry
        case foundationModelsPrimary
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

/// VLM による手書き・難読裏面向けの Diplomatic 原本翻刻結果（原本層を現代語化・正規化せず分離保持）
public struct StudioArchivalDiplomaticOCRResult: Sendable, Equatable {
    public let diplomaticText: String
    public let stampText: String?
    public let elapsedSeconds: Double

    public init(diplomaticText: String, stampText: String? = nil, elapsedSeconds: Double = 0.0) {
        self.diplomaticText = diplomaticText
        self.stampText = stampText
        self.elapsedSeconds = elapsedSeconds
    }
}

/// VLM による無銘カード／正面画像の視覚解説・IPTC タグ候補結果
public struct StudioArchivalVisualTagResult: Sendable, Equatable, Codable {
    public let subjectDescriptionEn: String
    public let subjectDescriptionJa: String
    public let iptcKeywords: [String]
    public let estimatedEra: String
    public let estimatedRegion: String
    public let confidenceNotes: String?
    public let elapsedSeconds: Double

    public init(
        subjectDescriptionEn: String,
        subjectDescriptionJa: String,
        iptcKeywords: [String],
        estimatedEra: String,
        estimatedRegion: String,
        confidenceNotes: String? = nil,
        elapsedSeconds: Double = 0.0
    ) {
        self.subjectDescriptionEn = subjectDescriptionEn
        self.subjectDescriptionJa = subjectDescriptionJa
        self.iptcKeywords = iptcKeywords
        self.estimatedEra = estimatedEra
        self.estimatedRegion = estimatedRegion
        self.confidenceNotes = confidenceNotes
        self.elapsedSeconds = elapsedSeconds
    }
}

/// VLM オンデマンド解析用のプロンプト構築・応答パーサー
public enum StudioArchivalVisionPrompts {
    public static let diplomaticMaxOutputTokens: Int = 640
    public static let unmarkedVisualMaxOutputTokens: Int = 640

    public static let diplomaticSystemPrompt: String = """
    You are a museum archival cataloger transcribing historical 19th-century stereograph cards.
    CRITICAL DIPLOMATIC TRANSCRIPTION RULE:
    - Transcribe EVERY word strictly verbatim as printed or handwritten.
    - NEVER modernize, normalize, or spell-correct archaic English spelling or historic orthography (keep 'Antient', 'Shew', 'shew', 'Publick', 'connexion', 'shewn', 'chuse', 'hath', 'ere', etc. exactly as written).
    - Preserve original punctuation, capitalization, and column-by-column reading order for multi-column layouts.
    - Mark genuinely unreadable words as [illegible] without guessing.
    - List any rubber stamps, seals, or library markings separately under a heading "**Rubber Stamp Text:**" (or omit that heading if none are visible).
    """

    public static let diplomaticUserPrompt: String = """
    Transcribe all visible printed and handwritten text from this historical stereograph card verbatim (preserving archaic spelling and original punctuation exactly). List any rubber stamp or seal text separately under "**Rubber Stamp Text:**".
    """

    public static let unmarkedVisualSystemPrompt: String = """
    You are a museum photographic archivist cataloging unmarked historical stereograph cards.
    Return ONLY a valid JSON object with these exact keys:
    - "subject_description_en": concise objective description in English (1-3 sentences)
    - "subject_description_ja": concise objective description in Japanese (1-3 sentences)
    - "iptc_keywords": array of 5-10 concise English lowercase IPTC subject tags
    - "estimated_era": rough period estimate with explicit uncertainty (e.g., "Late 19th century (1880s-1900s), uncertainty: Moderate", or "uncertain")
    - "estimated_region": geographic region ONLY if visually certain, otherwise "uncertain"
    - "confidence_notes": brief note on visual clues and limitations
    CRITICAL ANTI-HALLUCINATION RULE: Do NOT invent specific city names, building names, dates, or photographers unless visually legible in the image. Use "uncertain" whenever unsure.
    """

    public static let unmarkedVisualUserPrompt: String = """
    Analyze this historical stereograph photograph and output the catalog JSON object (subject_description_en, subject_description_ja, iptc_keywords, estimated_era, estimated_region, confidence_notes). Do not guess unverified proper nouns; use "uncertain" if unsure.
    """

    /// Diplomatic VLM 応答から原本本文とスタンプ欄を分離する（原本の旧綴り・句読点は一切変更しない）
    public static func parseDiplomaticResponse(
        _ rawText: String,
        elapsedSeconds: Double = 0.0
    ) -> StudioArchivalDiplomaticOCRResult {
        let normalized = rawText
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let markers = [
            "**Rubber Stamp Text:**",
            "**Rubber Stamp Transcription:**",
            "**Rubber Stamps:**",
            "Rubber Stamp Text:",
            "Rubber Stamp:"
        ]
        for marker in markers {
            if let range = normalized.range(of: marker, options: [.caseInsensitive]) {
                let body = String(normalized[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let stampRaw = String(normalized[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                let cleanedStamp: String?
                if stampRaw.isEmpty
                    || stampRaw.caseInsensitiveCompare("None") == .orderedSame
                    || stampRaw.caseInsensitiveCompare("None identified.") == .orderedSame
                    || stampRaw.caseInsensitiveCompare("None visible.") == .orderedSame {
                    cleanedStamp = nil
                } else {
                    cleanedStamp = stampRaw
                }
                return StudioArchivalDiplomaticOCRResult(
                    diplomaticText: body,
                    stampText: cleanedStamp,
                    elapsedSeconds: elapsedSeconds
                )
            }
        }
        return StudioArchivalDiplomaticOCRResult(
            diplomaticText: normalized,
            stampText: nil,
            elapsedSeconds: elapsedSeconds
        )
    }

    /// 無銘カード視覚解析 JSON（Markdown コードフェンス込み許容）をデコードする
    public static func parseVisualTagResponse(
        _ rawText: String,
        elapsedSeconds: Double = 0.0
    ) throws -> StudioArchivalVisualTagResult {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let start = trimmed.firstIndex(of: "{"),
              let end = trimmed.lastIndex(of: "}"),
              start <= end else {
            throw StudioLLMError.generationFailed("Visual tag response did not contain a complete JSON object.")
        }
        let jsonSlice = String(trimmed[start...end])
        guard let data = jsonSlice.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw StudioLLMError.generationFailed("Failed to parse visual tag JSON object.")
        }

        let descEn = (obj["subject_description_en"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let descJa = (obj["subject_description_ja"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !descEn.isEmpty || !descJa.isEmpty else {
            throw StudioLLMError.generationFailed("Visual tag JSON lacked both English and Japanese descriptions.")
        }

        var seenTags = Set<String>()
        var keywords: [String] = []
        if let rawArr = obj["iptc_keywords"] as? [Any] {
            for item in rawArr {
                guard let s = item as? String else { continue }
                let cleaned = s.trimmingCharacters(in: .whitespacesAndNewlines)
                let key = cleaned.lowercased()
                if !cleaned.isEmpty && !seenTags.contains(key) {
                    seenTags.insert(key)
                    keywords.append(cleaned)
                }
            }
        }

        let eraRaw = (obj["estimated_era"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let regionRaw = (obj["estimated_region"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let notesRaw = (obj["confidence_notes"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)

        return StudioArchivalVisualTagResult(
            subjectDescriptionEn: descEn,
            subjectDescriptionJa: descJa,
            iptcKeywords: keywords,
            estimatedEra: eraRaw.isEmpty ? "uncertain" : eraRaw,
            estimatedRegion: regionRaw.isEmpty ? "uncertain" : regionRaw,
            confidenceNotes: (notesRaw?.isEmpty == false) ? notesRaw : nil,
            elapsedSeconds: elapsedSeconds
        )
    }
}

/// Pass 1 ハイブリッド抽出（1次: 高速プロンプト単体 → 失敗時のみ LLGuidance JSON Schema 制約＋エラー追記プロンプトで 1 回リトライ → 失敗時は生 OCR 保持）
/// および Pass 2（全文日本語訳＋想定外 Unicode スクリプト検出）、オンデマンド VLM 解析を統括するコーディネータ。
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
    private let primaryStrategyOverride: StudioArchivalExtractionResult.StrategyUsed?

    public init(
        server: any StudioLLMServing,
        pass1Mode: Pass1ExecutionMode = StudioArchivalLLMCoordinator.defaultPass1Mode,
        primaryStrategyOverride: StudioArchivalExtractionResult.StrategyUsed? = nil
    ) {
        self.server = server
        self.pass1Mode = pass1Mode
        self.primaryStrategyOverride = primaryStrategyOverride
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
                strategy: primaryStrategyOverride ?? primaryStrategy,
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
        } catch let err as StudioLLMError where err.requiresImmediateRuleBasedFallback {
            // FoundationModels の未準備・コンテキスト超過・ガードレール／拒否時はリトライせず即座にルールベースへ退避
            let fallback = RuleBasedArchivalOCRParser.parse(input)
            return StudioArchivalExtractionResult(
                metadata: fallback,
                strategy: .ruleBasedFallback,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: nil
            )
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
                strategy: primaryStrategyOverride ?? .constrainedRetry,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                warningMessage: nil
            )
        } catch let err as StudioLLMError where err.requiresImmediateRuleBasedFallback {
            let fallback = RuleBasedArchivalOCRParser.parse(input)
            return StudioArchivalExtractionResult(
                metadata: fallback,
                strategy: .ruleBasedFallback,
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

    /// オンデマンド VLM: 正立化済み画像から Diplomatic 制約付き原本翻刻を実行する
    public func transcribeDiplomaticFromImage(imagePath: String) async throws -> StudioArchivalDiplomaticOCRResult {
        let req = StudioLLMGenerationRequest(
            systemPrompt: StudioArchivalVisionPrompts.diplomaticSystemPrompt,
            userPrompt: StudioArchivalVisionPrompts.diplomaticUserPrompt,
            jsonSchema: nil,
            maxOutputTokens: StudioArchivalVisionPrompts.diplomaticMaxOutputTokens,
            temperature: 0.0,
            topK: 1,
            imagePath: imagePath,
            maxVisionTokens: StudioLLMVisionMode.fixedGemma4MaxVisionTokens
        )
        let resp = try await server.generate(req)
        return StudioArchivalVisionPrompts.parseDiplomaticResponse(
            resp.text,
            elapsedSeconds: resp.elapsedSeconds
        )
    }

    /// オンデマンド VLM: 無銘カード／正面画像から視覚解説・IPTC タグ候補・推定年代/地域を生成する
    public func describeUnmarkedCardFromImage(imagePath: String) async throws -> StudioArchivalVisualTagResult {
        let req = StudioLLMGenerationRequest(
            systemPrompt: StudioArchivalVisionPrompts.unmarkedVisualSystemPrompt,
            userPrompt: StudioArchivalVisionPrompts.unmarkedVisualUserPrompt,
            jsonSchema: nil,
            maxOutputTokens: StudioArchivalVisionPrompts.unmarkedVisualMaxOutputTokens,
            temperature: 0.0,
            topK: 1,
            imagePath: imagePath,
            maxVisionTokens: StudioLLMVisionMode.fixedGemma4MaxVisionTokens
        )
        let resp = try await server.generate(req)
        return try StudioArchivalVisionPrompts.parseVisualTagResponse(
            resp.text,
            elapsedSeconds: resp.elapsedSeconds
        )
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

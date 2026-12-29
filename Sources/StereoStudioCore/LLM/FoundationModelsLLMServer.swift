import Foundation
import FoundationModels

/// Apple `FoundationModels` オンデバイス言語モデルの利用可能状態（テスト差し替え可能な値型）
public enum FoundationModelsBackendAvailability: Sendable, Equatable {
    case available
    case modelNotReady
    case appleIntelligenceNotEnabled
    case deviceNotEligible
    case unavailable(String)

    public var isAvailable: Bool {
        if case .available = self { return true }
        return false
    }

    public var reasonDescription: String {
        switch self {
        case .available:
            return "available"
        case .modelNotReady:
            return "modelNotReady"
        case .appleIntelligenceNotEnabled:
            return "appleIntelligenceNotEnabled"
        case .deviceNotEligible:
            return "deviceNotEligible"
        case .unavailable(let detail):
            return detail
        }
    }
}

/// `FoundationModels` の実機ランタイム呼び出しをテスト差し替え可能にする抽象バックエンド
public protocol FoundationModelsBackendProviding: Sendable {
    func availability() -> FoundationModelsBackendAvailability
    func contextSize() -> Int
    func estimateInputTokens(systemPrompt: String, userPrompt: String) async throws -> Int
    func respond(systemPrompt: String, userPrompt: String, maxOutputTokens: Int) async throws -> String
}

/// macOS 27.0+ のシステム `FoundationModels` を呼び出す本番バックエンド実装。
/// 19 世紀歴史資料（戦争・災害・古典彫刻・旧地名等）の誤拒否を抑えるため、
/// `SystemLanguageModel(guardrails: .permissiveContentTransformations)` を優先採用する。
public struct SystemFoundationModelsBackend: FoundationModelsBackendProviding, Sendable {
    public init() {}

    private func makeModel() -> SystemLanguageModel {
        SystemLanguageModel(guardrails: .permissiveContentTransformations)
    }

    public func availability() -> FoundationModelsBackendAvailability {
        switch SystemLanguageModel.default.availability {
        case .available:
            return .available
        case .unavailable(let reason):
            switch reason {
            case .modelNotReady:
                return .modelNotReady
            case .appleIntelligenceNotEnabled:
                return .appleIntelligenceNotEnabled
            case .deviceNotEligible:
                return .deviceNotEligible
            @unknown default:
                return .unavailable(String(describing: reason))
            }
        }
    }

    public func contextSize() -> Int {
        makeModel().contextSize
    }

    public func estimateInputTokens(systemPrompt: String, userPrompt: String) async throws -> Int {
        let model = makeModel()
        var total = 0
        if !systemPrompt.isEmpty {
            total += try await model.tokenCount(for: Instructions(systemPrompt))
        }
        if !userPrompt.isEmpty {
            total += try await model.tokenCount(for: Prompt(userPrompt))
        }
        return total
    }

    public func respond(
        systemPrompt: String,
        userPrompt: String,
        maxOutputTokens: Int
    ) async throws -> String {
        let model = makeModel()
        let session: LanguageModelSession
        if systemPrompt.isEmpty {
            session = LanguageModelSession(model: model)
        } else {
            session = LanguageModelSession(model: model, instructions: Instructions(systemPrompt))
        }
        let options = GenerationOptions(
            samplingMode: .greedy,
            maximumResponseTokens: maxOutputTokens > 0 ? maxOutputTokens : nil
        )
        do {
            let response = try await session.respond(to: Prompt(userPrompt), options: options)
            return response.content
        } catch let err as LanguageModelError {
            switch err {
            case .guardrailViolation:
                throw StudioLLMError.guardrailBlocked("guardrailViolation")
            case .refusal:
                throw StudioLLMError.guardrailBlocked("refusal")
            case .contextSizeExceeded(let ctx):
                throw StudioLLMError.contextSizeExceeded(
                    estimatedTokens: ctx.contextSize,
                    contextSize: ctx.contextSize
                )
            default:
                throw StudioLLMError.generationFailed(err.localizedDescription)
            }
        }
    }
}

/// 追加容量 0 MB の Apple `FoundationModels` フォールバックサーバー（`StudioLLMServing` 準拠）。
/// - `SystemLanguageModel.default.availability == .available` のときのみ稼働する。
/// - `contextSize` / `tokenCount(for:)` を事前検査し、超過や `.guardrailViolation` / `.refusal` / `.contextSizeExceeded`
///   発生時は `StudioLLMError` の即時フォールバック分類を返して `RuleBasedArchivalOCRParser` へ安全退避させる。
public final class FoundationModelsLLMServer: StudioLLMServing, @unchecked Sendable {
    private let backend: any FoundationModelsBackendProviding
    /// 応答生成用に確保する最小出力トークン余裕
    private let minimumResponseHeadroomTokens: Int

    public init(
        backend: any FoundationModelsBackendProviding = SystemFoundationModelsBackend(),
        minimumResponseHeadroomTokens: Int = 128
    ) {
        self.backend = backend
        self.minimumResponseHeadroomTokens = max(16, minimumResponseHeadroomTokens)
    }

    public func availabilityStatus() -> FoundationModelsBackendAvailability {
        backend.availability()
    }

    public var isAvailable: Bool {
        backend.availability().isAvailable
    }

    public func warmUp(
        modelPath: String,
        cacheDir: String,
        maxNumTokens: Int,
        timeoutSeconds: Double
    ) async throws -> Double {
        let status = backend.availability()
        guard status.isAvailable else {
            throw StudioLLMError.modelNotReady(status.reasonDescription)
        }
        return 0.0
    }

    public func warmUp(
        modelPath: String,
        cacheDir: String,
        maxNumTokens: Int,
        visionBackend: String?,
        maxVisionTokens: Int?,
        timeoutSeconds: Double
    ) async throws -> Double {
        if let visionBackend, !visionBackend.isEmpty {
            throw StudioLLMError.generationFailed("FoundationModels fallback server handles text-only structuring; vision backend '\(visionBackend)' requires Gemma 4 E2B XPC.")
        }
        return try await warmUp(
            modelPath: modelPath,
            cacheDir: cacheDir,
            maxNumTokens: maxNumTokens,
            timeoutSeconds: timeoutSeconds
        )
    }

    public func generate(_ request: StudioLLMGenerationRequest) async throws -> StudioLLMGenerationResponse {
        if let imagePath = request.imagePath, !imagePath.isEmpty {
            throw StudioLLMError.generationFailed("FoundationModels fallback server does not accept imagePath; use Gemma 4 Vision GPU.")
        }

        let status = backend.availability()
        guard status.isAvailable else {
            throw StudioLLMError.modelNotReady(status.reasonDescription)
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let limit = backend.contextSize()
        if limit > 0 {
            let estimated = try await backend.estimateInputTokens(
                systemPrompt: request.systemPrompt,
                userPrompt: request.userPrompt
            )
            let headroom = min(minimumResponseHeadroomTokens, max(16, limit / 8))
            if estimated + headroom > limit {
                throw StudioLLMError.contextSizeExceeded(
                    estimatedTokens: estimated,
                    contextSize: limit
                )
            }
        }

        let content = try await backend.respond(
            systemPrompt: request.systemPrompt,
            userPrompt: request.userPrompt,
            maxOutputTokens: request.maxOutputTokens
        )
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        return StudioLLMGenerationResponse(
            text: content,
            finishReason: "stop",
            elapsedSeconds: elapsed
        )
    }

    public func cancelCurrentGeneration() async {}
    public func terminate() async {}
    public func terminateImmediatelySync() {}
}

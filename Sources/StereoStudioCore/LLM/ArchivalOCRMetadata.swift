import CryptoKit
import Foundation

// MARK: - Pass 1 Archival Metadata Schema

/// 19〜20世紀ステレオカード（表面 4 領域 / 裏面 / View-Master リール）の OCR 生テキストを
/// 構造化したアーカイブメタデータ（Pass 1 出力、原文長文コピーや全文訳は含めない）。
public struct VersoArchivalMetadata: Codable, Sendable, Equatable {
    public struct DateRange: Codable, Sendable, Equatable {
        public var startYear: Int?
        public var endYear: Int?
        public var circa: Bool
        public var basis: String?

        public init(startYear: Int? = nil, endYear: Int? = nil, circa: Bool = false, basis: String? = nil) {
            self.startYear = startYear
            self.endYear = endYear
            self.circa = circa
            self.basis = basis
        }
    }

    public struct PublisherInfo: Codable, Sendable, Equatable {
        public var name: String?
        public var offices: [String]
        public var patentOrCopyright: String?

        public init(name: String? = nil, offices: [String] = [], patentOrCopyright: String? = nil) {
            self.name = name
            self.offices = offices
            self.patentOrCopyright = patentOrCopyright
        }
    }

    public struct Evidence: Codable, Sendable, Equatable {
        public var titleSpan: String?
        public var dateSpan: String?
        public var publisherSpan: String?
        public var locationSpan: String?

        public init(
            titleSpan: String? = nil,
            dateSpan: String? = nil,
            publisherSpan: String? = nil,
            locationSpan: String? = nil
        ) {
            self.titleSpan = titleSpan
            self.dateSpan = dateSpan
            self.publisherSpan = publisherSpan
            self.locationSpan = locationSpan
        }
    }

    public var schemaVersion: Int
    public var catalogNumber: String?
    public var seriesName: String?
    public var titleOriginal: String?
    /// `titleOriginal` の出所（例: `"llm"`, `"deterministic_front_caption"`, `"rule_based"`）
    public var titleOriginalSource: String?
    public var titleJa: String?
    public var captionSummaryJa: String?
    public var locationOriginal: String?
    public var countryISO: String?
    public var dateRange: DateRange?
    public var publisher: PublisherInfo?
    public var subjects: [String]
    public var languageDetected: String?
    public var ocrCorrections: [String]
    public var evidence: Evidence
    public var rawSourceHash: String?

    public init(
        schemaVersion: Int = 1,
        catalogNumber: String? = nil,
        seriesName: String? = nil,
        titleOriginal: String? = nil,
        titleOriginalSource: String? = nil,
        titleJa: String? = nil,
        captionSummaryJa: String? = nil,
        locationOriginal: String? = nil,
        countryISO: String? = nil,
        dateRange: DateRange? = nil,
        publisher: PublisherInfo? = nil,
        subjects: [String] = [],
        languageDetected: String? = nil,
        ocrCorrections: [String] = [],
        evidence: Evidence = Evidence(),
        rawSourceHash: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.catalogNumber = catalogNumber
        self.seriesName = seriesName
        self.titleOriginal = titleOriginal
        self.titleOriginalSource = titleOriginalSource
        self.titleJa = titleJa
        self.captionSummaryJa = captionSummaryJa
        self.locationOriginal = locationOriginal
        self.countryISO = countryISO
        self.dateRange = dateRange
        self.publisher = publisher
        self.subjects = subjects
        self.languageDetected = languageDetected
        self.ocrCorrections = ocrCorrections
        self.evidence = evidence
        self.rawSourceHash = rawSourceHash
    }
}

// MARK: - OCR Input & Deterministic Text Normalization

/// 表面 4 領域 / View-Master / 裏面の Vision OCR 生テキスト入力
public struct ArchivalOCRInput: Sendable, Equatable, Codable {
    public var frontMarginLeft: String
    public var frontMarginRight: String
    public var frontTopCenter: String
    public var frontCaption: String
    public var versoBody: String

    public init(
        frontMarginLeft: String = "",
        frontMarginRight: String = "",
        frontTopCenter: String = "",
        frontCaption: String = "",
        versoBody: String = ""
    ) {
        self.frontMarginLeft = frontMarginLeft
        self.frontMarginRight = frontMarginRight
        self.frontTopCenter = frontTopCenter
        self.frontCaption = frontCaption
        self.versoBody = versoBody
    }

    public var isEmpty: Bool {
        [frontMarginLeft, frontMarginRight, frontTopCenter, frontCaption, versoBody]
            .allSatisfy { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    /// LLM へ渡す領域ラベル付きプレーンテキスト
    public func formattedLabeledText() -> String {
        var lines: [String] = []
        let l = frontMarginLeft.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = frontMarginRight.trimmingCharacters(in: .whitespacesAndNewlines)
        let t = frontTopCenter.trimmingCharacters(in: .whitespacesAndNewlines)
        let c = frontCaption.trimmingCharacters(in: .whitespacesAndNewlines)
        let v = ArchivalOCRTextNormalizer.normalizeLineBreaks(versoBody)

        if !l.isEmpty { lines.append("[CARD SIDE: FRONT_MARGIN_LEFT] \(l)") }
        if !r.isEmpty { lines.append("[CARD SIDE: FRONT_MARGIN_RIGHT] \(r)") }
        if !t.isEmpty { lines.append("[CARD SIDE: FRONT_TOP_CENTER] \(t)") }
        if !c.isEmpty { lines.append("[CARD SIDE: FRONT_CAPTION] \(c)") }
        if !v.isEmpty { lines.append("[CARD SIDE: VERSO_BODY] \(v)") }
        return lines.joined(separator: "\n")
    }

    /// ラベル付きプレーンテキスト（`[CARD SIDE: ...]` 形式）から `ArchivalOCRInput` へ逆分解する
    public static func parseLabeledText(_ text: String) -> ArchivalOCRInput {
        var left: [String] = []
        var right: [String] = []
        var top: [String] = []
        var caption: [String] = []
        var verso: [String] = []
        var currentSide: String? = nil

        let lines = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n")

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("[CARD SIDE:"), let closeIdx = trimmed.firstIndex(of: "]") {
                let tagStart = trimmed.index(trimmed.startIndex, offsetBy: "[CARD SIDE:".count)
                let side = String(trimmed[tagStart..<closeIdx]).trimmingCharacters(in: .whitespaces).uppercased()
                let rest = String(trimmed[trimmed.index(after: closeIdx)...]).trimmingCharacters(in: .whitespaces)
                currentSide = side
                if !rest.isEmpty {
                    switch side {
                    case "FRONT_MARGIN_LEFT": left.append(rest)
                    case "FRONT_MARGIN_RIGHT": right.append(rest)
                    case "FRONT_TOP_CENTER": top.append(rest)
                    case "FRONT_CAPTION": caption.append(rest)
                    case "VERSO_BODY": verso.append(rest)
                    default: break
                    }
                }
            } else if !trimmed.isEmpty, let side = currentSide {
                switch side {
                case "FRONT_MARGIN_LEFT": left.append(trimmed)
                case "FRONT_MARGIN_RIGHT": right.append(trimmed)
                case "FRONT_TOP_CENTER": top.append(trimmed)
                case "FRONT_CAPTION": caption.append(trimmed)
                case "VERSO_BODY": verso.append(trimmed)
                default: break
                }
            }
        }

        return ArchivalOCRInput(
            frontMarginLeft: left.joined(separator: " "),
            frontMarginRight: right.joined(separator: " "),
            frontTopCenter: top.joined(separator: " "),
            frontCaption: caption.joined(separator: " "),
            versoBody: verso.joined(separator: "\n")
        )
    }

    /// キャッシュ整合用 SHA-256（小文字 hex）
    public func rawSourceHash() -> String {
        let canonical = formattedLabeledText()
        let digest = SHA256.hash(data: Data(canonical.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}

/// LLM に原文丸コピーさせず、Swift 側で決定論的に OCR 改行・ハイフン分割を復元するヘルパー
public enum ArchivalOCRTextNormalizer {
    public static func normalizeLineBreaks(_ raw: String) -> String {
        let unified = raw
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !unified.isEmpty else { return "" }

        // 空行（2 連続以上の改行）を段落区切りとして保持
        let paragraphs = unified.components(separatedBy: "\n\n")
        var cleanedParagraphs: [String] = []
        cleanedParagraphs.reserveCapacity(paragraphs.count)

        for para in paragraphs {
            let rawLines = para
                .components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            guard !rawLines.isEmpty else { continue }

            var joined = ""
            for (idx, line) in rawLines.enumerated() {
                if idx == 0 {
                    joined = line
                } else if joined.hasSuffix("-"), !joined.hasSuffix("--"), !joined.hasSuffix(" -") {
                    // 行末ハイフン分割（例: "ke-\nyaki" -> "keyaki"）を復元
                    joined.removeLast()
                    joined += line
                } else {
                    joined += " " + line
                }
            }
            // 連続スペースを単一スペースへ
            let collapsed = joined.replacingOccurrences(
                of: #"[ \t]{2,}"#,
                with: " ",
                options: .regularExpression
            )
            cleanedParagraphs.append(collapsed)
        }
        return cleanedParagraphs.joined(separator: "\n\n")
    }
}

// MARK: - Prompt Builder & JSON Schema (Pass 1 / Pass 2)

public enum ArchivalOCRPromptBuilder {
    public static let pass1MaxOutputTokens = 768
    public static let pass2MaxOutputTokens = 2048

    /// 19〜20世紀ステレオカード固有の短い用語ヒント
    public static let archivalGlossaryHint = """
    Known stereoview publishers & offices: Underwood & Underwood (New York, London, Toronto-Canada, Ottawa-Kansas; Arlington, N.J., Littleton, N.H., Washington, D.C.), Keystone View Company (Meadville, Pa., St. Louis, Mo.; B. L. Singley), The Universal Photo Art Co. / C. H. Graves (Philadelphia, Naperville, Ill., New York, London, Hamburg), International View Co. (Decatur, Ill.; C. L. Wasson), H. C. White Co., Strohmeyer & Wyman, B. W. Kilburn, Griffith & Griffith, L. Lévy & Fils, Neue Photographische Gesellschaft A.-G., View-Master.
    """

    /// 0-shot ベースライン用システムプロンプト（ベンチマーク比較用にも保持）
    public static let pass1SystemPromptZeroShot = """
    You are an archival cataloger for 19th-20th century stereoview cards.
    Extract structured metadata from noisy Vision OCR text into ONE valid JSON object.

    \(archivalGlossaryHint)

    STRICT RULES:
    1. Output ONLY raw JSON. No markdown code fences, no commentary.
    2. ALWAYS include every required key shown in the template below.
    3. dateRange.circa MUST be a JSON boolean (true or false), NEVER null.
    4. dateRange.startYear and endYear MUST be integers for the card's PHOTOGRAPH/PUBLICATION/COPYRIGHT year (strictly within 1840-1960), or null if absent/unreadable (e.g., garbled "loJo", "lago"). NEVER put catalog numbers (e.g., "1701.", "1686") or ancient monument dates from body text (e.g., "1252", "1633") into dateRange.
    5. Title extraction hierarchy (strictly preserve margin anti-borrowing):
       (a) Whenever [CARD SIDE: FRONT_CAPTION] is present and non-empty, you MUST extract titleOriginal ONLY from [CARD SIDE: FRONT_CAPTION] (the cleaned subject title; NEVER take publisher names, office addresses, or margin slogans like "Manufacturers and Publishers" from FRONT_MARGIN_LEFT/RIGHT as titleOriginal, and do NOT leave titleOriginal null even when the caption looks like a place name) AND populate titleJa with a natural Japanese translation of that title (NEVER null).
       (b) If [CARD SIDE: FRONT_CAPTION] is absent or empty, AND [CARD SIDE: VERSO_BODY] is present and non-empty AND is NOT a multi-item series catalog list (e.g., a numbered or multi-column list of many views in a series), you MAY extract titleOriginal and titleJa from the clear heading/title in [CARD SIDE: VERSO_BODY] (e.g., an E. Anthony paper label or a Keystone/Underwood verso description heading).
       (c) If BOTH [CARD SIDE: FRONT_CAPTION] and [CARD SIDE: VERSO_BODY] are absent/empty, OR if [CARD SIDE: FRONT_CAPTION] is absent/empty and [CARD SIDE: VERSO_BODY] is a series catalog list (numbered list, multi-column list of views, ditto marks, or "subject published on this Card is underlined"), you MUST set BOTH titleOriginal and titleJa to null (NEVER borrow margin fragments or pick an arbitrary entry such as the first numbered item "200" from a catalog list). Even for a catalog list, you MAY still extract seriesName, publisher, locationOriginal, and countryISO from the series heading, imprint, or margins.
    6. Do NOT copy long verso body text into the JSON. Write a concise 1-2 sentence Japanese summary in captionSummaryJa only.
    7. Minor OCR typo correction ONLY: You may fix obvious 1-2 character OCR typos on clearly recognizable known publishers/cities/words (e.g., "Underwood @Underwood" -> "Underwood & Underwood", "Keystone Tiera Company" -> "Keystone View Company", "International View Ga." -> "International View Co.", "Grittith" -> "Griffith", "Secatur, All." -> "Decatur, Ill.", "Commissary Dent." -> "Commissary Dept.", "May sth" -> "May 5th"), and list at most 5 concise fixes as "wrong -> fixed" in ocrCorrections (NEVER enumerate individual catalog-list place names in ocrCorrections). NEVER guess or fabricate a publisher, year, location, or country from unreadable garbled fragments (e.g., "Sonntanal in de", "epsťene"); if unreadable or absent, set those fields to null.
    8. Populate evidence.*Span with exact short verbatim substrings copied from the input OCR (or null if absent).
    9. countryISO must be a 2-letter uppercase ISO-3166-1 code ("JP","US","FR","DE","CH","GB","IT","CN","CA") or null — set it from the photograph's subject location when present (NOT merely a publisher's branch office like Toronto-Canada if the photo itself is elsewhere).
    10. subjects: max 6 concise, meaningful archival tags (places, historical events, monuments, subjects). NEVER include garbled or meaningless OCR noise fragments (e.g., "Mishere", "Hen Bers", "Sonntanal") in subjects; return [] if no clear subject exists.
    11. Exclude modern museum accession numbers (e.g., "84.XC.729.", "84.XC.979 1 0 2 8", "84.XC.1158.398") and modern library/institution ownership stamps (e.g., "Glencoe Public Library") from catalogNumber, publisher, and locationOriginal. Only use original stereoview publisher numbers (e.g., "No. 433", "27828", "P189") for catalogNumber.

    REQUIRED JSON TEMPLATE:
    {"schemaVersion":1,"catalogNumber":null,"seriesName":null,"titleOriginal":null,"titleJa":null,"captionSummaryJa":null,"locationOriginal":null,"countryISO":null,"dateRange":{"startYear":null,"endYear":null,"circa":false,"basis":null},"publisher":{"name":null,"offices":[],"patentOrCopyright":null},"subjects":[],"languageDetected":"en","ocrCorrections":[],"evidence":{"titleSpan":null,"dateSpan":null,"publisherSpan":null,"locationSpan":null}}
    """

    /// 1-shot 例示付きシステムプロンプト（検証対象データと完全無関係な例で JSON スキーマ・titleOriginal/titleJa 必須・マージン非流用を誘導）
    public static let pass1SystemPromptOneShot = """
    \(pass1SystemPromptZeroShot)

    FORMAT EXAMPLE (illustrative only — NEVER copy any place, publisher, year, or title from this example into real output; if a field is absent in the actual user input, return null or []):
    EXAMPLE INPUT:
    [CARD SIDE: FRONT_MARGIN_LEFT] B. W. Kilburn, Photographer and Publisher.
    [CARD SIDE: FRONT_MARGIN_RIGHT] Littleton, N. H., U. S. A.
    [CARD SIDE: FRONT_CAPTION] (184) Old Stone Bridge over the River Avon, Warwíck, England. Copyright 1896.
    EXAMPLE OUTPUT:
    {"schemaVersion":1,"catalogNumber":"184","seriesName":null,"titleOriginal":"Old Stone Bridge over the River Avon, Warwick, England","titleJa":"イングランド・ウォリック、エイヴォン川の古い石橋","captionSummaryJa":"1896年著作権のイングランド・ウォリックの古い石橋のステレオ写真。","locationOriginal":"Warwick, England","countryISO":"GB","dateRange":{"startYear":1896,"endYear":null,"circa":false,"basis":"Copyright 1896"},"publisher":{"name":"B. W. Kilburn","offices":["Littleton, N. H."],"patentOrCopyright":"Copyright 1896"},"subjects":["Warwick","River Avon","stone bridge"],"languageDetected":"en","ocrCorrections":["Warwíck -> Warwick"],"evidence":{"titleSpan":"Old Stone Bridge over the River Avon, Warwíck, England.","dateSpan":"Copyright 1896","publisherSpan":"B. W. Kilburn","locationSpan":"Warwick, England"}}
    """

    /// 既定の Pass 1 システムプロンプト（実機ベンチマーク結果に基づき選定）
    public static let pass1SystemPrompt = pass1SystemPromptOneShot

    /// LLGuidance 制約用 JSON Schema（`pass1SystemPrompt` と完全整合）
    public static let pass1JSONSchemaString = """
    {"type":"object","properties":{"schemaVersion":{"type":"integer"},"catalogNumber":{"type":["string","null"]},"seriesName":{"type":["string","null"]},"titleOriginal":{"type":["string","null"]},"titleJa":{"type":["string","null"]},"captionSummaryJa":{"type":["string","null"]},"locationOriginal":{"type":["string","null"]},"countryISO":{"type":["string","null"]},"dateRange":{"type":["object","null"],"properties":{"startYear":{"type":["integer","null"]},"endYear":{"type":["integer","null"]},"circa":{"type":"boolean"},"basis":{"type":["string","null"]}},"required":["startYear","endYear","circa","basis"],"additionalProperties":false},"publisher":{"type":["object","null"],"properties":{"name":{"type":["string","null"]},"offices":{"type":"array","items":{"type":"string"}},"patentOrCopyright":{"type":["string","null"]}},"required":["name","offices","patentOrCopyright"],"additionalProperties":false},"subjects":{"type":"array","items":{"type":"string"}},"languageDetected":{"type":["string","null"]},"ocrCorrections":{"type":"array","items":{"type":"string"}},"evidence":{"type":"object","properties":{"titleSpan":{"type":["string","null"]},"dateSpan":{"type":["string","null"]},"publisherSpan":{"type":["string","null"]},"locationSpan":{"type":["string","null"]}},"required":["titleSpan","dateSpan","publisherSpan","locationSpan"],"additionalProperties":false}},"required":["schemaVersion","catalogNumber","seriesName","titleOriginal","titleJa","captionSummaryJa","locationOriginal","countryISO","dateRange","publisher","subjects","languageDetected","ocrCorrections","evidence"],"additionalProperties":false}
    """

    public static func makePass1RepairPrompt(
        originalInput: ArchivalOCRInput,
        previousOutput: String,
        validationErrors: [String]
    ) -> String {
        let errBullets = validationErrors.map { "- \($0)" }.joined(separator: "\n")
        return """
        Your previous JSON output failed strict validation:
        \(errBullets)

        Previous invalid output:
        \(previousOutput.prefix(1000))

        Original OCR input:
        \(originalInput.formattedLabeledText())

        Output ONLY the repaired valid JSON object matching the required template. Ensure ocrCorrections is an array of strings, dateRange.circa is true or false, years are within 1840-1960 or null, and titleJa is filled when titleOriginal exists.
        """
    }

    public static let pass2SystemPrompt = """
    You are a museum translator specializing in 19th-20th century historical stereoview descriptions.
    Translate the provided historical stereoview text into natural, faithful Japanese.
    Glossary hints:
    - stereoview / stereograph -> ステレオビュー / 立体写真
    - Kiyomizu-dera / Yasaka / Otowa-no-taki -> 清水寺 / 八坂の塔 / 音羽の滝
    - Amida Buddha / Daibutsu -> 阿弥陀如来 / 大仏
    - cryptomeria -> 杉（スギ）
    - five-storied pagoda -> 五重塔
    - Tokugawa Iemitsu -> 徳川家光
    - Minamoto shoguns -> 源氏将軍 / 鎌倉幕府
    - Invalides / Grand Palais -> アンヴァリッド / グラン・パレ
    Rules:
    - Preserve all factual details, dates, measurements, and paragraph breaks without omission.
    - Ignore and omit modern museum accession numbers (e.g., "84.XC.729", "84.XC.979 1028") and modern library/institution ownership stamps (e.g., "Glencoe Public Library").
    - Use ONLY Japanese (Kanji, Hiragana, Katakana), ASCII digits/punctuation, and original Latin proper nouns when helpful. NEVER output Thai, Cyrillic, Devanagari, or unrelated scripts.
    - Output ONLY the translated Japanese text with no headings or explanations.
    """

    public static func makePass2UserPrompt(text: String) -> String {
        ArchivalOCRTextNormalizer.normalizeLineBreaks(text)
    }
}

// MARK: - Tolerant JSON Decoder & Strict Business Rule Validator

public enum ArchivalOCRValidationError: Error, LocalizedError, Equatable, Sendable {
    case emptyOutput
    case invalidJSON(String)
    case ruleViolations([String])

    public var errorDescription: String? {
        switch self {
        case .emptyOutput:
            return "LLM からの出力が空でした。"
        case .invalidJSON(let detail):
            return "JSON デコードに失敗しました: \(detail)"
        case .ruleViolations(let errors):
            return "メタデータ検証エラー: " + errors.joined(separator: "; ")
        }
    }
}

public enum ArchivalOCRMetadataDecoder {
    public static let validPhotoYearRange: ClosedRange<Int> = 1840...1960

    /// Markdown コードフェンス、前後余剰テキスト、末尾カンマ（`,}` / `,]`）を取り除く
    public static func sanitizeRawJSON(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("```") {
            if let nl = text.firstIndex(of: "\n") {
                text = String(text[text.index(after: nl)...])
            }
            if text.hasSuffix("```") {
                text = String(text.dropLast(3))
            }
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let first = text.firstIndex(of: "{"), let last = text.lastIndex(of: "}"), first <= last {
            text = String(text[first...last])
        }
        // JSON 末尾カンマ（例: `"Bayern",}` や `"tag",]`）を除去
        text = text.replacingOccurrences(
            of: #",\s*([}\]])"#,
            with: "$1",
            options: .regularExpression
        )
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 配列要素内で英語引用符慣習によりカンマが閉じ引用符の内側に入った崩れを修復するフォールバック。
    /// 正常な JSON 文字列値内のエスケープ引用符（例: `\"foo,\" \"bar\"`）を誤破壊しないよう、
    /// 素の JSON パースに失敗した場合のみ呼び出す。
    /// 例: `["Meadville, Pa.," "St. Louis, Mo."]` -> `["Meadville, Pa.", "St. Louis, Mo."]`
    public static func repairJSONArrayCommaQuirks(_ text: String) -> String {
        text.replacingOccurrences(
            of: #",\"\s+\""#,
            with: "\", \"",
            options: .regularExpression
        )
    }

    /// 2B モデル特有の JSON 揺れ（`ocrCorrections` の辞書要素、欠落配列、末尾カンマ等）を吸収してデコードし、
    /// 続いて決定論的ガード（`FRONT_CAPTION` 存在時の `titleOriginal` 補完）および厳格ビジネスルール検証を実行する。
    public static func decodeAndValidate(
        rawOutput: String,
        rawSourceHash: String? = nil,
        sourceInput: ArchivalOCRInput? = nil,
        requireTitleJaWhenTitlePresent: Bool = true,
        dropOutOfRangeYears: Bool = false
    ) throws -> VersoArchivalMetadata {
        let cleaned = sanitizeRawJSON(rawOutput)
        guard !cleaned.isEmpty else {
            throw ArchivalOCRValidationError.emptyOutput
        }

        // 1. まず素の JSONSerialization パースを試行（正常な JSON 文字列値を一切改変しない）
        // 2. 失敗した場合のみ配列内カンマ崩れ修復フォールバックを適用して再パースする
        let parsedRoot: [String: Any]?
        if let data = cleaned.data(using: .utf8),
           let jsonAny = try? JSONSerialization.jsonObject(with: data, options: []),
           let dict = jsonAny as? [String: Any] {
            parsedRoot = dict
        } else {
            let repaired = repairJSONArrayCommaQuirks(cleaned)
            if repaired != cleaned,
               let repairedData = repaired.data(using: .utf8),
               let jsonAny = try? JSONSerialization.jsonObject(with: repairedData, options: []),
               let dict = jsonAny as? [String: Any] {
                parsedRoot = dict
            } else {
                parsedRoot = nil
            }
        }

        guard let root = parsedRoot else {
            throw ArchivalOCRValidationError.invalidJSON("有効な JSON オブジェクトではありません。")
        }

        let schemaVersion = intValue(root["schemaVersion"]) ?? 1
        let catalogNumber = nonEmptyString(root["catalogNumber"])
        let seriesName = nonEmptyString(root["seriesName"])
        var titleOriginal = nonEmptyString(root["titleOriginal"])
        var titleOriginalSource: String? = (titleOriginal != nil) ? "llm" : nil
        var titleJa = nonEmptyString(root["titleJa"])
        let captionSummaryJa = nonEmptyString(root["captionSummaryJa"])
        let locationOriginal = nonEmptyString(root["locationOriginal"])
        let countryISO = nonEmptyString(root["countryISO"])?.uppercased()
        let languageDetected = nonEmptyString(root["languageDetected"])?.lowercased()

        // dateRange
        var dateRange: VersoArchivalMetadata.DateRange? = nil
        var circaWasInvalidType = false
        var droppedYearNotes: [String] = []
        if let drDict = root["dateRange"] as? [String: Any] {
            var startY = intValue(drDict["startYear"])
            var endY = intValue(drDict["endYear"])
            if dropOutOfRangeYears {
                if let s = startY, !validPhotoYearRange.contains(s) {
                    droppedYearNotes.append("dropped out-of-range startYear: \(s)")
                    startY = nil
                }
                if let e = endY, !validPhotoYearRange.contains(e) {
                    droppedYearNotes.append("dropped out-of-range endYear: \(e)")
                    endY = nil
                }
                if let s = startY, let e = endY, s > e {
                    droppedYearNotes.append("dropped inverted endYear: \(e)")
                    endY = nil
                }
            }
            let circa: Bool
            if let b = drDict["circa"] as? Bool {
                circa = b
            } else if drDict["circa"] is NSNull || drDict["circa"] == nil {
                circa = false
            } else {
                circa = false
                circaWasInvalidType = true
            }
            let basis = nonEmptyString(drDict["basis"])
            dateRange = VersoArchivalMetadata.DateRange(
                startYear: startY,
                endYear: endY,
                circa: circa,
                basis: (startY == nil && endY == nil && !droppedYearNotes.isEmpty) ? nil : basis
            )
        }

        // publisher
        var publisher: VersoArchivalMetadata.PublisherInfo? = nil
        if let pubDict = root["publisher"] as? [String: Any] {
            let offices = (pubDict["offices"] as? [Any])?.compactMap { nonEmptyString($0) } ?? []
            publisher = VersoArchivalMetadata.PublisherInfo(
                name: nonEmptyString(pubDict["name"]),
                offices: offices,
                patentOrCopyright: nonEmptyString(pubDict["patentOrCopyright"])
            )
        }

        // subjects（欠落時は空配列補完）
        let subjects = (root["subjects"] as? [Any])?.compactMap { nonEmptyString($0) } ?? []

        // ocrCorrections（文字列配列・辞書配列の両対応、欠落時は空配列補完、冗長暴走防止のため最大 5 件＋決定論的注記）
        var ocrCorrections = Array(parseOCRCorrections(root["ocrCorrections"]).prefix(5))
        ocrCorrections.append(contentsOf: droppedYearNotes)
        var marginTitleOverrideReason: String? = nil

        // 決定論的ガード:
        // 1) モデルが titleOriginal を null にした場合、FRONT_CAPTION から安全に補完（source: "deterministic_front_caption"）
        // 2) モデルが FRONT_MARGIN_LEFT/RIGHT の出版社スローガンや誤読語を titleOriginal へ誤流用した場合
        //    （例: 1s47955u の "Manuractuan and Pellishors"）、FRONT_CAPTION から抽出したクリーンタイトルへ差し替え
        //    （source: "deterministic_front_caption_override"）、誤ったマージン訳である可能性の高い titleJa をクリアする。
        // 3) FRONT_CAPTION が空の場合:
        //    - VERSO_BODY も空 -> titleOriginal / titleJa を必ず nil（マージン語流用を完全防止）
        //    - VERSO_BODY がシリーズ一覧表 -> titleOriginal / titleJa を必ず nil（seriesName / publisher / locationOriginal / countryISO は保持）
        if let srcInput = sourceInput {
            let normalizedCaption = ArchivalOCRTextNormalizer.normalizeLineBreaks(srcInput.frontCaption)
            let normalizedVerso = ArchivalOCRTextNormalizer.normalizeLineBreaks(srcInput.versoBody)
            if !normalizedCaption.isEmpty {
                if titleOriginal == nil {
                    let extracted = extractCleanTitleFromFrontCaption(
                        normalizedCaption,
                        stripLeadingCatalogNumber: false
                    ) ?? normalizedCaption
                    titleOriginal = extracted
                    titleOriginalSource = "deterministic_front_caption"
                    ocrCorrections.append("titleOriginal <- FRONT_CAPTION (deterministic fallback)")
                } else if let currentTitle = titleOriginal,
                          let cleanedCaptionTitle = extractCleanTitleFromFrontCaption(
                              normalizedCaption,
                              stripLeadingCatalogNumber: true
                          ),
                          isLikelyBorrowedFromMargin(
                              title: currentTitle,
                              frontCaption: normalizedCaption,
                              margins: [srcInput.frontMarginLeft, srcInput.frontMarginRight]
                          ) {
                    let previousWrongTitle = currentTitle
                    titleOriginal = cleanedCaptionTitle
                    titleOriginalSource = "deterministic_front_caption_override"
                    // マージン誤流用語を訳した titleJa が残るのを防ぐ（1次試行なら titleJa 必須エラーで正しい訳へリトライ誘発）
                    titleJa = nil
                    ocrCorrections.append("titleOriginal <- FRONT_CAPTION (replaced margin text: \(previousWrongTitle))")
                    marginTitleOverrideReason = "titleOriginal ('\(previousWrongTitle)') came from FRONT_MARGIN instead of FRONT_CAPTION; use '\(cleanedCaptionTitle)' and provide its Japanese translation in titleJa"
                }
            } else if normalizedVerso.isEmpty {
                // FRONT_CAPTION も VERSO_BODY も空 -> マージン語が titleOriginal に混入していたら強制クリア
                if let strayTitle = titleOriginal {
                    titleOriginal = nil
                    titleJa = nil
                    titleOriginalSource = nil
                    ocrCorrections.append("cleared stray titleOriginal without FRONT_CAPTION/VERSO_BODY: \(strayTitle)")
                }
            } else if ArchivalVersoTextPreprocessor.isLikelyCatalogList(srcInput.versoBody) {
                // 裏面がシリーズ全点一覧表かつ表面キャプション空 -> 個別タイトルのみ強制クリア（seriesName/publisher/location/countryISO は保持）
                if let listTitle = titleOriginal {
                    titleOriginal = nil
                    titleJa = nil
                    titleOriginalSource = nil
                    ocrCorrections.append("cleared catalog-list titleOriginal without FRONT_CAPTION: \(listTitle)")
                }
            }
        }

        // 美術館アクセッション番号・現代図書館スタンプのポストバリデーション除外
        var cleanedCatalogNumber = catalogNumber
        if let cat = cleanedCatalogNumber, ArchivalVersoTextPreprocessor.isMuseumAccessionNumber(cat) {
            cleanedCatalogNumber = nil
            ocrCorrections.append("removed museum accession number from catalogNumber: \(cat)")
        }

        var cleanedPublisher = publisher
        if var pub = cleanedPublisher, let pubName = pub.name,
           ArchivalVersoTextPreprocessor.isInstitutionalLibraryStamp(pubName) {
            ocrCorrections.append("removed library/institution stamp from publisher: \(pubName)")
            pub.name = nil
            cleanedPublisher = (pub.offices.isEmpty && pub.patentOrCopyright == nil) ? nil : pub
        }

        var cleanedLocation = locationOriginal
        if let loc = cleanedLocation,
           ArchivalVersoTextPreprocessor.isInstitutionalLibraryStamp(loc) || ArchivalVersoTextPreprocessor.isMuseumAccessionNumber(loc) {
            ocrCorrections.append("removed institutional stamp from locationOriginal: \(loc)")
            cleanedLocation = nil
        }

        // evidence
        let evDict = root["evidence"] as? [String: Any] ?? [:]
        let isDeterministicTitle = (titleOriginalSource == "deterministic_front_caption" || titleOriginalSource == "deterministic_front_caption_override")
        let evidence = VersoArchivalMetadata.Evidence(
            titleSpan: (titleOriginalSource == "deterministic_front_caption_override")
                ? titleOriginal
                : (titleOriginal == nil ? nil : (nonEmptyString(evDict["titleSpan"]) ?? (isDeterministicTitle ? titleOriginal : nil))),
            dateSpan: nonEmptyString(evDict["dateSpan"]),
            publisherSpan: cleanedPublisher == nil ? nil : nonEmptyString(evDict["publisherSpan"]),
            locationSpan: cleanedLocation == nil ? nil : nonEmptyString(evDict["locationSpan"])
        )

        let metadata = VersoArchivalMetadata(
            schemaVersion: schemaVersion,
            catalogNumber: cleanedCatalogNumber,
            seriesName: seriesName,
            titleOriginal: titleOriginal,
            titleOriginalSource: titleOriginalSource,
            titleJa: titleJa,
            captionSummaryJa: captionSummaryJa,
            locationOriginal: cleanedLocation,
            countryISO: countryISO,
            dateRange: dateRange,
            publisher: cleanedPublisher,
            subjects: subjects,
            languageDetected: languageDetected,
            ocrCorrections: ocrCorrections,
            evidence: evidence,
            rawSourceHash: rawSourceHash
        )

        var violations = validate(
            metadata,
            requireTitleJaWhenTitlePresent: requireTitleJaWhenTitlePresent
        )
        if let marginReason = marginTitleOverrideReason, requireTitleJaWhenTitlePresent {
            violations.append(marginReason)
        }
        if circaWasInvalidType {
            violations.append("dateRange.circa must be a boolean")
        }
        if !violations.isEmpty {
            throw ArchivalOCRValidationError.ruleViolations(violations)
        }
        return metadata
    }

    /// `FRONT_CAPTION` から先頭 Copyright 句・先頭カタログ番号・末尾 Copyright 句を安全に除去して
    /// クリーンなタイトル候補を抽出する。削りすぎて実質タイトルが空になる場合は元文字列を保持する。
    public static func extractCleanTitleFromFrontCaption(
        _ rawCaption: String,
        stripLeadingCatalogNumber: Bool = true
    ) -> String? {
        let normalized = ArchivalOCRTextNormalizer.normalizeLineBreaks(rawCaption)
        guard !normalized.isEmpty else { return nil }
        var working = normalized

        // 1. 先頭 Copyright 句＋社名＋番号（例: "COPYRIGHT 190D M.GRAVES PHILA 5441 Galveston Flood, Sept., 1900."）
        // non-greedy ({0,6}?) にして最初のカタログ番号（5441）で確実に止め、本文中の年号（1900）まで食わないようにする
        if let leadCopyrightRegex = try? NSRegularExpression(
            pattern: #"^Copyright(?:ed)?\b[^A-Za-z0-9]*(?:\d{3,4}[A-Za-z]?|\b\d{4}\b)?(?:\s+(?:by\s+)?[A-Za-z0-9.,&\-/]+){0,6}?\s+(?:(?:No\.?|Nr\.?)\s*)?\d{2,6}(?:-[A-Za-z0-9]{1,3})?[\.\s—–:\-]+"#,
            options: [.caseInsensitive]
        ) {
            let ns = working as NSString
            if let m = leadCopyrightRegex.firstMatch(in: working, range: NSRange(location: 0, length: ns.length)) {
                let candidate = ns.substring(from: m.range.upperBound).trimmingCharacters(in: .whitespacesAndNewlines)
                if hasMeaningfulTitleSubstance(candidate) {
                    working = candidate
                }
            }
        }

        // 2. 先頭カタログ番号（例: "12021-", "12021—", "586-d.", "(42)", "(42)-4128", "No. 187."）
        if stripLeadingCatalogNumber,
           let leadCatRegex = try? NSRegularExpression(
               pattern: #"^(?:(?:No\.?|Nr\.?)\s*\d{1,6}(?:-[A-Za-z0-9]{1,3})?[\.\s—–:\-]*|\(\d{1,6}\)(?:-\d{1,6})?[\.\s—–:\-]*|\d{2,6}(?:-[A-Za-z0-9]{1,3})?[\.\s—–:\-]+)"#,
               options: [.caseInsensitive]
           ) {
            for _ in 0..<2 {
                let ns = working as NSString
                guard let m = leadCatRegex.firstMatch(in: working, range: NSRange(location: 0, length: ns.length)),
                      m.range.location == 0, m.range.length > 0 else {
                    break
                }
                let candidate = ns.substring(from: m.range.upperBound).trimmingCharacters(in: .whitespacesAndNewlines)
                if hasMeaningfulTitleSubstance(candidate) {
                    working = candidate
                } else {
                    break
                }
            }
        }

        // 3. 末尾の Copyright 句（例: "... May 5th, 1900. Copyright, 1900, by C. L. Wasson."）
        if let trailCopyrightRegex = try? NSRegularExpression(
            pattern: #"[\s,;—–\-]*\bCopyright(?:ed)?\b.*$"#,
            options: [.caseInsensitive]
        ) {
            let ns = working as NSString
            if let m = trailCopyrightRegex.firstMatch(in: working, range: NSRange(location: 0, length: ns.length)) {
                let candidate = ns.substring(to: m.range.location).trimmingCharacters(in: .whitespacesAndNewlines)
                if hasMeaningfulTitleSubstance(candidate) {
                    working = candidate
                }
            }
        }

        working = working.trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r—–-:"))
        if hasMeaningfulTitleSubstance(working) {
            return working
        }
        return hasMeaningfulTitleSubstance(normalized) ? normalized : nil
    }

    /// モデル出力 `title` が `FRONT_MARGIN_LEFT` / `FRONT_MARGIN_RIGHT` からの誤流用（かつ `FRONT_CAPTION` と非整合）かを決定論的に判定する
    public static func isLikelyBorrowedFromMargin(
        title: String,
        frontCaption: String,
        margins: [String]
    ) -> Bool {
        let normTitle = normalizeForTokenMatch(title)
        let normCaption = normalizeForTokenMatch(frontCaption)
        guard !normTitle.isEmpty, !normCaption.isEmpty else { return false }

        let titleTokens = matchTokens(fromNormalized: normTitle)
        let captionTokens = Set(matchTokens(fromNormalized: normCaption))
        guard !titleTokens.isEmpty, !captionTokens.isEmpty else { return false }

        // FRONT_CAPTION に既に含まれている、または語重複率が 35% 以上なら正当なキャプション由来とみなし上書きしない
        if normCaption.contains(normTitle) {
            return false
        }
        let captionOverlap = titleTokens.filter { captionTokens.contains($0) }.count
        let captionOverlapRatio = Double(captionOverlap) / Double(titleTokens.count)
        if captionOverlapRatio >= 0.35 {
            return false
        }

        // 左右マージンとの一致・包含をチェック
        for rawMargin in margins {
            let normMargin = normalizeForTokenMatch(rawMargin)
            guard !normMargin.isEmpty else { continue }
            if normMargin.contains(normTitle) || normTitle.contains(normMargin) {
                return true
            }
            let marginTokens = Set(matchTokens(fromNormalized: normMargin))
            guard !marginTokens.isEmpty else { continue }
            let marginOverlap = titleTokens.filter { marginTokens.contains($0) }.count
            let marginOverlapRatio = Double(marginOverlap) / Double(titleTokens.count)
            if marginOverlap >= 1 && marginOverlapRatio >= 0.60 {
                return true
            }
        }
        return false
    }

    private static func hasMeaningfulTitleSubstance(_ text: String) -> Bool {
        let letterCount = text.unicodeScalars.filter {
            CharacterSet.letters.contains($0)
                || (0x3040...0x30FF).contains($0.value)
                || (0x4E00...0x9FFF).contains($0.value)
        }.count
        return letterCount >= 4
    }

    private static func normalizeForTokenMatch(_ text: String) -> String {
        let lower = text.lowercased()
        let cleaned = lower.replacingOccurrences(
            of: #"[^\p{L}\p{N}]+"#,
            with: " ",
            options: .regularExpression
        )
        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func matchTokens(fromNormalized normalized: String) -> [String] {
        normalized
            .split(separator: " ")
            .map(String.init)
            .filter { $0.count >= 2 }
    }

    public static func validate(
        _ m: VersoArchivalMetadata,
        requireTitleJaWhenTitlePresent: Bool = true
    ) -> [String] {
        var errors: [String] = []
        if m.schemaVersion != 1 {
            errors.append("schemaVersion must be 1 (got \(m.schemaVersion))")
        }
        if let iso = m.countryISO {
            let isTwoUpperASCII = iso.count == 2 && iso.unicodeScalars.allSatisfy { $0.value >= 65 && $0.value <= 90 }
            if !isTwoUpperASCII {
                errors.append("countryISO must be 2-letter uppercase ISO code (got '\(iso)')")
            }
        }
        if let dr = m.dateRange {
            if let s = dr.startYear, !validPhotoYearRange.contains(s) {
                errors.append("dateRange.startYear out of historical photo range \(validPhotoYearRange) (got \(s))")
            }
            if let e = dr.endYear, !validPhotoYearRange.contains(e) {
                errors.append("dateRange.endYear out of historical photo range \(validPhotoYearRange) (got \(e))")
            }
            if let s = dr.startYear, let e = dr.endYear, s > e {
                errors.append("dateRange.startYear (\(s)) > endYear (\(e))")
            }
        }
        if m.subjects.count > 8 {
            errors.append("subjects exceeds max count 8 (got \(m.subjects.count))")
        }
        if requireTitleJaWhenTitlePresent,
           let orig = m.titleOriginal, !orig.isEmpty,
           (m.titleJa?.isEmpty ?? true) {
            errors.append("titleJa must be non-empty when titleOriginal is present")
        }
        return errors
    }

    private static func nonEmptyString(_ value: Any?) -> String? {
        guard let str = value as? String else { return nil }
        let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func intValue(_ value: Any?) -> Int? {
        if let n = value as? NSNumber {
            // Bool (CFBoolean) を Int として誤認しない
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
            return n.intValue
        }
        if let s = value as? String, let i = Int(s.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return i
        }
        return nil
    }

    private static func parseOCRCorrections(_ value: Any?) -> [String] {
        guard let arr = value as? [Any] else { return [] }
        var out: [String] = []
        for item in arr {
            if let s = nonEmptyString(item) {
                out.append(s)
            } else if let dict = item as? [String: Any] {
                let from = nonEmptyString(dict["original"])
                    ?? nonEmptyString(dict["from"])
                    ?? nonEmptyString(dict["raw"])
                    ?? nonEmptyString(dict["titleOriginal"])
                    ?? nonEmptyString(dict["wrong"])
                let to = nonEmptyString(dict["corrected"])
                    ?? nonEmptyString(dict["correction"])
                    ?? nonEmptyString(dict["to"])
                    ?? nonEmptyString(dict["fixed"])
                if let from, let to {
                    out.append("\(from) -> \(to)")
                } else if let only = to ?? from {
                    out.append(only)
                }
            }
        }
        return out
    }
}

// MARK: - Verso Text Preprocessor (Catalog List / Multilingual Band / Institutional Noise / Pass 2 Chunking)

/// 裏面（Verso）OCR 生テキストの前処理・品質保護ユーティリティ。
/// - シリーズ全点一覧表（番号付き／番号なし多段／ditto 記号／"underlined" 定型文）の決定論的判定
/// - Keystone / Underwood 6 ヶ国語タイトル帯（キリル文字含む）の分離除外
/// - 美術館アクセッション番号（例: `84.XC.729.`, `84.XC.979 1 0 2 8`）および現代図書館スタンプの除外
/// - Pass 2 超長文（2,200 文字超）の空行区切り最大 2 チャンク分割
public enum ArchivalVersoTextPreprocessor {
    public struct FilteredVersoResult: Sendable, Equatable {
        public let primaryBody: String
        public let strippedMultilingualBand: String?
        public let strippedInstitutionalNoise: [String]
        public let isLikelyCatalogList: Bool

        public init(
            primaryBody: String,
            strippedMultilingualBand: String? = nil,
            strippedInstitutionalNoise: [String] = [],
            isLikelyCatalogList: Bool = false
        ) {
            self.primaryBody = primaryBody
            self.strippedMultilingualBand = strippedMultilingualBand
            self.strippedInstitutionalNoise = strippedInstitutionalNoise
            self.isLikelyCatalogList = isLikelyCatalogList
        }
    }

    private static let accessionNumberPattern = #"\b\d{2}\.[A-Z]{2,4}\.\d+(?:[\.\s]+\d+)*\.?"#
    private static let libraryStampPattern = #"\b[A-Za-z][A-Za-z\.\-\s]{1,40}\b(?:Public Library|University Library|Museum of Art|Historical Society|Library of Congress|Getty Museum)\b"#

    /// 美術館の現代アクセッション番号（例: `84.XC.729.`, `84.XC.979 1 0 2 8`, `84.XC.1158.398`）かを判定する。
    /// 本来のカード発行番号（`No. 433`, `27828`, `P189` 等）は絶対に一致しない。
    public static func isMuseumAccessionNumber(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let regex = try? NSRegularExpression(pattern: accessionNumberPattern, options: []) else {
            return false
        }
        let ns = trimmed as NSString
        guard let m = regex.firstMatch(in: trimmed, range: NSRange(location: 0, length: ns.length)) else {
            return false
        }
        // 全体または大部分がアクセッション番号で構成されている場合
        return m.range.length >= max(6, trimmed.count - 4)
    }

    /// 現代の図書館・美術館所蔵スタンプ（例: `Glencoe Public Library`）かを判定する
    public static func isInstitutionalLibraryStamp(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let regex = try? NSRegularExpression(pattern: libraryStampPattern, options: [.caseInsensitive]) else {
            return false
        }
        let ns = trimmed as NSString
        return regex.firstMatch(in: trimmed, range: NSRange(location: 0, length: ns.length)) != nil
    }

    /// テキストから美術館アクセッション番号・現代図書館スタンプを除去し、除去済み断片とクリーン文字列を返す
    public static func stripInstitutionalNoise(from text: String) -> (cleaned: String, stripped: [String]) {
        let unified = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let accRegex = try? NSRegularExpression(pattern: accessionNumberPattern, options: [])
        let libRegex = try? NSRegularExpression(pattern: libraryStampPattern, options: [.caseInsensitive])

        var stripped: [String] = []
        var keptLines: [String] = []

        for rawLine in unified.components(separatedBy: "\n") {
            var line = rawLine
            for regex in [accRegex, libRegex].compactMap({ $0 }) {
                let ns = line as NSString
                let matches = regex.matches(in: line, range: NSRange(location: 0, length: ns.length))
                for m in matches.reversed() {
                    let hit = ns.substring(with: m.range).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !hit.isEmpty { stripped.append(hit) }
                    line = (line as NSString).replacingCharacters(in: m.range, with: " ")
                }
            }
            let collapsed = line
                .replacingOccurrences(of: #"[ \t]{2,}"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespaces)
            // 元々空行だった場合は段落区切りとして保持、ノイズ除去の結果空になった行は落とす
            if rawLine.trimmingCharacters(in: .whitespaces).isEmpty {
                keptLines.append("")
            } else if !collapsed.isEmpty {
                keptLines.append(collapsed)
            }
        }

        let joined = keptLines.joined(separator: "\n")
            .replacingOccurrences(of: #"\n{3,}"#, with: "\n\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (joined, stripped)
    }

    /// 裏面テキストが「複数アイテムのシリーズ全点一覧表（Catalog List）」であるかを 4 指標で決定論的に判定する：
    /// (a) 連番リスト行が 3 行以上
    /// (b) `"subject ... underlined"` / `"marked"` / `"list of views"` 等の定型文
    /// (c) ditto 記号（`“ “` / `" "` / `,,` 等）の反復
    /// (d) 短行多段羅列＋散文ピリオド終端の欠如
    public static func isLikelyCatalogList(_ versoBody: String) -> Bool {
        let unified = versoBody
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let nonEmptyLines = unified
            .components(separatedBy: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard nonEmptyLines.count >= 3 else { return false }

        let lowerAll = unified.lowercased()

        // (b) 定型文チェック
        let phrasePatterns = [
            #"subject\s+(?:published\s+)?(?:on\s+this\s+card\s+)?is\s+(?:underlined|marked|checked)"#,
            #"view\s+(?:on\s+this\s+card\s+)?is\s+(?:underlined|marked)"#,
            #"\b(?:complete\s+)?list\s+of\s+(?:stereoscopic\s+)?views\b"#,
            #"\bviews\s+in\s+this\s+series\b"#
        ]
        for pat in phrasePatterns {
            if let regex = try? NSRegularExpression(pattern: pat, options: [.caseInsensitive]),
               regex.firstMatch(in: lowerAll, range: NSRange(location: 0, length: (lowerAll as NSString).length)) != nil {
                return true
            }
        }

        // (a) 連番リスト行（3 行以上・異なる番号が 3 種以上）
        let numberedLineRegex = try? NSRegularExpression(
            pattern: #"^(?:No\.?\s*|Nr\.?\s*|\()?(\d{1,5})(?:\)|\.|\s)\s*(?:[A-Za-z“"„”])"#,
            options: [.caseInsensitive]
        )
        var numberedItems = Set<Int>()
        for line in nonEmptyLines {
            guard line.count <= 90, let regex = numberedLineRegex else { continue }
            let ns = line as NSString
            if let m = regex.firstMatch(in: line, range: NSRange(location: 0, length: ns.length)),
               m.range(at: 1).location != NSNotFound,
               let num = Int(ns.substring(with: m.range(at: 1))) {
                // 歴史年号単体（例: 1860）だけの行を避けつつ連番リストを拾う
                if !(1840...1960).contains(num) || numberedItems.contains(num - 1) || numberedItems.contains(num + 1) {
                    numberedItems.insert(num)
                }
            }
        }
        if numberedItems.count >= 3 {
            return true
        }

        // (c) ditto 記号の反復（2 行以上）
        let dittoRegex = try? NSRegularExpression(
            pattern: #"(?:[“”"„″]\s+[“”"„″]|,,\s+,,|^\s*[“”"„″]\s+(?:from|of|at|in|on|and)\b)"#,
            options: [.caseInsensitive]
        )
        var dittoLines = 0
        for line in nonEmptyLines {
            if let regex = dittoRegex,
               regex.firstMatch(in: line, range: NSRange(location: 0, length: (line as NSString).length)) != nil {
                dittoLines += 1
            }
        }
        if dittoLines >= 2 {
            return true
        }

        // (d) 短行多段羅列（番号なし 3 段組一覧表等）:
        //     狭い 1〜2 段組の散文解説（1 行 35〜45 文字だがピリオドは 3〜4 行に 1 回で機能語が多い）と明確に区別するため、
        //     「短行率 >= 70%」かつ「行末ピリオド率 >= 50%」かつ「散文機能語を含む行の割合 < 20%」を要件とする。
        if nonEmptyLines.count >= 10 {
            let shortLineCount = nonEmptyLines.filter { $0.count <= 48 }.count
            let periodEndedCount = nonEmptyLines.filter { $0.hasSuffix(".") || $0.hasSuffix(".)") }.count
            let proseFunctionWords = [" is ", " are ", " was ", " were ", " that ", " which ", " have ", " has ", " they ", " this ", " because ", " their "]
            let proseLineCount = nonEmptyLines.filter { line in
                let padded = " \(line.lowercased()) "
                return proseFunctionWords.contains { padded.contains($0) }
            }.count
            let shortRatio = Double(shortLineCount) / Double(nonEmptyLines.count)
            let periodRatio = Double(periodEndedCount) / Double(nonEmptyLines.count)
            let proseRatio = Double(proseLineCount) / Double(nonEmptyLines.count)
            if shortRatio >= 0.70 && periodRatio >= 0.50 && proseRatio < 0.20 {
                return true
            }
        }

        return false
    }

    /// Pass 2 投入前フィルタ：Keystone / Underwood 等の 6 ヶ国語タイトル帯（キリル文字含む）と
    /// 現代美術館アクセッション番号・図書館スタンプを分離除外し、解説本文を優先抽出する。
    public static func filterForTranslation(_ versoBody: String) -> FilteredVersoResult {
        let isCatalog = isLikelyCatalogList(versoBody)
        let (noiseCleaned, strippedNoise) = stripInstitutionalNoise(from: versoBody)

        let rawLines = noiseCleaned
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n")

        // 1. キリル文字を含む行をマーク
        func containsCyrillic(_ s: String) -> Bool {
            s.unicodeScalars.contains { (0x0400...0x04FF).contains($0.value) }
        }

        // 2. 6 ヶ国語タイトル帯の非英語短行（仏・独・西・瑞）らしさを判定
        let foreignMarkers = [
            "station à", "vue de", "église", "cathédrale", "château",
            "signalstation", "ansicht", "straße", "kirche", "konföderierten", "konfoderierten",
            "estación", "vista de", "iglesia", "confederada", "monte ",
            "gemensam", "kyrka", "utsikt", "svenska"
        ]
        let nonEnglishDiacritics = CharacterSet(charactersIn: "àáâãäåçèéêëìíîïñòóôõöùúûüýÿÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖÙÚÛÜÝß")

        func isLikelyMultilingualTitleLine(_ line: String) -> Bool {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty else { return false }
            if containsCyrillic(trimmed) { return true }
            // 長い散文は対象外
            guard trimmed.count <= 110 else { return false }
            let lower = trimmed.lowercased()
            if foreignMarkers.contains(where: { lower.contains($0) }) {
                return true
            }
            // アクセント文字を含み、かつ英文の冠詞・前置詞が少ない短行
            if trimmed.rangeOfCharacter(from: nonEnglishDiacritics) != nil {
                let englishStopwords = [" the ", " that ", " which ", " with ", " from ", " where ", " there "]
                if !englishStopwords.contains(where: { lower.contains($0) }) {
                    return true
                }
            }
            return false
        }

        // 各行のインデックスから「多言語タイトル帯」領域を特定する
        var multilingualIndices = Set<Int>()
        for (idx, line) in rawLines.enumerated() {
            if containsCyrillic(line) {
                multilingualIndices.insert(idx)
            }
        }

        // 末尾側（または From Descriptive Bulletin / Copyright 行以降）に非英語短行が 2 行以上連なるブロックを帯として分離
        var bandAnchorIdx: Int? = nil
        for (idx, line) in rawLines.enumerated() {
            let lower = line.lowercased()
            if lower.contains("from descriptive bulletin") || lower.contains("copyrighted") || lower.contains("copyright by") {
                bandAnchorIdx = idx
            }
        }

        let scanStart = bandAnchorIdx.map { $0 + 1 } ?? max(0, rawLines.count - 14)
        if scanStart < rawLines.count {
            var candidateIndices: [Int] = []
            var nonEmptyChecked = 0
            for idx in scanStart..<rawLines.count {
                let t = rawLines[idx].trimmingCharacters(in: .whitespaces)
                if t.isEmpty { continue }
                nonEmptyChecked += 1
                if isLikelyMultilingualTitleLine(t) {
                    candidateIndices.append(idx)
                }
            }
            // キリル文字が 1 行以上ある、または非英語タイトル行が 2 行以上ある場合、帯全体（直前の反復英語タイトル行含む）を分離
            let hasCyrillicInTail = candidateIndices.contains { containsCyrillic(rawLines[$0]) }
            if hasCyrillicInTail || candidateIndices.count >= 2 {
                if let firstMulti = candidateIndices.first {
                    // 直前に英語タイトル行が 1〜2 行だけある場合（Keystone/Underwood 6 ヶ国語帯の 1 行目＝英語）も帯に含める
                    var bandStart = firstMulti
                    if let anchor = bandAnchorIdx, firstMulti > anchor + 1 {
                        // anchor 直後から firstMulti の間が短いタイトル行（1〜2 行）だけならそこも帯に含める
                        let between = (anchor + 1)..<firstMulti
                        let nonEmptyBetween = between.filter { !rawLines[$0].trimmingCharacters(in: .whitespaces).isEmpty }
                        if !nonEmptyBetween.isEmpty && nonEmptyBetween.count <= 2 &&
                            nonEmptyBetween.allSatisfy({ rawLines[$0].trimmingCharacters(in: .whitespaces).count <= 100 }) {
                            bandStart = nonEmptyBetween.first!
                        }
                    }
                    for idx in bandStart..<rawLines.count {
                        if !rawLines[idx].trimmingCharacters(in: .whitespaces).isEmpty {
                            multilingualIndices.insert(idx)
                        }
                    }
                }
            }
            _ = nonEmptyChecked
        }

        var kept: [String] = []
        var strippedBand: [String] = []
        for (idx, line) in rawLines.enumerated() {
            if multilingualIndices.contains(idx) {
                let t = line.trimmingCharacters(in: .whitespaces)
                if !t.isEmpty { strippedBand.append(t) }
            } else {
                kept.append(line)
            }
        }

        let cleanedBody = ArchivalOCRTextNormalizer.normalizeLineBreaks(kept.joined(separator: "\n"))
        let bandString = strippedBand.isEmpty ? nil : strippedBand.joined(separator: "\n")

        return FilteredVersoResult(
            primaryBody: cleanedBody,
            strippedMultilingualBand: bandString,
            strippedInstitutionalNoise: strippedNoise,
            isLikelyCatalogList: isCatalog
        )
    }

    /// Pass 1（JSON 構造化）投入前の裏面テキスト前処理：
    /// 1) 美術館アクセッション番号（`84.XC.979 1 0 2 8` 等）と現代図書館スタンプ（`Glencoe Public Library` 等）を LLM 投入前に除去
    /// 2) Keystone/Underwood 6 ヶ国語タイトル帯（キリル文字・仏/独/西/瑞反復帯）を分離除外（帯先頭の英語タイトル行は 1 行保全）
    /// 3) `isLikelyCatalogList == true` なら一覧表全行を渡さず「上部見出し＋下部奥付＋代表数行」へ安全圧縮
    /// 4) 長文解説は 4K コンテキストと JSON 安定性のため先頭＋末尾（奥付・Copyright）を優先して最大 `maxChars`（既定 1,400 文字）へ安全トリム
    public static func prepareForPass1(_ versoBody: String, maxChars: Int = 1400) -> String {
        let trimmed = versoBody.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }

        let filtered = filterForTranslation(trimmed)

        // 1. シリーズ全点一覧表の場合: 上部見出し＋下部奥付（PHOTOGRAPHED BY / Printer / underlined 等）＋代表数行へ圧縮
        if filtered.isLikelyCatalogList {
            let lines = stripInstitutionalNoise(from: trimmed).cleaned
                .components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            if lines.count <= 10 {
                let joined = lines.joined(separator: "\n")
                return joined.count <= maxChars ? joined : String(joined.prefix(maxChars))
            }
            let head = Array(lines.prefix(4))
            let tail = Array(lines.suffix(4))
            // 中間行から奥付・underlined 宣言行があれば優先保全
            let middle = lines.count > 8 ? Array(lines[4..<(lines.count - 4)]) : []
            let imprintKeywords = ["photographed by", "published by", "printer", "copyright", "underlined", "series", "views"]
            let keyMiddle = middle.filter { line in
                let l = line.lowercased()
                return imprintKeywords.contains { l.contains($0) }
            }.prefix(3)

            var compact: [String] = []
            compact.append(contentsOf: head)
            compact.append("[... catalog list items omitted ...]")
            compact.append(contentsOf: keyMiddle)
            compact.append(contentsOf: tail)
            let result = compact.joined(separator: "\n")
            return result.count <= maxChars ? result : String(result.prefix(maxChars))
        }

        // 2. 通常解説・紙ラベルの場合: 6 ヶ国語帯の英語先頭行があれば見出し情報として保全
        var englishBandTitle: String? = nil
        if let band = filtered.strippedMultilingualBand {
            let bandLines = band
                .components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            let nonEnglishDiacritics = CharacterSet(charactersIn: "àáâãäåçèéêëìíîïñòóôõöùúûüýÿÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖÙÚÛÜÝß")
            if let first = bandLines.first,
               !first.unicodeScalars.contains(where: { (0x0400...0x04FF).contains($0.value) }),
               first.rangeOfCharacter(from: nonEnglishDiacritics) == nil,
               first.count >= 6, first.count <= 110 {
                englishBandTitle = first
            }
        }

        var body = filtered.primaryBody
        if body.count > maxChars {
            // 先頭（見出し・導入）と末尾（奥付・Copyright・Bulletin）を両方保全して安全トリム
            let tailBudget = min(420, maxChars / 3)
            let headBudget = max(200, maxChars - tailBudget - 10)
            let headPart = String(body.prefix(headBudget)).trimmingCharacters(in: .whitespacesAndNewlines)
            let tailPart = String(body.suffix(tailBudget)).trimmingCharacters(in: .whitespacesAndNewlines)
            body = "\(headPart)\n...\n\(tailPart)"
        }

        if let enTitle = englishBandTitle, !body.lowercased().contains(enTitle.lowercased()) {
            let combined = "\(enTitle)\n\n\(body)"
            if combined.count <= maxChars {
                return combined
            }
            let allowedBody = max(200, maxChars - enTitle.count - 4)
            return "\(enTitle)\n\n\(String(body.prefix(allowedBody)))"
        }
        return body
    }

    /// Pass 2 向けの超長文チャンク分割（既定 2,200 文字超で空行区切り最大 2 チャンクへ安全分割）
    public static func splitForPass2IfNeeded(_ text: String, maxCharsPerChunk: Int = 2200) -> [String] {
        let normalized = ArchivalOCRTextNormalizer.normalizeLineBreaks(text)
        guard !normalized.isEmpty else { return [] }
        guard normalized.count > maxCharsPerChunk else { return [normalized] }

        // 1. 空行（段落）境界で中央に最も近い分割点を探す
        let paragraphs = normalized.components(separatedBy: "\n\n").filter { !$0.isEmpty }
        if paragraphs.count >= 2 {
            let target = normalized.count / 2
            var bestSplit = 1
            var bestDiff = Int.max
            var running = 0
            for i in 0..<(paragraphs.count - 1) {
                running += paragraphs[i].count + (i > 0 ? 2 : 0)
                let diff = abs(running - target)
                if diff < bestDiff {
                    bestDiff = diff
                    bestSplit = i + 1
                }
            }
            let first = paragraphs[0..<bestSplit].joined(separator: "\n\n").trimmingCharacters(in: .whitespacesAndNewlines)
            let second = paragraphs[bestSplit...].joined(separator: "\n\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !first.isEmpty && !second.isEmpty {
                return [first, second]
            }
        }

        // 2. 単一段落の場合は文末ピリオド（". "）で中央に最も近い分割点を探す
        let midpoint = normalized.count / 2
        let chars = Array(normalized)
        var bestIdx: Int? = nil
        var bestDist = Int.max
        for i in 1..<(chars.count - 1) {
            if (chars[i] == "." || chars[i] == "?" || chars[i] == "!") && chars[i + 1] == " " {
                let dist = abs(i - midpoint)
                if dist < bestDist {
                    bestDist = dist
                    bestIdx = i + 1
                }
            }
        }
        let splitAt = bestIdx ?? midpoint
        let left = String(chars[0..<splitAt]).trimmingCharacters(in: .whitespacesAndNewlines)
        let right = String(chars[splitAt...]).trimmingCharacters(in: .whitespacesAndNewlines)
        if left.isEmpty { return [right] }
        if right.isEmpty { return [left] }
        return [left, right]
    }
}

// MARK: - Pass 2 Unexpected Unicode Script Detector

public struct UnexpectedUnicodeScriptHit: Sendable, Equatable, Codable {
    public let scriptName: String
    public let sample: String
    public let scalarCount: Int

    public init(scriptName: String, sample: String, scalarCount: Int) {
        self.scriptName = scriptName
        self.sample = sample
        self.scalarCount = scalarCount
    }
}

/// Pass 2 の日本語翻訳出力にタイ文字・キリル文字・デーヴァナーガリー等の想定外スクリプトが混入していないか検知する
public enum ArchivalTranslationQualityChecker {
    private static let disallowedRanges: [(name: String, range: ClosedRange<UInt32>)] = [
        ("Thai", 0x0E00...0x0E7F),
        ("Lao", 0x0E80...0x0EFF),
        ("Cyrillic", 0x0400...0x04FF),
        ("Devanagari", 0x0900...0x097F),
        ("Arabic", 0x0600...0x06FF),
        ("Hebrew", 0x0590...0x05FF),
        ("Hangul", 0xAC00...0xD7AF),
        ("HangulJamo", 0x1100...0x11FF),
        ("Bengali", 0x0980...0x09FF),
        ("Tamil", 0x0B80...0x0BFF),
        ("Myanmar", 0x1000...0x109F),
        ("Khmer", 0x1780...0x17FF)
    ]

    public static func detectUnexpectedScripts(in text: String) -> [UnexpectedUnicodeScriptHit] {
        var counts: [String: Int] = [:]
        var samples: [String: String] = [:]

        for scalar in text.unicodeScalars {
            let v = scalar.value
            for entry in disallowedRanges where entry.range.contains(v) {
                counts[entry.name, default: 0] += 1
                if (samples[entry.name]?.count ?? 0) < 12 {
                    samples[entry.name, default: ""].append(Character(scalar))
                }
                break
            }
        }

        return counts.keys.sorted().map { key in
            UnexpectedUnicodeScriptHit(
                scriptName: key,
                sample: samples[key] ?? "",
                scalarCount: counts[key] ?? 0
            )
        }
    }

    /// Pass 2 応答がチャット調の拒否・入力催促定型文（例:「提供されたテキストがありません…」）かを判定する。
    /// 該当する場合は翻訳キャッシュへ保存せずエラー／対象外として扱う。
    public static func isRefusalOrChatBoilerplate(_ text: String) -> Bool {
        let normalized = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard !normalized.isEmpty else { return true }
        let markers: [String] = [
            "提供されたテキストがありません",
            "テキストが提供されていません",
            "テキストをご提供ください",
            "テキストをご提示ください",
            "テキストを入力してください",
            "翻訳するテキストがありません",
            "翻訳対象のテキストがありません",
            "翻訳対象のテキストが提供されていません",
            "翻訳をご希望のステレオビューのテキスト",
            "翻訳したいテキスト",
            "原文が提供されていません",
            "no text provided",
            "no text was provided",
            "please provide the text",
            "please provide text",
            "i don't see any text",
            "there is no text to translate",
            "cannot translate because no text"
        ]
        return markers.contains { normalized.contains($0) }
    }
}

/// Pass 2（日本語訳ドラフト生成）の実行前ガード。
/// 有効なキャプション・本文・タイトルが存在し、かつ一定以上の実質文字・単語を含む場合のみ許可する。
public enum ArchivalTranslationInputValidator {
    public enum RejectionReason: String, Sendable, Equatable {
        case empty
        case missingCaptionOrTitle
        case insufficientSubstantiveText
    }

    public struct ValidationResult: Sendable, Equatable {
        public let isValid: Bool
        public let effectiveText: String
        public let reason: RejectionReason?

        public init(isValid: Bool, effectiveText: String, reason: RejectionReason?) {
            self.isValid = isValid
            self.effectiveText = effectiveText
            self.reason = reason
        }
    }

    /// 翻訳対象の有効性を決定論的に検証する。
    /// - `versoBody`・`frontCaption`・`metadata?.titleOriginal` のいずれかが非空であることを必須とする
    ///   （左マージンの短い誤読ゴミ断片のみでの Pass 2 実行を防ぐ）。
    /// - 実質文字（英数字・漢字・ひらがな・カタカナ）が 8 文字以上、かつ意味のある単語（3文字以上の語が 2 語以上、
    ///   または日本語文字 4 文字以上）を含み、純粋な数字・記号列でないことを必須とする。
    public static func validate(
        input: ArchivalOCRInput,
        metadata: VersoArchivalMetadata? = nil
    ) -> ValidationResult {
        let filteredVerso = ArchivalVersoTextPreprocessor.filterForTranslation(input.versoBody)
        let verso = filteredVerso.primaryBody
        let caption = ArchivalOCRTextNormalizer.normalizeLineBreaks(input.frontCaption)
        let titleOrig = metadata?.titleOriginal?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

        var parts: [String] = []
        if !caption.isEmpty {
            parts.append(caption)
        } else if !titleOrig.isEmpty {
            parts.append(titleOrig)
        }
        if !verso.isEmpty {
            parts.append(verso)
        }

        guard !parts.isEmpty else {
            let anyRaw = !input.isEmpty
            return ValidationResult(
                isValid: false,
                effectiveText: "",
                reason: anyRaw ? .missingCaptionOrTitle : .empty
            )
        }

        let joined = parts.joined(separator: "\n\n")
        let scalars = Array(joined.unicodeScalars)
        let substantiveCount = scalars.filter { isSubstantiveChar($0) }.count
        let letterOrJPCount = scalars.filter { isLetterOrJapanese($0) }.count
        let jpCount = scalars.filter { isJapaneseScalar($0) }.count

        let words = joined
            .components(separatedBy: CharacterSet.letters.inverted)
            .filter { $0.count >= 3 }

        let hasEnoughSubstance = (substantiveCount >= 8)
            && (letterOrJPCount >= 6)
            && (words.count >= 2 || jpCount >= 4)

        guard hasEnoughSubstance else {
            return ValidationResult(
                isValid: false,
                effectiveText: "",
                reason: .insufficientSubstantiveText
            )
        }

        return ValidationResult(isValid: true, effectiveText: joined, reason: nil)
    }

    private static func isJapaneseScalar(_ s: UnicodeScalar) -> Bool {
        let v = s.value
        return (0x3040...0x309F).contains(v) || (0x30A0...0x30FF).contains(v) || (0x4E00...0x9FFF).contains(v)
    }

    private static func isLetterOrJapanese(_ s: UnicodeScalar) -> Bool {
        CharacterSet.letters.contains(s) || isJapaneseScalar(s)
    }

    private static func isSubstantiveChar(_ s: UnicodeScalar) -> Bool {
        CharacterSet.alphanumerics.contains(s) || isJapaneseScalar(s)
    }
}

// MARK: - Rule-Based Fallback Parser (macOS 14-26 / Model Not Installed)

/// XPC / ANE モデルが利用できない環境（macOS 14〜26 やモデル未導入時）向けの決定論的簡易パーサー
public enum RuleBasedArchivalOCRParser {
    private static let knownPublishers: [(pattern: String, canonical: String)] = [
        ("underwood", "Underwood & Underwood"),
        ("keystone", "Keystone View Company"),
        ("strohmeyer", "Strohmeyer & Wyman"),
        ("griffith", "Griffith & Griffith"),
        ("kilburn", "B. W. Kilburn"),
        ("h. c. white", "H. C. White Co."),
        ("lévy", "L. Lévy & Fils"),
        ("levy", "L. Lévy & Fils"),
        ("neue photographische", "Neue Photographische Gesellschaft A.-G.")
    ]

    public static func parse(_ input: ArchivalOCRInput) -> VersoArchivalMetadata {
        let noiseFreeVerso = ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.versoBody).cleaned
        let isCatalogList = ArchivalVersoTextPreprocessor.isLikelyCatalogList(input.versoBody)
        let sanitizedInput = ArchivalOCRInput(
            frontMarginLeft: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontMarginLeft).cleaned,
            frontMarginRight: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontMarginRight).cleaned,
            frontTopCenter: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontTopCenter).cleaned,
            frontCaption: ArchivalVersoTextPreprocessor.stripInstitutionalNoise(from: input.frontCaption).cleaned,
            versoBody: noiseFreeVerso
        )
        let joined = sanitizedInput.formattedLabeledText()
        let lower = joined.lowercased()

        // 出版社推定
        var pubName: String? = nil
        for entry in knownPublishers where lower.contains(entry.pattern) {
            pubName = entry.canonical
            break
        }

        // Copyright / 撮影年（1840...1960）抽出
        var detectedYear: Int? = nil
        var dateSpan: String? = nil
        if let regex = try? NSRegularExpression(pattern: #"(?:Copyright(?:ed)?|geschützt|Exposition[^0-9]{0,16})?\s*\b(18[4-9]\d|19[0-5]\d|1960)\b"#, options: [.caseInsensitive]) {
            let ns = joined as NSString
            let matches = regex.matches(in: joined, range: NSRange(location: 0, length: ns.length))
            for m in matches {
                let yStr = ns.substring(with: m.range(at: 1))
                if let y = Int(yStr), ArchivalOCRMetadataDecoder.validPhotoYearRange.contains(y) {
                    detectedYear = y
                    dateSpan = ns.substring(with: m.range).trimmingCharacters(in: .whitespacesAndNewlines)
                    break
                }
            }
        }

        // カタログ番号推定（表面キャプション優先、空なら非一覧表の裏面先頭から No. XXX / P189 / 27828 を抽出）
        var catalogNumber: String? = nil
        let caption = sanitizedInput.frontCaption.trimmingCharacters(in: .whitespacesAndNewlines)
        let catSource = !caption.isEmpty ? caption : (isCatalogList ? "" : noiseFreeVerso)
        if !catSource.isEmpty {
            let ns = catSource as NSString
            let fullRange = NSRange(location: 0, length: ns.length)
            // 1. 明示的 "No. 433" / "Nr. 42"（行頭・行中どちらも許容）
            if let explicitNoRegex = try? NSRegularExpression(pattern: #"\b(?:No\.?|Nr\.?)\s*(\d{1,6})\b"#, options: [.caseInsensitive]),
               let m = explicitNoRegex.firstMatch(in: catSource, range: fullRange),
               m.range(at: 1).location != NSNotFound {
                let candidate = ns.substring(with: m.range(at: 1))
                if !ArchivalVersoTextPreprocessor.isMuseumAccessionNumber(candidate) {
                    catalogNumber = candidate
                }
            }
            // 2. 行頭の "(42)" / "P189—" / "27828"
            if catalogNumber == nil,
               let headCatRegex = try? NSRegularExpression(pattern: #"(?:^|\n)\s*(?:\((\d{1,6})\)|([A-Z]?\d{2,6})(?:[\.\s—–\-]|$))"#),
               let m = headCatRegex.firstMatch(in: catSource, range: fullRange) {
                for g in 1...2 where m.range(at: g).location != NSNotFound {
                    let candidate = ns.substring(with: m.range(at: g))
                    if !ArchivalVersoTextPreprocessor.isMuseumAccessionNumber(candidate) {
                        catalogNumber = candidate
                        break
                    }
                }
            }
        }

        // タイトル推定（ルール 5 の 3 段階に準拠・散文文の途中切れを原題に誤採用しない）
        var titleOriginal: String? = nil
        if !caption.isEmpty {
            titleOriginal = caption
        } else if !noiseFreeVerso.isEmpty && !isCatalogList {
            // 改行を保持したまま各行を走査（6 ヶ国語帯の英語先頭行があれば候補先頭へ追加）
            let rawLines = noiseFreeVerso
                .components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            if let heading = rawLines.first(where: { isPlausibleVersoHeadingLine($0) }) {
                titleOriginal = heading
            }
        }

        let dateRange: VersoArchivalMetadata.DateRange? = detectedYear.map {
            VersoArchivalMetadata.DateRange(startYear: $0, endYear: nil, circa: false, basis: "rule-based OCR")
        }
        let publisher: VersoArchivalMetadata.PublisherInfo? = pubName.map {
            VersoArchivalMetadata.PublisherInfo(name: $0, offices: [], patentOrCopyright: dateSpan)
        }

        return VersoArchivalMetadata(
            schemaVersion: 1,
            catalogNumber: catalogNumber,
            seriesName: nil,
            titleOriginal: titleOriginal,
            titleOriginalSource: titleOriginal == nil ? nil : "rule_based",
            titleJa: nil,
            captionSummaryJa: nil,
            locationOriginal: nil,
            countryISO: nil,
            dateRange: dateRange,
            publisher: publisher,
            subjects: [],
            languageDetected: nil,
            ocrCorrections: [],
            evidence: VersoArchivalMetadata.Evidence(
                titleSpan: titleOriginal,
                dateSpan: dateSpan,
                publisherSpan: pubName,
                locationSpan: nil
            ),
            rawSourceHash: input.rawSourceHash()
        )
    }

    /// ルールベースフォールバック用：裏面先頭の行が「明確な見出し／タイトル行」かを判定し、
    /// 散文文（例: `You are looking ne...`, `In the northwestern part...`）や途中切れ行を原題へ誤採用しない。
    private static func isPlausibleVersoHeadingLine(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 6, trimmed.count <= 100 else { return false }
        guard !ArchivalVersoTextPreprocessor.isMuseumAccessionNumber(trimmed),
              !ArchivalVersoTextPreprocessor.isInstitutionalLibraryStamp(trimmed) else {
            return false
        }
        let lower = trimmed.lowercased()
        // 典型的な散文開始句・解説導入文を除外
        let proseOpeners = [
            "you are ", "we are ", "this stereograph ", "this view ", "in the ", "on the ",
            "at the ", "from the ", "when the ", "here we ", "here is ", "there is ",
            "did you ", "it is ", "one of the "
        ]
        if proseOpeners.contains(where: { lower.hasPrefix($0) }) {
            return false
        }
        // 大文字が 1 文字も含まれない行・先頭が小文字の行は散文折り返しとみなす
        guard let first = trimmed.first, first.isUppercase || first.isNumber else { return false }
        let words = trimmed.split(separator: " ").map(String.init)
        guard words.count >= 2 else { return false }
        // 全大文字見出し、またはタイトルケース（実質語の大文字開始率 >= 50%）のみ採用
        let letters = trimmed.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        let upperLetters = letters.filter { CharacterSet.uppercaseLetters.contains($0) }
        if !letters.isEmpty && Double(upperLetters.count) / Double(letters.count) >= 0.65 {
            return true
        }
        let minorWords: Set<String> = ["of", "the", "in", "on", "at", "and", "to", "for", "by", "from", "with", "a", "an", "about"]
        let majorWords = words.filter { !minorWords.contains($0.lowercased().trimmingCharacters(in: .punctuationCharacters)) }
        guard !majorWords.isEmpty else { return false }
        let capitalizedMajor = majorWords.filter { $0.first?.isUppercase == true }.count
        return Double(capitalizedMajor) / Double(majorWords.count) >= 0.60
    }
}

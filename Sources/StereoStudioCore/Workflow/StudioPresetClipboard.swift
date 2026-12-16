import Foundation
import AppKit

/// Stereo Studio シリーズ（PanorStereo / DepthStereo / SplatStereo）間で
/// ステレオ光学パラメータ・表示設定・照明/色調補正・深度調整をクリップボード経由で共有するコーデック。
public struct StudioPresetPayload: Codable, Equatable {
    public static let schemaIdentifier = "com.okano.stereostudio.preset"
    public static let currentFormatVersion = 1

    public let schema: String
    public let version: Int
    public let sourceApp: String
    public let exportedAt: Date

    // 1. ステレオ光学パラメータ
    public var stereoMode: Int?
    public var isHalfSBS: Bool?
    public var isSwapped: Bool?
    public var depth: Double?
    public var focus: Double?
    public var roll: Double?
    public var stereoPopOutRatio: Double?
    public var dfwMode: Int?
    public var dfwAmount: Double?
    public var isCinemaRigMode: Bool?
    public var rigInteraxial: Double?
    public var rigConvergenceDistance: Double?
    public var rigFocalLength: Double?
    public var stereoSafetyLimitEnabled: Bool?
    public var stereoBorderSize: Double?
    public var stereoBorderColorHex: String?

    // 2. 背景・表示レイアウト
    public var bgMode: Int?
    public var backgroundColorHex: String?
    public var backgroundColorBottomHex: String?
    public var displayMode: Int?
    public var aspectFillMode: Int?

    // 3. 仮想ライティング & トーン補正
    public var lightingEnabled: Bool?
    public var lightAzimuth: Double?
    public var lightElevation: Double?
    public var lightIntensity: Double?
    public var ambientIntensity: Double?
    public var shadowContrast: Double?
    public var restoreBlackPointEnabled: Bool?
    public var restoreBlackPoint: Double?
    public var brightness: Double?
    public var contrast: Double?

    // 4. 2.5D / 深度調整パラメータ（DepthStereo <-> PanorStereo 共有）
    public var depthGamma: Double?
    public var depthContrast: Double?
    public var depthScale: Double?
    public var invertDepth: Bool?
    public var enableEdgeProtection: Bool?
    public var edgeProtectionMode: Int?
    public var enableAILDIInpainting: Bool?
    public var edgeSoftness: Double?

    // 5. パノラマ設定（オプショナル）
    public var panoramaDistance: Double?
    public var panoramaViewMode: Int?
    public var panoramaProjection: Int?

    public init(
        sourceApp: String,
        exportedAt: Date = Date(),
        stereoMode: Int? = nil,
        isHalfSBS: Bool? = nil,
        isSwapped: Bool? = nil,
        depth: Double? = nil,
        focus: Double? = nil,
        roll: Double? = nil,
        stereoPopOutRatio: Double? = nil,
        dfwMode: Int? = nil,
        dfwAmount: Double? = nil,
        isCinemaRigMode: Bool? = nil,
        rigInteraxial: Double? = nil,
        rigConvergenceDistance: Double? = nil,
        rigFocalLength: Double? = nil,
        stereoSafetyLimitEnabled: Bool? = nil,
        stereoBorderSize: Double? = nil,
        stereoBorderColorHex: String? = nil,
        bgMode: Int? = nil,
        backgroundColorHex: String? = nil,
        backgroundColorBottomHex: String? = nil,
        displayMode: Int? = nil,
        aspectFillMode: Int? = nil,
        lightingEnabled: Bool? = nil,
        lightAzimuth: Double? = nil,
        lightElevation: Double? = nil,
        lightIntensity: Double? = nil,
        ambientIntensity: Double? = nil,
        shadowContrast: Double? = nil,
        restoreBlackPointEnabled: Bool? = nil,
        restoreBlackPoint: Double? = nil,
        brightness: Double? = nil,
        contrast: Double? = nil,
        depthGamma: Double? = nil,
        depthContrast: Double? = nil,
        depthScale: Double? = nil,
        invertDepth: Bool? = nil,
        enableEdgeProtection: Bool? = nil,
        edgeProtectionMode: Int? = nil,
        enableAILDIInpainting: Bool? = nil,
        edgeSoftness: Double? = nil,
        panoramaDistance: Double? = nil,
        panoramaViewMode: Int? = nil,
        panoramaProjection: Int? = nil
    ) {
        self.schema = Self.schemaIdentifier
        self.version = Self.currentFormatVersion
        self.sourceApp = sourceApp
        self.exportedAt = Date(timeIntervalSince1970: floor(exportedAt.timeIntervalSince1970))
        self.stereoMode = stereoMode
        self.isHalfSBS = isHalfSBS
        self.isSwapped = isSwapped
        self.depth = depth
        self.focus = focus
        self.roll = roll
        self.stereoPopOutRatio = stereoPopOutRatio
        self.dfwMode = dfwMode
        self.dfwAmount = dfwAmount
        self.isCinemaRigMode = isCinemaRigMode
        self.rigInteraxial = rigInteraxial
        self.rigConvergenceDistance = rigConvergenceDistance
        self.rigFocalLength = rigFocalLength
        self.stereoSafetyLimitEnabled = stereoSafetyLimitEnabled
        self.stereoBorderSize = stereoBorderSize
        self.stereoBorderColorHex = stereoBorderColorHex
        self.bgMode = bgMode
        self.backgroundColorHex = backgroundColorHex
        self.backgroundColorBottomHex = backgroundColorBottomHex
        self.displayMode = displayMode
        self.aspectFillMode = aspectFillMode
        self.lightingEnabled = lightingEnabled
        self.lightAzimuth = lightAzimuth
        self.lightElevation = lightElevation
        self.lightIntensity = lightIntensity
        self.ambientIntensity = ambientIntensity
        self.shadowContrast = shadowContrast
        self.restoreBlackPointEnabled = restoreBlackPointEnabled
        self.restoreBlackPoint = restoreBlackPoint
        self.brightness = brightness
        self.contrast = contrast
        self.depthGamma = depthGamma
        self.depthContrast = depthContrast
        self.depthScale = depthScale
        self.invertDepth = invertDepth
        self.enableEdgeProtection = enableEdgeProtection
        self.edgeProtectionMode = edgeProtectionMode
        self.enableAILDIInpainting = enableAILDIInpainting
        self.edgeSoftness = edgeSoftness
        self.panoramaDistance = panoramaDistance
        self.panoramaViewMode = panoramaViewMode
        self.panoramaProjection = panoramaProjection
    }
}

public enum StudioPresetClipboard {
    public static let pasteboardType = NSPasteboard.PasteboardType("com.okano.stereostudio.preset")

    public static func encode(_ payload: StudioPresetPayload) -> Data? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return try? encoder.encode(payload)
    }

    public static func decode(_ data: Data) -> StudioPresetPayload? {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let payload = try? decoder.decode(StudioPresetPayload.self, from: data),
              payload.schema == StudioPresetPayload.schemaIdentifier else {
            return nil
        }
        return payload
    }

    /// クリップボードにステレオ・表示設定プリセットを書き込む
    @discardableResult
    public static func copyToPasteboard(
        _ payload: StudioPresetPayload,
        pasteboard: NSPasteboard = .general
    ) -> Bool {
        guard let data = encode(payload),
              let jsonString = String(data: data, encoding: .utf8) else {
            return false
        }
        pasteboard.clearContents()
        pasteboard.declareTypes([pasteboardType, .string], owner: nil)
        let okCustom = pasteboard.setData(data, forType: pasteboardType)
        let okString = pasteboard.setString(jsonString, forType: .string)
        return okCustom || okString
    }

    /// クリップボードからステレオ・表示設定プリセットを読み込む
    public static func readFromPasteboard(pasteboard: NSPasteboard = .general) -> StudioPresetPayload? {
        if let customData = pasteboard.data(forType: pasteboardType),
           let decoded = decode(customData) {
            return decoded
        }
        if let text = pasteboard.string(forType: .string),
           text.contains(StudioPresetPayload.schemaIdentifier),
           let data = text.data(using: .utf8),
           let decoded = decode(data) {
            return decoded
        }
        return nil
    }

    /// 現在クリップボードに有効なプリセットが格納されているか確認する
    public static func hasPresetInPasteboard(pasteboard: NSPasteboard = .general) -> Bool {
        readFromPasteboard(pasteboard: pasteboard) != nil
    }
}

// MARK: - Protocol-Based Preset Binding (Shared Across PanorStereo / DepthStereo / SplatStereo)

/// 3アプリ共通のステレオ・背景・照明・色調設定バインディングプロトコル
public protocol StudioPresetCoreSettings: AnyObject {
    var stereoMode: Int { get set }
    var isHalfSBS: Bool { get set }
    var isSwapped: Bool { get set }
    var depth: Double { get set }
    var focus: Double { get set }
    var roll: Double { get set }
    var stereoPopOutRatio: Double { get set }
    var dfwMode: Int { get set }
    var dfwAmount: Double { get set }
    var isCinemaRigMode: Bool { get set }
    var rigInteraxial: Double { get set }
    var rigConvergenceDistance: Double { get set }
    var rigFocalLength: Double { get set }
    var stereoSafetyLimitEnabled: Bool { get set }
    var stereoBorderSize: Double { get set }
    var stereoBorderColor: String { get set }

    var bgMode: Int { get set }
    var backgroundColor: String { get set }
    var backgroundColorBottom: String { get set }
    var displayMode: Int { get set }

    var lightingEnabled: Bool { get set }
    var lightAzimuth: Double { get set }
    var lightElevation: Double { get set }
    var lightIntensity: Double { get set }
    var ambientIntensity: Double { get set }
    var shadowContrast: Double { get set }
    var restoreBlackPointEnabled: Bool { get set }
    var restoreBlackPoint: Double { get set }
    var brightness: Double { get set }
    var contrast: Double { get set }
}

/// 2.5D Depth 系アプリ（PanorStereo / DepthStereo）共通の拡張バインディングプロトコル
public protocol StudioPresetDepthSettings: StudioPresetCoreSettings {
    var aspectFillMode: Int { get set }
    var depthGamma: Double { get set }
    var depthContrast: Double { get set }
    var depthScale: Double { get set }
    var invertDepth: Bool { get set }
    var enableEdgeProtection: Bool { get set }
    var edgeProtectionMode: Int { get set }
    var enableAILDIInpainting: Bool { get set }
    var edgeSoftness: Double { get set }
}

public extension StudioPresetCoreSettings {
    func buildCorePresetPayload(sourceApp: String) -> StudioPresetPayload {
        StudioPresetPayload(
            sourceApp: sourceApp,
            stereoMode: stereoMode,
            isHalfSBS: isHalfSBS,
            isSwapped: isSwapped,
            depth: depth,
            focus: focus,
            roll: roll,
            stereoPopOutRatio: stereoPopOutRatio,
            dfwMode: dfwMode,
            dfwAmount: dfwAmount,
            isCinemaRigMode: isCinemaRigMode,
            rigInteraxial: rigInteraxial,
            rigConvergenceDistance: rigConvergenceDistance,
            rigFocalLength: rigFocalLength,
            stereoSafetyLimitEnabled: stereoSafetyLimitEnabled,
            stereoBorderSize: stereoBorderSize,
            stereoBorderColorHex: stereoBorderColor,
            bgMode: bgMode,
            backgroundColorHex: backgroundColor,
            backgroundColorBottomHex: backgroundColorBottom,
            displayMode: displayMode,
            lightingEnabled: lightingEnabled,
            lightAzimuth: lightAzimuth,
            lightElevation: lightElevation,
            lightIntensity: lightIntensity,
            ambientIntensity: ambientIntensity,
            shadowContrast: shadowContrast,
            restoreBlackPointEnabled: restoreBlackPointEnabled,
            restoreBlackPoint: restoreBlackPoint,
            brightness: brightness,
            contrast: contrast
        )
    }

    func applyCorePresetPayload(_ payload: StudioPresetPayload, allowZeroDisplayMode: Bool = false) {
        if let v = payload.stereoMode { stereoMode = v }
        if let v = payload.isHalfSBS { isHalfSBS = v }
        if let v = payload.isSwapped { isSwapped = v }
        if let v = payload.depth { depth = v }
        if let v = payload.focus { focus = v }
        if let v = payload.roll { roll = v }
        if let v = payload.stereoPopOutRatio { stereoPopOutRatio = v }
        if let v = payload.dfwMode { dfwMode = v }
        if let v = payload.dfwAmount { dfwAmount = v }
        if let v = payload.isCinemaRigMode { isCinemaRigMode = v }
        if let v = payload.rigInteraxial { rigInteraxial = v }
        if let v = payload.rigConvergenceDistance { rigConvergenceDistance = v }
        if let v = payload.rigFocalLength { rigFocalLength = v }
        if let v = payload.stereoSafetyLimitEnabled { stereoSafetyLimitEnabled = v }
        if let v = payload.stereoBorderSize { stereoBorderSize = v }
        if let v = payload.stereoBorderColorHex { stereoBorderColor = v }

        if let v = payload.bgMode { bgMode = v }
        if let v = payload.backgroundColorHex { backgroundColor = v }
        if let v = payload.backgroundColorBottomHex { backgroundColorBottom = v }
        if let v = payload.displayMode {
            if allowZeroDisplayMode || v != 0 {
                displayMode = v
            }
        }

        if let v = payload.lightingEnabled { lightingEnabled = v }
        if let v = payload.lightAzimuth { lightAzimuth = v }
        if let v = payload.lightElevation { lightElevation = v }
        if let v = payload.lightIntensity { lightIntensity = v }
        if let v = payload.ambientIntensity { ambientIntensity = v }
        if let v = payload.shadowContrast { shadowContrast = v }
        if let v = payload.restoreBlackPointEnabled { restoreBlackPointEnabled = v }
        if let v = payload.restoreBlackPoint { restoreBlackPoint = v }
        if let v = payload.brightness { brightness = v }
        if let v = payload.contrast { contrast = v }
    }
}

public extension StudioPresetDepthSettings {
    func buildDepthPresetPayload(sourceApp: String) -> StudioPresetPayload {
        var payload = buildCorePresetPayload(sourceApp: sourceApp)
        payload.aspectFillMode = aspectFillMode
        payload.depthGamma = depthGamma
        payload.depthContrast = depthContrast
        payload.depthScale = depthScale
        payload.invertDepth = invertDepth
        payload.enableEdgeProtection = enableEdgeProtection
        payload.edgeProtectionMode = edgeProtectionMode
        payload.enableAILDIInpainting = enableAILDIInpainting
        payload.edgeSoftness = edgeSoftness
        return payload
    }

    func applyDepthPresetPayload(_ payload: StudioPresetPayload, allowZeroDisplayMode: Bool = false) {
        applyCorePresetPayload(payload, allowZeroDisplayMode: allowZeroDisplayMode)
        if let v = payload.aspectFillMode { aspectFillMode = v }
        if let v = payload.depthGamma { depthGamma = v }
        if let v = payload.depthContrast { depthContrast = v }
        if let v = payload.depthScale { depthScale = v }
        if let v = payload.invertDepth { invertDepth = v }
        if let v = payload.enableEdgeProtection { enableEdgeProtection = v }
        if let v = payload.edgeProtectionMode { edgeProtectionMode = v }
        if let v = payload.enableAILDIInpainting { enableAILDIInpainting = v }
        if let v = payload.edgeSoftness { edgeSoftness = v }
    }
}

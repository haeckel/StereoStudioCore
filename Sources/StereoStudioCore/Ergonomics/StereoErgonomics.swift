import Foundation
import SwiftUI

// MARK: - 立体視キャリブレーション・プロファイル

/// アプリの描画エンジンに応じた視差キャリブレーションプロファイル
public enum StereoCalibrationProfile {
    /// 2.5D DIBR エンジン向け (PanorStereo / DepthStereo)
    case dibr25D
    /// 3D Gaussian Splatting エンジン向け (SplatStereo)
    case gaussianSplat3D
}

/// StereoErgonomics UI コンポーネントが参照する設定オブジェクトのプロトコル
public protocol StereoErgonomicsSettings: ObservableObject {
    var depth: Double { get set }
    var focus: Double { get set }
    var fov: Double { get set }
    var stereoSafetyLimitEnabled: Bool { get set }
    var isCinemaRigMode: Bool { get set }
    var rigConvergenceDistance: Double { get }
    var dfwMode: Int { get set }
    var dfwAmount: Double { get set }
}

// MARK: - 立体視幾何学および生体適合性（パーシバルの快適帯域・3DC基準）評価エンジン

/// 『立体視における撮影幾何学、視差設計、および生体適合性の体系的分析』に準拠した
/// 視差角・ジオプター差 (VAC)・生体安全性の評価およびリアルタイム計算を行うモジュール
public struct StereoErgonomics {

    /// 現在のアクティブなキャリブレーションプロファイル
    public private(set) static var activeProfile: StereoCalibrationProfile = .dibr25D

    /// 起動時等にアプリ別のプロファイルを設定する
    public static func configure(profile: StereoCalibrationProfile) {
        activeProfile = profile
    }

    /// 生体快適性ゾーン区分
    public enum SafetyZone: String, CaseIterable, Sendable {
        case comfortable // 快適帯域（Percival準拠: δ ≤ 0.8°）
        case moderate    // 許容帯域（アクション・短時間鑑賞: 0.8° < δ ≤ 1.2°）
        case excessive   // 過剰視差（視覚疲労・融像困難リスク: δ > 1.2°）

        public var color: Color {
            switch self {
            case .comfortable: return Color(red: 0.22, green: 0.82, blue: 0.44) // エメラルドグリーン
            case .moderate:    return Color(red: 0.96, green: 0.70, blue: 0.16) // アンバーイエロー
            case .excessive:   return Color(red: 0.94, green: 0.32, blue: 0.28) // コーラルレッド
            }
        }

        public var localizedKey: String {
            switch self {
            case .comfortable: return "stereo_zone_comfortable"
            case .moderate:    return "stereo_zone_moderate"
            case .excessive:   return "stereo_zone_excessive"
            }
        }
    }

    /// ステレオベースから片眼視差角（度数法）を算出
    public static func computeDisparityAngle(depth: Double) -> Double {
        if depth <= 0.0 { return 0.0 }
        switch activeProfile {
        case .dibr25D:
            return max(0.0, depth * 0.024)
        case .gaussianSplat3D:
            let dpt = 100.0 + (depth - 30.0) * (10.0 / 3.0)
            return max(0.0, dpt * (2.0 / 110.0))
        }
    }

    /// 視差角からジオプター差 ΔD (Vergence-Accommodation Conflict) を算出
    public static func computeDiopterDelta(disparityAngleDeg: Double) -> Double {
        return disparityAngleDeg * 0.2687
    }

    /// 視差角から安全ゾーンを判定
    public static func evaluateSafetyZone(disparityAngleDeg: Double) -> SafetyZone {
        if disparityAngleDeg <= 0.80 {
            return .comfortable
        } else if disparityAngleDeg <= 1.20 {
            return .moderate
        } else {
            return .excessive
        }
    }

    /// 開散（Hyperdivergence）リスクの判定
    public static func isDivergenceRisk(focus: Double, depth: Double) -> Bool {
        switch activeProfile {
        case .dibr25D:
            return focus <= -45.0 && depth > 25.0
        case .gaussianSplat3D:
            return focus <= -200.0 && depth > 16.0
        }
    }

    /// 安全リミッター適用時の最大depth値
    public static var safetyLimitMaxDepth: Double {
        switch activeProfile {
        case .dibr25D: return 35.0
        case .gaussianSplat3D: return 16.0
        }
    }

    /// ステレオベースの最大設定値
    public static var maxAllowedDepth: Double {
        switch activeProfile {
        case .dibr25D: return 60.0
        case .gaussianSplat3D: return 200.0
        }
    }

    /// インテリジェント・オートデプス定数
    public static let defaultPopOutRatio: Double = 0.0
    public static let maxPopOutRatio: Double = 0.25

    /// パーシバル快適帯域推奨ステレオベース（標準64mm相当）
    public static var optimalComfortDepth: Double {
        switch activeProfile {
        case .dibr25D: return 20.0
        case .gaussianSplat3D: return 12.0
        }
    }

    /// ゾーンメーターの最大視差角スケール
    public static var maxMeterAngle: Double {
        switch activeProfile {
        case .dibr25D: return 1.5
        case .gaussianSplat3D: return 2.4
        }
    }

    // MARK: - 案件4: 物理シネマ・リグ (Cinema Rig) 光学幾何学エンジン

    /// 35mmフルサイズ換算焦点距離 [mm] から 垂直視野角 FOV [度] を算出
    public static func fovDegreesFromFocalLength(_ focalLengthMm: Double) -> Double {
        let f = max(5.0, focalLengthMm)
        let rad = 2.0 * atan(12.0 / f)
        return rad * 180.0 / .pi
    }

    /// 垂直視野角 FOV [度] から 35mmフルサイズ換算焦点距離 [mm] を逆算
    public static func focalLengthMmFromFovDegrees(_ fovDegrees: Double) -> Double {
        let rad = max(1.0, min(160.0, fovDegrees)) * .pi / 180.0
        let tanHalf = tan(rad * 0.5)
        return 12.0 / max(0.0001, tanHalf)
    }

    /// ステレオベース (depth) から 物理基線長 [mm] を換算
    public static func interaxialMmFromDepth(_ depth: Double) -> Double {
        switch activeProfile {
        case .dibr25D:
            return depth * (64.0 / 20.0)
        case .gaussianSplat3D:
            return depth * (64.0 / 12.0)
        }
    }

    /// 物理基線長 [mm] から ステレオベース (depth) を換算
    public static func depthFromInteraxialMm(_ interaxialMm: Double) -> Double {
        switch activeProfile {
        case .dibr25D:
            return interaxialMm * (20.0 / 64.0)
        case .gaussianSplat3D:
            return interaxialMm * (12.0 / 64.0)
        }
    }

    /// Bercovitz（ベルコヴィッツ）方程式に基づく最適基線長 [mm] の算出
    public static func calculateBercovitzInteraxial(
        zNear: Double,
        zFar: Double,
        focalLengthMm: Double,
        targetDisparityAngleDeg: Double = 0.73
    ) -> Double {
        let zn = max(0.2, min(zNear, zFar))
        let zf = max(zn + 0.1, max(zNear, zFar))
        let f = max(10.0, focalLengthMm)

        let maxAngleRad = targetDisparityAngleDeg * .pi / 180.0
        let pDisparity = 2.0 * f * tan(maxAngleRad * 0.5)

        let depthSpan = zf - zn
        if depthSpan <= 0.001 { return 64.0 }

        let tMeters = (pDisparity * zn * zf) / (f * depthSpan)
        let tMm = tMeters * 1000.0

        return max(5.0, min(250.0, tMm))
    }

    /// シーン深度と飛び出し比率に基づく理想のゼロ視差面収束距離 [m]
    public static func calculateConvergenceDistance(zNear: Double, zFar: Double, popOutRatio: Double) -> Double {
        let zn = max(0.2, min(zNear, zFar))
        let zf = max(zn + 0.1, max(zNear, zFar))
        let clampedRatio = max(-0.25, min(1.75, popOutRatio))
        return zn + clampedRatio * (zf - zn)
    }

    // MARK: - Percival Depth Budget（視差コンフォートメーター）評価エンジン

    /// 画面幅比（%）に基づく Percival 快適帯域・許容限界定数
    public static let comfortableNearLimitPct: Double = -1.0
    public static let comfortableFarLimitPct: Double = 2.5
    public static let cautionNearLimitPct: Double = -2.0
    public static let cautionFarLimitPct: Double = 4.0
    public static let comfortableTotalRangePct: Double = 3.5
    public static let cautionTotalRangePct: Double = 6.5
    public static let budgetMeterMinPct: Double = -3.0
    public static let budgetMeterMaxPct: Double = 6.0

    /// 視差レンジ（最前景 % 〜 最背景 %）のエルゴノミクス評価結果
    public struct ParallaxComfortEvaluation: Equatable, Sendable {
        public let nearPercent: Double
        public let farPercent: Double
        public let totalRangePercent: Double
        public let zone: SafetyZone
        public let isNearExcessive: Bool
        public let isFarExcessive: Bool
        public let hasWindowViolation: Bool

        public init(
            nearPercent: Double,
            farPercent: Double,
            totalRangePercent: Double,
            zone: SafetyZone,
            isNearExcessive: Bool,
            isFarExcessive: Bool,
            hasWindowViolation: Bool
        ) {
            self.nearPercent = nearPercent
            self.farPercent = farPercent
            self.totalRangePercent = totalRangePercent
            self.zone = zone
            self.isNearExcessive = isNearExcessive
            self.isFarExcessive = isFarExcessive
            self.hasWindowViolation = hasWindowViolation
        }
    }

    /// 画面幅比（%）の最前景・最背景視差から Percival Depth Budget 評価を算出する
    /// - Parameters:
    ///   - nearPercent: 最前景視差（%、負値がスクリーン手前への飛び出し）
    ///   - farPercent: 最背景視差（%、正値がスクリーン奥への奥まり）
    ///   - hasWindowViolation: 左右端のウィンドウ違反が検出されている場合は true
    public static func evaluateParallaxBudget(
        nearPercent: Double,
        farPercent: Double,
        hasWindowViolation: Bool = false
    ) -> ParallaxComfortEvaluation {
        let near = min(nearPercent, farPercent)
        let far = max(nearPercent, farPercent)
        let totalRange = max(0.0, far - near)
        let isNearExcessive = near < cautionNearLimitPct
        let isFarExcessive = far > cautionFarLimitPct

        let zone: SafetyZone
        if isNearExcessive || isFarExcessive || totalRange > cautionTotalRangePct {
            zone = .excessive
        } else if near < comfortableNearLimitPct || far > comfortableFarLimitPct || totalRange > comfortableTotalRangePct || hasWindowViolation {
            zone = .moderate
        } else {
            zone = .comfortable
        }

        return ParallaxComfortEvaluation(
            nearPercent: near,
            farPercent: far,
            totalRangePercent: totalRange,
            zone: zone,
            isNearExcessive: isNearExcessive,
            isFarExcessive: isFarExcessive,
            hasWindowViolation: hasWindowViolation
        )
    }

    /// 3D / 2.5D アプリの `depth`・`focus`・`popOutRatio` から画面幅比（%）視差レンジを推定評価する
    public static func estimateParallaxBudget(
        depth: Double,
        focus: Double,
        popOutRatio: Double? = nil
    ) -> ParallaxComfortEvaluation {
        let angle = computeDisparityAngle(depth: depth)
        let totalRange = max(0.0, angle * 3.2)
        let ratio: Double
        if let popOutRatio {
            ratio = max(0.0, min(0.75, popOutRatio))
        } else {
            // focus が強い負値の場合は手前飛び出し比率が高まる
            let normalizedFocus = max(-1.0, min(1.0, -focus / 100.0))
            ratio = max(0.0, min(0.6, 0.15 + normalizedFocus * 0.25))
        }
        let nearPct = -totalRange * ratio
        let farPct = totalRange * (1.0 - ratio)
        return evaluateParallaxBudget(
            nearPercent: nearPct,
            farPercent: farPct,
            hasWindowViolation: isDivergenceRisk(focus: focus, depth: depth)
        )
    }
}

// MARK: - 人間工学視差セーフティ・インジケーターUI

public struct StereoSafetyIndicatorView<Settings: StereoErgonomicsSettings>: View {
    @ObservedObject public var settings: Settings
    public var popOutRatio: Double?
    public var onSettingsChanged: () -> Void
    public var onOptimizeGoldenRatio: (() -> Void)?

    private var disparityAngle: Double {
        StereoErgonomics.computeDisparityAngle(depth: settings.depth)
    }

    private var diopterDelta: Double {
        StereoErgonomics.computeDiopterDelta(disparityAngleDeg: disparityAngle)
    }

    private var zone: StereoErgonomics.SafetyZone {
        StereoErgonomics.evaluateSafetyZone(disparityAngleDeg: disparityAngle)
    }

    private var isDivergent: Bool {
        StereoErgonomics.isDivergenceRisk(focus: settings.focus, depth: settings.depth)
    }

    private var budgetEvaluation: StereoErgonomics.ParallaxComfortEvaluation {
        StereoErgonomics.estimateParallaxBudget(
            depth: settings.depth,
            focus: settings.focus,
            popOutRatio: popOutRatio
        )
    }

    private var hasWarning: Bool {
        zone == .excessive || isDivergent
    }

    private var warningMessageKey: String {
        isDivergent ? "stereo_divergence_warning" : "stereo_excessive_warning"
    }

    public init(
        settings: Settings,
        popOutRatio: Double? = nil,
        onSettingsChanged: @escaping () -> Void,
        onOptimizeGoldenRatio: (() -> Void)? = nil
    ) {
        self.settings = settings
        self.popOutRatio = popOutRatio
        self.onSettingsChanged = onSettingsChanged
        self.onOptimizeGoldenRatio = onOptimizeGoldenRatio
    }

    private func formatBudgetPercent(_ value: Double) -> String {
        let clean = abs(value) < 0.05 ? 0.0 : value
        return clean == 0.0 ? "0.0%" : String(format: "%+.1f%%", clean)
    }

    private func budgetNormalizedX(_ pct: Double, width: CGFloat) -> CGFloat {
        let minP = StereoErgonomics.budgetMeterMinPct
        let maxP = StereoErgonomics.budgetMeterMaxPct
        let t = max(0.0, min(1.0, (pct - minP) / (maxP - minP)))
        return CGFloat(t) * width
    }

    public var body: some View {
        VStack(spacing: 7) {
            // 1行目: 視差角・ジオプター値と状態バッジ
            HStack(alignment: .center, spacing: 5) {
                Image(systemName: "waveform.path.ecg")
                    .font(.system(size: 12.5, weight: .bold))
                    .foregroundColor(zone.color)

                HStack(alignment: .firstTextBaseline, spacing: 3) {
                    Text(String(format: "±%.2f°", disparityAngle))
                        .font(.system(size: 13, weight: .bold, design: .monospaced))
                        .foregroundColor(.primary)
                        .lineLimit(1)

                    Text(String(format: "(±%.2fD)", diopterDelta))
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
                .fixedSize(horizontal: true, vertical: false)
                .minimumScaleFactor(0.85)

                Spacer(minLength: 4)

                HStack(spacing: 3) {
                    Circle()
                        .fill(zone.color)
                        .frame(width: 5, height: 5)
                    studioLocalizedText(zone.localizedKey)
                        .font(.system(size: 10.5, weight: .bold))
                        .lineLimit(1)
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 2.5)
                .background(
                    Capsule()
                        .fill(zone.color.opacity(0.18))
                        .overlay(Capsule().stroke(zone.color.opacity(0.6), lineWidth: 0.8))
                )
                .foregroundColor(zone.color)
            }
            .frame(maxWidth: .infinity)

            // 2行目: 統合 Depth Budget ゲージ (-3% 〜 +6%) と安全リミッターボタン
            HStack(alignment: .center, spacing: 8) {
                GeometryReader { geo in
                    let totalWidth = max(1, geo.size.width)
                    let xNeg2 = budgetNormalizedX(StereoErgonomics.cautionNearLimitPct, width: totalWidth)
                    let xNeg1 = budgetNormalizedX(StereoErgonomics.comfortableNearLimitPct, width: totalWidth)
                    let xZero = budgetNormalizedX(0.0, width: totalWidth)
                    let xPos25 = budgetNormalizedX(StereoErgonomics.comfortableFarLimitPct, width: totalWidth)
                    let xPos4 = budgetNormalizedX(StereoErgonomics.cautionFarLimitPct, width: totalWidth)

                    ZStack(alignment: .leading) {
                        HStack(spacing: 0) {
                            Rectangle()
                                .fill(Color(red: 0.94, green: 0.32, blue: 0.28).opacity(0.32))
                                .frame(width: max(0, xNeg2))
                            Rectangle()
                                .fill(Color(red: 0.96, green: 0.70, blue: 0.16).opacity(0.34))
                                .frame(width: max(0, xNeg1 - xNeg2))
                            Rectangle()
                                .fill(Color(red: 0.22, green: 0.82, blue: 0.44).opacity(0.38))
                                .frame(width: max(0, xPos25 - xNeg1))
                            Rectangle()
                                .fill(Color(red: 0.96, green: 0.70, blue: 0.16).opacity(0.34))
                                .frame(width: max(0, xPos4 - xPos25))
                            Rectangle()
                                .fill(Color(red: 0.94, green: 0.32, blue: 0.28).opacity(0.32))
                                .frame(width: max(0, totalWidth - xPos4))
                        }
                        .frame(height: 5.5)
                        .clipShape(Capsule())

                        let startX = budgetNormalizedX(budgetEvaluation.nearPercent, width: totalWidth)
                        let endX = budgetNormalizedX(budgetEvaluation.farPercent, width: totalWidth)
                        let barWidth = max(4.5, endX - startX)
                        let clampedStartX = min(max(0, startX), max(0, totalWidth - barWidth))

                        Capsule()
                            .fill(zone.color)
                            .frame(width: barWidth, height: 7.5)
                            .shadow(color: zone.color.opacity(0.8), radius: 2, x: 0, y: 0)
                            .offset(x: clampedStartX)

                        Rectangle()
                            .fill(Color.white.opacity(0.85))
                            .frame(width: 1.5, height: 11)
                            .offset(x: max(0, xZero - 0.75))
                    }
                    .frame(maxHeight: .infinity, alignment: .center)
                }
                .frame(height: 14)
                .frame(maxWidth: .infinity)

                Button(action: {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        settings.stereoSafetyLimitEnabled.toggle()
                        if settings.stereoSafetyLimitEnabled && settings.depth > StereoErgonomics.safetyLimitMaxDepth {
                            settings.depth = StereoErgonomics.safetyLimitMaxDepth
                            onSettingsChanged()
                        }
                    }
                }) {
                    HStack(spacing: 3) {
                        Image(systemName: settings.stereoSafetyLimitEnabled ? "shield.fill" : "shield")
                            .font(.system(size: 10, weight: .bold))
                        Text(settings.stereoSafetyLimitEnabled ? "Safe" : "Limit")
                            .font(.system(size: 11, weight: .bold))
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(
                        RoundedRectangle(cornerRadius: 5)
                            .fill(settings.stereoSafetyLimitEnabled ? Color.green.opacity(0.2) : Color.secondary.opacity(0.14))
                            .overlay(
                                RoundedRectangle(cornerRadius: 5)
                                    .stroke(settings.stereoSafetyLimitEnabled ? Color.green.opacity(0.7) : Color.secondary.opacity(0.35), lineWidth: 0.8)
                            )
                    )
                    .foregroundColor(settings.stereoSafetyLimitEnabled ? .green : .primary)
                }
                .buttonStyle(.plain)
                .help(studioLocalized("stereo_safety_limit_help"))
            }

            // サマリー行: Percival 視差レンジ (%)
            HStack(spacing: 4) {
                Text("Percival (-1% 〜 +2.5%)")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundColor(.secondary.opacity(0.85))
                Spacer(minLength: 4)
                Text("\(formatBudgetPercent(budgetEvaluation.nearPercent)) 〜 \(formatBudgetPercent(budgetEvaluation.farPercent))")
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
            }

            // 3行目: 過剰視差・開散警告バナー
            if hasWarning {
                HStack(spacing: 5) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: 11, weight: .bold))
                    studioLocalizedText(warningMessageKey)
                        .font(.system(size: 11, weight: .bold))
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Spacer(minLength: 2)

                    if let onOptimizeGoldenRatio {
                        Button(action: {
                            onOptimizeGoldenRatio()
                        }) {
                            HStack(spacing: 2) {
                                Image(systemName: "sparkles")
                                    .font(.system(size: 9.5, weight: .bold))
                                Text("✨最適化")
                                    .font(.system(size: 10, weight: .bold))
                            }
                            .foregroundColor(.white)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4)
                                    .fill(Color.red.opacity(0.85))
                            )
                        }
                        .buttonStyle(.plain)
                        .help(studioLocalized("stereo_golden_ratio_auto_help"))
                    }
                }
                .foregroundColor(.red)
                .padding(.horizontal, 8)
                .padding(.vertical, 4.5)
                .background(
                    RoundedRectangle(cornerRadius: 5)
                        .fill(Color.red.opacity(0.14))
                        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.red.opacity(0.45), lineWidth: 0.8))
                )
                .help(studioLocalized("stereo_warning_help"))
                .transition(.opacity.combined(with: .scale(scale: 0.95)))
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 7)
                .fill(Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(Color.primary.opacity(0.10), lineWidth: 1)
                )
        )
    }
}

// MARK: - 案件4: 物理シネマ・リグ (Cinema Rig) コントロールUI

public struct StereoCinemaRigControlView<Settings: StereoErgonomicsSettings>: View {
    @ObservedObject public var settings: Settings
    @Binding public var isExpanded: Bool
    public var onSettingsChanged: () -> Void

    public init(
        settings: Settings,
        isExpanded: Binding<Bool>,
        onSettingsChanged: @escaping () -> Void
    ) {
        self.settings = settings
        self._isExpanded = isExpanded
        self.onSettingsChanged = onSettingsChanged
    }

    private var interaxialMm: Double {
        StereoErgonomics.interaxialMmFromDepth(settings.depth)
    }

    private var focalLengthMm: Double {
        StereoErgonomics.focalLengthMmFromFovDegrees(settings.fov)
    }

    private var interaxialCategoryTag: String {
        if interaxialMm < 25.0 {
            return "マクロ"
        } else if interaxialMm <= 55.0 {
            return "狭基線"
        } else if interaxialMm <= 75.0 {
            return "標準 (瞳孔)"
        } else if interaxialMm <= 130.0 {
            return "広基線"
        } else {
            return "遠景"
        }
    }

    public var body: some View {
        DisclosureGroup(isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 8) {
                Toggle(isOn: $settings.isCinemaRigMode) {
                    HStack(spacing: 5) {
                        Image(systemName: "video.badge.waveform")
                            .foregroundColor(.brightPurple)
                        studioLocalizedText("stereo_cinema_rig_enable")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.primary)
                    }
                }
                .toggleStyle(.switch)
                .tint(.brightPurple)
                .onChange(of: settings.isCinemaRigMode) { _, _ in
                    onSettingsChanged()
                }
                .help(studioLocalized("stereo_cinema_rig_enable_help"))

                VStack(spacing: 6) {
                    HStack {
                        studioLocalizedText("stereo_rig_interaxial")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundColor(.secondary)
                            .help(studioLocalized("stereo_rig_interaxial_help"))
                        Spacer()
                        HStack(spacing: 4) {
                            Text(String(format: "%.1f mm", interaxialMm))
                                .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                                .foregroundColor(.primary)
                            Text(interaxialCategoryTag)
                                .font(.system(size: 8.5, weight: .bold))
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1)
                                .background(
                                    Capsule().fill(
                                        (interaxialMm >= 55.0 && interaxialMm <= 75.0)
                                            ? Color.brightPurple.opacity(0.18)
                                            : Color.primary.opacity(0.08)
                                    )
                                )
                                .foregroundColor(
                                    (interaxialMm >= 55.0 && interaxialMm <= 75.0)
                                        ? Color.brightPurple
                                        : Color.secondary
                                )
                        }
                    }

                    Divider().opacity(0.4)

                    HStack {
                        studioLocalizedText("stereo_rig_convergence")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundColor(.secondary)
                            .help(studioLocalized("stereo_rig_convergence_help"))
                        Spacer()
                        Text(String(format: "%.2f m", max(0.1, settings.rigConvergenceDistance)))
                            .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                            .foregroundColor(.primary)
                    }

                    Divider().opacity(0.4)

                    HStack {
                        studioLocalizedText("stereo_rig_lens")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundColor(.secondary)
                            .help(studioLocalized("stereo_rig_lens_help"))
                        Spacer()
                        Text(String(format: "%d mm", Int(round(focalLengthMm))))
                            .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                            .foregroundColor(.primary)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(
                    RoundedRectangle(cornerRadius: 6)
                        .fill(Color.primary.opacity(0.04))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(Color.primary.opacity(0.08), lineWidth: 0.5)
                        )
                )
            }
            .padding(.top, 4)
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "film")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.brightPurple)
                studioLocalizedText("stereo_cinema_rig_title")
                    .font(.system(size: 11.5, weight: .bold))
                    .foregroundColor(.primary)
                Spacer()
                if settings.isCinemaRigMode {
                    Text("ON")
                        .font(.system(size: 9, weight: .bold))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(Color.brightPurple))
                        .foregroundColor(.white)
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 7)
                .fill(Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(Color.primary.opacity(0.10), lineWidth: 1)
                )
        )
    }
}

/// 動的フローティング・ウィンドウ (DFW) コントロールビュー
public struct StereoFloatingWindowControlView<Settings: StereoErgonomicsSettings>: View {
    @ObservedObject public var settings: Settings
    public var onSettingsChanged: (() -> Void)?

    public init(
        settings: Settings,
        onSettingsChanged: (() -> Void)? = nil
    ) {
        self.settings = settings
        self.onSettingsChanged = onSettingsChanged
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label(studioLocalized("stereo_dfw_title"), systemImage: "macwindow.on.rectangle")
                    .font(.system(size: 11.5, weight: .bold))
                    .foregroundColor(.primary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                Spacer(minLength: 4)
            }
            .frame(maxWidth: .infinity)

            Picker("", selection: $settings.dfwMode) {
                studioLocalizedText("stereo_dfw_off").tag(0)
                studioLocalizedText("stereo_dfw_auto").tag(1)
                studioLocalizedText("stereo_dfw_fixed").tag(2)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .onChange(of: settings.dfwMode) { _, _ in
                onSettingsChanged?()
            }

            if settings.dfwMode != 0 {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        studioLocalizedText("stereo_dfw_width")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.primary)
                        Spacer()
                        ResetButton(isModified: abs(settings.dfwAmount - 0.03) > 0.001) {
                            settings.dfwAmount = 0.03
                            onSettingsChanged?()
                        }
                        NumericInput(
                            value: Binding(
                                get: { settings.dfwAmount * 100.0 },
                                set: { newValue in
                                    settings.dfwAmount = min(8.0, max(1.0, newValue)) / 100.0
                                    onSettingsChanged?()
                                }
                            ),
                            range: 1.0...8.0,
                            format: "%.1f"
                        ) {
                            onSettingsChanged?()
                        }
                        Text("%")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.brightPurple)
                    }
                    Slider(value: $settings.dfwAmount, in: 0.01...0.08, step: 0.005)
                        .tint(.brightPurple)
                        .onChange(of: settings.dfwAmount) { _, _ in
                            onSettingsChanged?()
                        }
                }
                .padding(.top, 2)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 7)
                .fill(Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(Color.primary.opacity(0.10), lineWidth: 1)
                )
        )
        .help(studioLocalized("stereo_dfw_help"))
    }
}

// MARK: - Percival Depth Budget Meter（視差コンフォートメーターUI）

/// 全アプリ共通の Percival Depth Budget 視差コンフォートメーター
public struct StereoDepthBudgetMeterView: View {
    public let evaluation: StereoErgonomics.ParallaxComfortEvaluation
    public let isAvailable: Bool
    public let isJapanese: Bool
    public let compact: Bool
    public var onAutoOptimize: (() -> Void)?

    public init(
        evaluation: StereoErgonomics.ParallaxComfortEvaluation,
        isAvailable: Bool = true,
        isJapanese: Bool = (Locale.preferredLanguages.first?.hasPrefix("ja") ?? false),
        compact: Bool = false,
        onAutoOptimize: (() -> Void)? = nil
    ) {
        self.evaluation = evaluation
        self.isAvailable = isAvailable
        self.isJapanese = isJapanese
        self.compact = compact
        self.onAutoOptimize = onAutoOptimize
    }

    public init(
        nearPercent: Double,
        farPercent: Double,
        hasWindowViolation: Bool = false,
        isAvailable: Bool = true,
        isJapanese: Bool = (Locale.preferredLanguages.first?.hasPrefix("ja") ?? false),
        compact: Bool = false,
        onAutoOptimize: (() -> Void)? = nil
    ) {
        self.evaluation = StereoErgonomics.evaluateParallaxBudget(
            nearPercent: nearPercent,
            farPercent: farPercent,
            hasWindowViolation: hasWindowViolation
        )
        self.isAvailable = isAvailable
        self.isJapanese = isJapanese
        self.compact = compact
        self.onAutoOptimize = onAutoOptimize
    }

    private var zoneLabel: String {
        switch evaluation.zone {
        case .comfortable: return isJapanese ? "快適" : "Comfort"
        case .moderate:    return isJapanese ? "許容" : "Moderate"
        case .excessive:   return isJapanese ? "過剰" : "Excessive"
        }
    }

    private func formatSignedPercent(_ value: Double) -> String {
        let clean = abs(value) < 0.05 ? 0.0 : value
        return clean == 0.0 ? "0.0%" : String(format: "%+.1f%%", clean)
    }

    private var helpText: String {
        isJapanese
            ? "Percival 快適帯域 (-1.0% 〜 +2.5% / 計 3.5% 以下) に対する現在の最前景・最背景の視差レンジを示します。0% がステレオウィンドウ（スクリーン面）です。"
            : "Shows current near-to-far parallax range against the Percival comfort zone (-1.0% to +2.5%, total <= 3.5%). 0% is the stereo window plane."
    }

    private func normalizedX(_ pct: Double, width: CGFloat) -> CGFloat {
        let minP = StereoErgonomics.budgetMeterMinPct
        let maxP = StereoErgonomics.budgetMeterMaxPct
        let t = max(0.0, min(1.0, (pct - minP) / (maxP - minP)))
        return CGFloat(t) * width
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: compact ? 5 : 6) {
            // 1行目: タイトル・レンジ数値・状態バッジ
            HStack(alignment: .center, spacing: 5) {
                Image(systemName: "eye.trianglebadge.exclamationmark")
                    .font(.system(size: compact ? 10.5 : 11.5, weight: .semibold))
                    .foregroundColor(isAvailable ? evaluation.zone.color : .secondary)

                Text(isJapanese ? "視差コンフォート" : "Depth Budget")
                    .font(.system(size: compact ? 10.5 : 11, weight: .bold))
                    .foregroundColor(.primary)
                    .lineLimit(1)

                Spacer(minLength: 4)

                if isAvailable {
                    Text("\(formatSignedPercent(evaluation.nearPercent)) 〜 \(formatSignedPercent(evaluation.farPercent))")
                        .font(.system(size: compact ? 10 : 10.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)

                    HStack(spacing: 3) {
                        Circle()
                            .fill(evaluation.zone.color)
                            .frame(width: 5, height: 5)
                        Text(zoneLabel)
                            .font(.system(size: 10, weight: .bold))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule()
                            .fill(evaluation.zone.color.opacity(0.18))
                            .overlay(Capsule().stroke(evaluation.zone.color.opacity(0.55), lineWidth: 0.8))
                    )
                    .foregroundColor(evaluation.zone.color)
                } else {
                    Text("—")
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.secondary)
                }
            }

            // 2行目: Percival Comfort Zone ゲージ (-3% 〜 +6%)
            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let xNeg2 = normalizedX(StereoErgonomics.cautionNearLimitPct, width: w)
                let xNeg1 = normalizedX(StereoErgonomics.comfortableNearLimitPct, width: w)
                let xZero = normalizedX(0.0, width: w)
                let xPos25 = normalizedX(StereoErgonomics.comfortableFarLimitPct, width: w)
                let xPos4 = normalizedX(StereoErgonomics.cautionFarLimitPct, width: w)

                ZStack(alignment: .leading) {
                    // 背景帯域バー
                    HStack(spacing: 0) {
                        Rectangle()
                            .fill(Color(red: 0.94, green: 0.32, blue: 0.28).opacity(0.30))
                            .frame(width: max(0, xNeg2))
                        Rectangle()
                            .fill(Color(red: 0.96, green: 0.70, blue: 0.16).opacity(0.32))
                            .frame(width: max(0, xNeg1 - xNeg2))
                        Rectangle()
                            .fill(Color(red: 0.22, green: 0.82, blue: 0.44).opacity(0.36))
                            .frame(width: max(0, xPos25 - xNeg1))
                        Rectangle()
                            .fill(Color(red: 0.96, green: 0.70, blue: 0.16).opacity(0.32))
                            .frame(width: max(0, xPos4 - xPos25))
                        Rectangle()
                            .fill(Color(red: 0.94, green: 0.32, blue: 0.28).opacity(0.30))
                            .frame(width: max(0, w - xPos4))
                    }
                    .frame(height: 6)
                    .clipShape(Capsule())

                    // 現在の視差レンジバー
                    if isAvailable {
                        let startX = normalizedX(evaluation.nearPercent, width: w)
                        let endX = normalizedX(evaluation.farPercent, width: w)
                        let barWidth = max(4, endX - startX)
                        let clampedStartX = min(max(0, startX), max(0, w - barWidth))

                        Capsule()
                            .fill(evaluation.zone.color)
                            .frame(width: barWidth, height: 8)
                            .shadow(color: evaluation.zone.color.opacity(0.75), radius: 2, x: 0, y: 0)
                            .offset(x: clampedStartX)
                    }

                    // 0% ゼロ視差面マーカー
                    Rectangle()
                        .fill(Color.white.opacity(0.85))
                        .frame(width: 1.5, height: 11)
                        .offset(x: max(0, xZero - 0.75))
                }
                .frame(maxHeight: .infinity, alignment: .center)
            }
            .frame(height: 12)

            if !compact {
                GeometryReader { geo in
                    let w = max(1, geo.size.width)
                    let xZero = normalizedX(0.0, width: w)
                    ZStack(alignment: .leading) {
                        HStack {
                            Text(isJapanese ? "-3% 手前" : "-3% Near")
                            Spacer()
                            Text(isJapanese ? "+6% 奥" : "+6% Far")
                        }
                        Text(isJapanese ? "0% 窓面" : "0% Window")
                            .foregroundColor(.primary.opacity(0.75))
                            .fixedSize()
                            .position(x: xZero, y: geo.size.height * 0.5)
                    }
                }
                .frame(height: 11)
                .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                .foregroundColor(.secondary.opacity(0.85))
            }

            // 3行目: 視差ステータス・警告、および自動調整ボタン（非compact時は常時表示してレイアウト揺れを防止）
            if isAvailable && (!compact || evaluation.zone == .excessive || evaluation.hasWindowViolation) {
                HStack(spacing: 5) {
                    Image(systemName: evaluation.zone == .excessive ? "exclamationmark.triangle.fill" : (evaluation.zone == .comfortable && !evaluation.hasWindowViolation ? "checkmark.circle.fill" : "info.circle.fill"))
                        .font(.system(size: 10, weight: .bold))
                    Text(statusAdvisoryText)
                        .font(.system(size: 10, weight: .medium))
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                    Spacer(minLength: 2)
                    if let onAutoOptimize {
                        Button(action: onAutoOptimize) {
                            HStack(spacing: 2) {
                                Image(systemName: "sparkles")
                                    .font(.system(size: 9, weight: .bold))
                                Text(isJapanese ? "自動調整" : "Auto Fit")
                                    .font(.system(size: 9.5, weight: .bold))
                            }
                            .foregroundColor(.white)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4)
                                    .fill(evaluation.zone.color.opacity(0.88))
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .foregroundColor(evaluation.zone.color)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, compact ? 6 : 8)
        .background(
            RoundedRectangle(cornerRadius: 7)
                .fill(Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(Color.primary.opacity(0.10), lineWidth: 1)
                )
        )
        .help(helpText)
    }

    private var statusAdvisoryText: String {
        if evaluation.hasWindowViolation {
            return isJapanese ? "画面端での飛び出し（ウィンドウ違反）を検出" : "Edge window violation detected"
        }
        if evaluation.isNearExcessive {
            return isJapanese ? "手前への飛び出しが大きすぎます" : "Near pop-out exceeds comfort limit"
        }
        if evaluation.isFarExcessive {
            return isJapanese ? "奥行き視差が大きすぎます" : "Far divergence exceeds comfort limit"
        }
        if evaluation.totalRangePercent > StereoErgonomics.cautionTotalRangePct {
            return isJapanese
                ? String(format: "総視差レンジ %.1f%% が過大です", evaluation.totalRangePercent)
                : String(format: "Total range %.1f%% exceeds limit", evaluation.totalRangePercent)
        }
        if evaluation.zone == .comfortable {
            return isJapanese ? "快適レンジ内です" : "Within comfort range"
        }
        return isJapanese
            ? String(format: "視差レンジ %.1f%%（やや広め）", evaluation.totalRangePercent)
            : String(format: "Range %.1f%% (moderate)", evaluation.totalRangePercent)
    }
}

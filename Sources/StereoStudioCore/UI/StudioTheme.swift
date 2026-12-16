import SwiftUI
import AppKit

// MARK: - Bundle Localization Helpers

/// メインアプリバンドルからローカライズ文字列を解決する共通ヘルパー
@inline(__always)
public func studioLocalized(_ key: String) -> String {
    NSLocalizedString(key, tableName: nil, bundle: .main, value: key, comment: "")
}

/// メインアプリバンドルからローカライズ済み Text を生成する共通ヘルパー
@inline(__always)
public func studioLocalizedText(_ key: String) -> Text {
    Text(verbatim: studioLocalized(key))
}

// MARK: - Shared UI State Bridges

/// 各アプリから文字サイズ拡大モードを受け取る共有ステート
public final class StudioAccessibilityState: ObservableObject {
    public static let shared = StudioAccessibilityState()
    @Published public var useLargeTextMode: Bool = false

    private init() {}
}

/// 共通入力コンポーネントからドキュメント Dirty 状態を通知するためのフック
public enum StudioDirtyTracker {
    public static var onMarkDirty: (() -> Void)?

    public static func markDirty() {
        onMarkDirty?()
    }
}

// MARK: - Series Palette Colors

public extension Color {
    static let palestineGreen = Color(red: 0.0, green: 0.48, blue: 0.24) // #007A3D
    static let palestineRed = Color(red: 0.81, green: 0.07, blue: 0.15) // #CE1126

    // 機能ごとの識別性（⌘1〜⌘5 カラー規約）
    static let darkBlue = Color(red: 0.0, green: 0.3, blue: 0.75) // 表示・ビューアー (Blue)
    static let keyframePurple = Color(red: 0.45, green: 0.3, blue: 0.9) // キーフレーム (Purple)
    static let darkPurple = Color(red: 0.35, green: 0.2, blue: 0.75) // 立体視・深度 (Dark Purple)
    static let motionPink = Color(red: 0.8, green: 0.25, blue: 0.6) // モーション (Pink)
    static let videoTeal = palestineGreen // 動画書き出し (Flag Green)
    static let darkAmber = Color(red: 0.65, green: 0.36, blue: 0.05) // 立体視・深度 (Amber)
    static let brightGold = palestineRed // 画像書き出し (Flag Red)

    // 発光感のあるバリエーション
    static let brightBlue = Color(red: 0.4, green: 0.8, blue: 1.0)
    static let brightPurple = Color(red: 0.75, green: 0.65, blue: 1.0)
    static let brightPink = Color(red: 0.95, green: 0.5, blue: 0.8)
    static let brightAmber = Color(red: 0.96, green: 0.66, blue: 0.18)
    static let brightTeal = Color(red: 0.0, green: 0.8, blue: 0.4)
}

// MARK: - Color Hex Helpers

public extension Color {
    init?(hex: String) {
        var hexSanitized = hex.trimmingCharacters(in: .whitespacesAndNewlines)
        hexSanitized = hexSanitized.replacingOccurrences(of: "#", with: "")

        var rgb: UInt64 = 0
        Scanner(string: hexSanitized).scanHexInt64(&rgb)

        if hexSanitized.count == 8 {
            let r = Double((rgb & 0xFF000000) >> 24) / 255.0
            let g = Double((rgb & 0x00FF0000) >> 16) / 255.0
            let b = Double((rgb & 0x0000FF00) >> 8) / 255.0
            let a = Double(rgb & 0x000000FF) / 255.0
            self.init(.sRGB, red: r, green: g, blue: b, opacity: a)
        } else {
            let r = Double((rgb & 0xFF0000) >> 16) / 255.0
            let g = Double((rgb & 0x00FF00) >> 8) / 255.0
            let b = Double(rgb & 0x0000FF) / 255.0
            self.init(.sRGB, red: r, green: g, blue: b, opacity: 1.0)
        }
    }

    func toHex() -> String? {
        let components = NSColor(self).cgColor.components
        guard let components = components, components.count >= 3 else { return nil }

        let r = Float(components[0])
        let g = Float(components[1])
        let b = Float(components[2])
        let a = Float(components.count > 3 ? components[3] : 1.0)

        return String(
            format: "#%02lX%02lX%02lX%02lX",
            lroundf(r * 255),
            lroundf(g * 255),
            lroundf(b * 255),
            lroundf(a * 255)
        )
    }
}

// MARK: - Dynamic Scaled Fonts

public extension Font {
    static func appSystem(size: CGFloat, weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        let isLarge = StudioAccessibilityState.shared.useLargeTextMode
        let scale: CGFloat = isLarge ? 1.2 : 1.0
        return .system(size: size * scale, weight: weight, design: design)
    }

    static func appSemantic(_ style: Font.TextStyle, weight: Font.Weight = .regular) -> Font {
        let isLarge = StudioAccessibilityState.shared.useLargeTextMode
        let scale: CGFloat = isLarge ? 1.2 : 1.0
        let baseSize = appSemanticBaseSize(for: style)
        return .system(size: baseSize * scale, weight: weight)
    }

    fileprivate static func appSemanticBaseSize(for style: Font.TextStyle) -> CGFloat {
        switch style {
        case .largeTitle: return 26
        case .title: return 22
        case .title2: return 19
        case .title3: return 17
        case .headline: return 15
        case .body: return 13
        case .callout: return 12
        case .subheadline: return 11
        case .footnote: return 10
        case .caption: return 9
        case .caption2: return 8
        @unknown default: return 13
        }
    }
}

public struct AppSemanticFontModifier: ViewModifier {
    @ObservedObject private var accessibility = StudioAccessibilityState.shared
    public let style: Font.TextStyle
    public let weight: Font.Weight

    public init(style: Font.TextStyle, weight: Font.Weight) {
        self.style = style
        self.weight = weight
    }

    public func body(content: Content) -> some View {
        let scale: CGFloat = accessibility.useLargeTextMode ? 1.2 : 1.0
        let baseSize = Font.appSemanticBaseSize(for: style)
        return content.font(.system(size: baseSize * scale, weight: weight))
    }
}

public struct AppSystemFontModifier: ViewModifier {
    @ObservedObject private var accessibility = StudioAccessibilityState.shared
    public let size: CGFloat
    public let weight: Font.Weight
    public let design: Font.Design

    public init(size: CGFloat, weight: Font.Weight, design: Font.Design) {
        self.size = size
        self.weight = weight
        self.design = design
    }

    public func body(content: Content) -> some View {
        let scale: CGFloat = accessibility.useLargeTextMode ? 1.2 : 1.0
        return content.font(.system(size: size * scale, weight: weight, design: design))
    }
}

public extension View {
    func appSemanticFont(_ style: Font.TextStyle, weight: Font.Weight = .regular) -> some View {
        self.modifier(AppSemanticFontModifier(style: style, weight: weight))
    }

    func appSystemFont(size: CGFloat, weight: Font.Weight = .regular, design: Font.Design = .default) -> some View {
        self.modifier(AppSystemFontModifier(size: size, weight: weight, design: design))
    }
}

// MARK: - Visual Effect & Tooltip Helpers

public struct VisualEffectView: NSViewRepresentable {
    public var material: NSVisualEffectView.Material
    public var blendingMode: NSVisualEffectView.BlendingMode

    public init(material: NSVisualEffectView.Material, blendingMode: NSVisualEffectView.BlendingMode) {
        self.material = material
        self.blendingMode = blendingMode
    }

    public func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = material
        view.blendingMode = blendingMode
        view.state = .active
        return view
    }

    public func updateNSView(_ nsView: NSVisualEffectView, context: Context) {
        nsView.material = material
        nsView.blendingMode = blendingMode
    }
}

public struct CustomTooltipModifier: ViewModifier {
    public let text: String
    public let delay: Double
    public var offsetY: CGFloat = 48
    @State private var isHovering = false
    @State private var showTooltip = false
    @State private var timer: Timer?

    public init(text: String, delay: Double = 0.2, offsetY: CGFloat = 48) {
        self.text = text
        self.delay = delay
        self.offsetY = offsetY
    }

    public func body(content: Content) -> some View {
        content
            .onHover { hovering in
                isHovering = hovering
                if hovering {
                    timer = Timer.scheduledTimer(withTimeInterval: delay, repeats: false) { _ in
                        if isHovering {
                            withAnimation(.easeOut(duration: 0.15)) {
                                showTooltip = true
                            }
                        }
                    }
                } else {
                    timer?.invalidate()
                    timer = nil
                    withAnimation(.easeIn(duration: 0.1)) {
                        showTooltip = false
                    }
                }
            }
            .overlay(
                Group {
                    if showTooltip {
                        TooltipView(text: text)
                            .offset(y: offsetY)
                    }
                },
                alignment: .top
            )
            .zIndex(showTooltip ? 100 : 0)
    }
}

public struct TooltipView: View {
    public let text: String

    public init(text: String) {
        self.text = text
    }

    public var body: some View {
        Text(text)
            .font(.system(size: 11, weight: .medium, design: .rounded))
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                VisualEffectView(material: .hudWindow, blendingMode: .withinWindow)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .shadow(color: .black.opacity(0.3), radius: 4, y: 2)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color.white.opacity(0.1), lineWidth: 0.5)
            )
            .foregroundColor(.white)
            .fixedSize()
    }
}

public extension View {
    func customTooltip(_ text: String, delay: Double = 0.2, offsetY: CGFloat = 48) -> some View {
        self.modifier(CustomTooltipModifier(text: text, delay: delay, offsetY: offsetY))
    }
}

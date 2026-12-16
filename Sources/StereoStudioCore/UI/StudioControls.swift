import SwiftUI
import AppKit

// MARK: - Numeric Input Helper

public struct NumericInput: View {
    @Binding var value: Double
    public let range: ClosedRange<Double>
    public var format: String
    public var onCommit: () -> Void

    @State private var textValue: String = ""
    @FocusState private var isFocused: Bool

    @Environment(\.undoManager) private var undoManager
    @State private var initialValue: Double? = nil
    @State private var isCommittingOnSubmit = false

    public init(
        value: Binding<Double>,
        range: ClosedRange<Double>,
        format: String = "%.2f",
        onCommit: @escaping () -> Void = {}
    ) {
        self._value = value
        self.range = range
        self.format = format
        self.onCommit = onCommit
    }

    public var body: some View {
        ZStack {
            TextField("", text: $textValue)
                .textFieldStyle(.plain)
                .font(Font.appSemantic(.headline).monospacedDigit())
                .foregroundColor(.primary)
                .multilineTextAlignment(.trailing)
                .frame(width: 60)
                .padding(.horizontal, 4)
                .background(Color.primary.opacity(0.08))
                .cornerRadius(4)
                .focused($isFocused)
                .onSubmit {
                    isCommittingOnSubmit = true
                    apply()
                    onCommit()
                    dismissFocus()
                    DispatchQueue.main.async {
                        isCommittingOnSubmit = false
                    }
                }
                .onExitCommand {
                    cancel()
                }
                .onChange(of: isFocused) { _, focused in
                    if focused {
                        initialValue = value
                    } else {
                        if !isCommittingOnSubmit {
                            apply()
                            onCommit()
                        }
                    }
                }
                .onAppear {
                    textValue = String(format: format, value)
                }
                .onChange(of: value) { _, newValue in
                    if !isFocused {
                        textValue = String(format: format, newValue)
                    }
                }

            if isFocused {
                Button("") {
                    cancel()
                }
                .keyboardShortcut(.escape, modifiers: [])
                .opacity(0)
                .frame(width: 0, height: 0)

                Button("") {
                    isFocused = false
                    DispatchQueue.main.async {
                        undoManager?.undo()
                    }
                }
                .keyboardShortcut("z", modifiers: .command)
                .opacity(0)
                .frame(width: 0, height: 0)

                Button("") {
                    isFocused = false
                    DispatchQueue.main.async {
                        undoManager?.redo()
                    }
                }
                .keyboardShortcut("z", modifiers: [.command, .shift])
                .opacity(0)
                .frame(width: 0, height: 0)
            }
        }
    }

    private func dismissFocus() {
        isFocused = false
        DispatchQueue.main.async {
            NSApp.keyWindow?.makeFirstResponder(nil)
        }
    }

    private func cancel() {
        if let initVal = initialValue {
            textValue = String(format: format, initVal)
        } else {
            textValue = String(format: format, value)
        }
        initialValue = nil
        dismissFocus()
    }

    private func apply() {
        let cleanText = textValue.replacingOccurrences(of: "%", with: "").trimmingCharacters(in: .whitespaces)
        if let val = Double(cleanText) {
            let clamped = max(range.lowerBound, min(range.upperBound, val))
            let oldValue = value
            if abs(oldValue - clamped) > 0.0001 {
                let undoFromValue = initialValue ?? oldValue
                if abs(undoFromValue - clamped) > 0.0001 {
                    registerUndo(from: undoFromValue, to: clamped)
                }
                value = clamped
                StudioDirtyTracker.markDirty()
            }
            textValue = String(format: format, clamped)
        } else {
            textValue = String(format: format, value)
        }
        initialValue = nil
    }

    private func registerUndo(from oldValue: Double, to newValue: Double) {
        guard let um = undoManager else { return }

        um.registerUndo(withTarget: um) { [weak um] _ in
            value = oldValue
            StudioDirtyTracker.markDirty()
            onCommit()

            if let target = um {
                registerRedo(on: target, from: oldValue, to: newValue)
            }
        }
    }

    private func registerRedo(on um: UndoManager, from oldValue: Double, to newValue: Double) {
        um.registerUndo(withTarget: um) { [weak um] _ in
            value = newValue
            StudioDirtyTracker.markDirty()
            onCommit()

            if um != nil {
                registerUndo(from: oldValue, to: newValue)
            }
        }
    }
}

// MARK: - ScrollView Anti-Jitter Configurator (Complete Gutter & Jitter Elimination)

public struct ScrollViewAntiJitterConfigurator: NSViewRepresentable {
    public init() {}

    public func makeNSView(context: Context) -> ConfiguratorView {
        return ConfiguratorView()
    }

    public func updateNSView(_ nsView: ConfiguratorView, context: Context) {
        nsView.applyConfiguration()
    }

    public final class ConfiguratorView: NSView {
        public override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            DispatchQueue.main.async { [weak self] in
                self?.applyConfiguration()
            }
        }

        public override func viewDidMoveToSuperview() {
            super.viewDidMoveToSuperview()
            DispatchQueue.main.async { [weak self] in
                self?.applyConfiguration()
            }
        }

        public func applyConfiguration() {
            guard let sv = findParentScrollView() else { return }
            sv.scrollerStyle = .overlay
            sv.autohidesScrollers = true
            sv.hasVerticalScroller = false
            sv.hasHorizontalScroller = false
            sv.verticalScroller?.isHidden = true
            sv.horizontalScroller?.isHidden = true
            sv.verticalScroller?.scrollerStyle = .overlay
            sv.horizontalScroller?.scrollerStyle = .overlay
            sv.automaticallyAdjustsContentInsets = false
            sv.contentInsets = NSEdgeInsetsZero
            sv.scrollerInsets = NSEdgeInsetsZero
        }

        private func findParentScrollView() -> NSScrollView? {
            if let sv = self.enclosingScrollView {
                return sv
            }
            var curr: NSView? = self.superview
            while let c = curr {
                if let sv = c as? NSScrollView {
                    return sv
                }
                if let sv = c.enclosingScrollView {
                    return sv
                }
                for sub in c.subviews {
                    if let sv = sub as? NSScrollView {
                        return sv
                    }
                }
                curr = c.superview
            }
            return nil
        }
    }
}

// MARK: - Reset Button

public struct ResetButton: View {
    public let isModified: Bool
    public let action: () -> Void

    public init(isModified: Bool, action: @escaping () -> Void) {
        self.isModified = isModified
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            Image(systemName: "arrow.counterclockwise")
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(isModified ? .blue : .secondary.opacity(0.3))
                .frame(width: 14, height: 14)
                .padding(4)
                .background(
                    RoundedRectangle(cornerRadius: 4)
                        .fill(isModified ? Color.blue.opacity(0.1) : Color.clear)
                )
        }
        .buttonStyle(.plain)
        .frame(width: 24, height: 24)
        .disabled(!isModified)
        .help("デフォルト値にリセット")
    }
}

// MARK: - Custom Stereo Glasses Icons

public struct AnaglyphGlassesView: View {
    public let isSelected: Bool

    public init(isSelected: Bool) {
        self.isSelected = isSelected
    }

    public var body: some View {
        HStack(spacing: 0) {
            // 左ヒンジ
            RoundedRectangle(cornerRadius: 1)
                .fill(isSelected ? Color.white : Color.primary)
                .frame(width: 2, height: 6)

            Spacer().frame(width: 1)

            // 左レンズ (シアン/青)
            ZStack {
                Circle()
                    .fill(Color(red: 0.0, green: 0.7, blue: 0.95).opacity(0.85))
                    .frame(width: 11, height: 11)
                Circle()
                    .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
                    .frame(width: 14, height: 14)
            }

            // ブリッジ (鼻あて)
            Path { path in
                path.move(to: CGPoint(x: 0, y: 3))
                path.addQuadCurve(to: CGPoint(x: 4, y: 3), control: CGPoint(x: 2, y: 0))
            }
            .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
            .frame(width: 4, height: 4)

            // 右レンズ (赤)
            ZStack {
                Circle()
                    .fill(Color(red: 0.9, green: 0.1, blue: 0.15).opacity(0.85))
                    .frame(width: 11, height: 11)
                Circle()
                    .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
                    .frame(width: 14, height: 14)
            }

            Spacer().frame(width: 1)

            // 右ヒンジ
            RoundedRectangle(cornerRadius: 1)
                .fill(isSelected ? Color.white : Color.primary)
                .frame(width: 2, height: 6)
        }
        .frame(width: 38, height: 18)
    }
}

public struct PolarizedGlassesView: View {
    public let isSelected: Bool

    public init(isSelected: Bool) {
        self.isSelected = isSelected
    }

    public var body: some View {
        HStack(spacing: 0) {
            // 左ヒンジ
            RoundedRectangle(cornerRadius: 1)
                .fill(isSelected ? Color.white : Color.primary)
                .frame(width: 2, height: 6)

            Spacer().frame(width: 1)

            // 左レンズ (偏光: 斜め45度スリット「／」)
            ZStack {
                Circle()
                    .fill(Color.primary.opacity(isSelected ? 0.3 : 0.15))
                    .frame(width: 11, height: 11)

                GeometryReader { geo in
                    Path { path in
                        for i in stride(from: -5, through: 15, by: 3) {
                            path.move(to: CGPoint(x: CGFloat(i), y: geo.size.height))
                            path.addLine(to: CGPoint(x: CGFloat(i + 10), y: 0))
                        }
                    }
                    .stroke(isSelected ? Color.white.opacity(0.8) : Color.primary.opacity(0.6), lineWidth: 0.8)
                }
                .frame(width: 11, height: 11)
                .clipShape(Circle())

                Circle()
                    .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
                    .frame(width: 14, height: 14)
            }

            // ブリッジ (鼻あて)
            Path { path in
                path.move(to: CGPoint(x: 0, y: 3))
                path.addQuadCurve(to: CGPoint(x: 4, y: 3), control: CGPoint(x: 2, y: 0))
            }
            .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
            .frame(width: 4, height: 4)

            // 右レンズ (偏光: 斜め-45度スリット「＼」)
            ZStack {
                Circle()
                    .fill(Color.primary.opacity(isSelected ? 0.3 : 0.15))
                    .frame(width: 11, height: 11)

                GeometryReader { geo in
                    Path { path in
                        for i in stride(from: -5, through: 15, by: 3) {
                            path.move(to: CGPoint(x: CGFloat(i), y: 0))
                            path.addLine(to: CGPoint(x: CGFloat(i + 10), y: geo.size.height))
                        }
                    }
                    .stroke(isSelected ? Color.white.opacity(0.8) : Color.primary.opacity(0.6), lineWidth: 0.8)
                }
                .frame(width: 11, height: 11)
                .clipShape(Circle())

                Circle()
                    .stroke(isSelected ? Color.white : Color.primary, lineWidth: 1.8)
                    .frame(width: 14, height: 14)
            }

            Spacer().frame(width: 1)

            // 右ヒンジ
            RoundedRectangle(cornerRadius: 1)
                .fill(isSelected ? Color.white : Color.primary)
                .frame(width: 2, height: 6)
        }
        .frame(width: 38, height: 18)
    }
}

// MARK: - Inspector Buttons

/// インスペクター上部のセグメントタブボタン（縦積みアイコン＋発光グラデーション型）
public struct InspectorTabButton: View {
    public let titleKey: String
    public let icon: String
    public let darkColor: Color
    public let brightColor: Color
    public let shortcut: String
    public let isSelected: Bool
    public let action: () -> Void

    @State private var isHovered = false

    public init(
        titleKey: String,
        icon: String,
        darkColor: Color,
        brightColor: Color,
        shortcut: String,
        isSelected: Bool,
        action: @escaping () -> Void
    ) {
        self.titleKey = titleKey
        self.icon = icon
        self.darkColor = darkColor
        self.brightColor = brightColor
        self.shortcut = shortcut
        self.isSelected = isSelected
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: icon)
                    .appSystemFont(size: 16, weight: .bold)
                    .foregroundColor(isSelected ? .white : brightColor.opacity(0.9))
                    .frame(height: 18)

                studioLocalizedText(titleKey)
                    .appSystemFont(size: 11.5, weight: .bold)
                    .foregroundColor(isSelected ? .white : .primary.opacity(0.88))
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
            }
            .frame(maxWidth: .infinity, minHeight: 50)
            .padding(.vertical, 4)
            .padding(.horizontal, 3)
            .background {
                if isSelected {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(
                            LinearGradient(
                                colors: [darkColor, brightColor],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .shadow(color: brightColor.opacity(0.45), radius: 5, x: 0, y: 2)
                } else {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(Color.white.opacity(isHovered ? 0.11 : 0.05))
                }
            }
            .overlay {
                RoundedRectangle(cornerRadius: 8)
                    .stroke(
                        isSelected ? brightColor : Color.white.opacity(isHovered ? 0.25 : 0.12),
                        lineWidth: isSelected ? 1.5 : 1.0
                    )
            }
        }
        .buttonStyle(.plain)
        .scaleEffect(isHovered ? 1.02 : 1.0)
        .animation(.spring(response: 0.2, dampingFraction: 0.7), value: isHovered)
        .animation(.spring(response: 0.25, dampingFraction: 0.75), value: isSelected)
        .onHover { hovering in
            isHovered = hovering
        }
        .customTooltip(studioLocalized(titleKey) + " (\(shortcut))")
    }
}

public struct InspectorGridButton: View {
    public let titleKey: String
    public let iconName: String?
    public let ratio: CGFloat? // アスペクト比判定用 (0 = 画面サイズ, -1 = 数値入力, -2 = 元画像比率, nil = 通常システムアイコン)
    public let isSelected: Bool
    public let colorTheme: LinearGradient // 選択時のグラデーション (青＝グローバル、紫＝キーフレーム)
    public let shadowColor: Color // 選択時の影の色
    public let strokeColor: Color // 選択時の枠線の色
    public let action: () -> Void

    @State private var isHovered = false

    public init(
        titleKey: String,
        iconName: String? = nil,
        ratio: CGFloat? = nil,
        isSelected: Bool,
        colorTheme: LinearGradient,
        shadowColor: Color,
        strokeColor: Color,
        action: @escaping () -> Void
    ) {
        self.titleKey = titleKey
        self.iconName = iconName
        self.ratio = ratio
        self.isSelected = isSelected
        self.colorTheme = colorTheme
        self.shadowColor = shadowColor
        self.strokeColor = strokeColor
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            VStack(spacing: 4) {
                ZStack {
                    if let ratio = ratio {
                        if ratio == 0 {
                            Image(systemName: "macbook.and.ipad")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundColor(isSelected ? .white : .secondary)
                        } else if ratio == -1 {
                            Image(systemName: "pencil.and.ruler")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundColor(isSelected ? .white : .secondary)
                        } else if ratio == -2 {
                            Image(systemName: "photo")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundColor(isSelected ? .white : .secondary)
                        } else {
                            RoundedRectangle(cornerRadius: 2)
                                .stroke(isSelected ? Color.white : Color.primary.opacity(0.6), lineWidth: 1.2)
                                .background(RoundedRectangle(cornerRadius: 2).fill(isSelected ? Color.white.opacity(0.2) : Color.clear))
                                .frame(width: ratio >= 1.0 ? 16 : 16 * ratio, height: ratio >= 1.0 ? 16 / ratio : 16)
                        }
                    } else if let iconName = iconName {
                        if iconName == "eyeglasses" {
                            AnaglyphGlassesView(isSelected: isSelected)
                                .scaleEffect(0.8)
                                .frame(height: 14)
                        } else if iconName == "polarized.glasses" {
                            PolarizedGlassesView(isSelected: isSelected)
                                .scaleEffect(0.8)
                                .frame(height: 14)
                        } else {
                            Image(systemName: iconName)
                                .font(.system(size: 13, weight: .bold))
                        }
                    }
                }
                .frame(width: 20, height: 18)

                studioLocalizedText(titleKey)
                    .font(.system(size: 11, weight: .bold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .foregroundColor(isSelected ? .white : .primary)
            .padding(.vertical, 6)
            .padding(.horizontal, 4)
            .frame(maxWidth: .infinity, minHeight: 48)
            .background {
                if isSelected {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(colorTheme)
                        .shadow(color: shadowColor.opacity(0.35), radius: 3, x: 0, y: 1.5)
                } else {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(Color.primary.opacity(isHovered ? 0.08 : 0.04))
                }
            }
            .overlay {
                RoundedRectangle(cornerRadius: 8)
                    .stroke(isSelected ? strokeColor : Color.clear, lineWidth: 1.2)
            }
        }
        .buttonStyle(.plain)
        .scaleEffect(isHovered ? 1.03 : 1.0)
        .animation(.spring(response: 0.25, dampingFraction: 0.6), value: isHovered)
        .animation(.spring(response: 0.25, dampingFraction: 0.6), value: isSelected)
        .onHover { hovering in
            isHovered = hovering
        }
    }
}

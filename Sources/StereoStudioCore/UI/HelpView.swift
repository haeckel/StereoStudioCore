import AppKit
import SwiftUI
import WebKit

public enum StudioDocumentationSupport {
    /// macOS の優先UI言語リスト（アプリ別言語設定を含む）から日本語優先かどうかを判定する。
    public static func prefersJapanese(preferredLanguages: [String] = Locale.preferredLanguages) -> Bool {
        guard let first = preferredLanguages.first, !first.isEmpty else {
            return true
        }
        return first.lowercased().hasPrefix("ja")
    }

    /// アプリ名と言語に応じた公式オンラインマニュアル URL を返す。
    public static func onlineManualURL(forAppName appName: String, isJapanese: Bool) -> URL? {
        let normalized = appName
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: " ", with: "")

        let subdomain: String?
        if normalized.contains("viewstereo") {
            subdomain = "viewstereo"
        } else if normalized.contains("2dtostereo") || normalized.contains("twodtostereo") {
            subdomain = "2dtostereo"
        } else if normalized.contains("splatstereo") {
            subdomain = "splatstereo"
        } else if normalized.contains("depthstereo") {
            subdomain = "depthstereo"
        } else if normalized.contains("panorstereo") {
            subdomain = "panorstereo"
        } else {
            subdomain = nil
        }

        guard let subdomain else { return nil }
        let page = isJapanese ? "docs.html?lang=ja" : "docs_en.html?lang=en"
        return URL(string: "https://\(subdomain).p-media.jp/\(page)")
    }

    /// Bundle.main および同梱 SwiftPM リソースバンドル（*.bundle）からヘルプ HTML の URL を解決する。
    public static func resolveHelpFileURL(
        helpFileName: String,
        preferredBundle: Bundle? = nil,
        mainBundle: Bundle = .main
    ) -> URL? {
        if let preferredBundle,
           let url = preferredBundle.url(forResource: helpFileName, withExtension: "html") {
            return url
        }
        if let url = mainBundle.url(forResource: helpFileName, withExtension: "html") {
            return url
        }

        let searchDirs = [mainBundle.resourceURL, mainBundle.bundleURL].compactMap { $0 }
        for dir in searchDirs {
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            ) else { continue }
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            where entry.pathExtension == "bundle" {
                if let subBundle = Bundle(url: entry),
                   let url = subBundle.url(forResource: helpFileName, withExtension: "html") {
                    return url
                }
            }
        }
        return nil
    }
}

public struct HelpWebView: NSViewRepresentable {
    public let helpFileName: String
    public let preferredBundle: Bundle?

    public init(helpFileName: String, preferredBundle: Bundle? = nil) {
        self.helpFileName = helpFileName
        self.preferredBundle = preferredBundle
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        // 同梱リソースへのアクセスを許可
        config.preferences.setValue(true, forKey: "allowFileAccessFromFileURLs")
        config.setValue(true, forKey: "allowUniversalAccessFromFileURLs")

        let webView = WKWebView(frame: .zero, configuration: config)
        webView.navigationDelegate = context.coordinator
        webView.setValue(false, forKey: "drawsBackground") // 透過背景対応
        return webView
    }

    public func updateNSView(_ nsView: WKWebView, context: Context) {
        if context.coordinator.loadedHelpFileName == helpFileName {
            return
        }
        if let url = StudioDocumentationSupport.resolveHelpFileURL(
            helpFileName: helpFileName,
            preferredBundle: preferredBundle
        ) {
            context.coordinator.loadedHelpFileName = helpFileName
            nsView.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
        }
    }

    public final class Coordinator: NSObject, WKNavigationDelegate {
        var loadedHelpFileName: String?

        public func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void
        ) {
            if let url = navigationAction.request.url,
               let scheme = url.scheme?.lowercased(),
               scheme == "http" || scheme == "https" {
                if navigationAction.navigationType == .linkActivated || navigationAction.targetFrame == nil {
                    NSWorkspace.shared.open(url)
                    decisionHandler(.cancel)
                    return
                }
            }
            decisionHandler(.allow)
        }
    }
}

public struct HelpView: View {
    public let isJapanese: Bool
    public let fallbackAppName: String
    public let preferredBundle: Bundle?
    @State private var selectedIsJapanese: Bool
    @Environment(\.dismiss) private var dismiss

    public init(
        isJapanese: Bool,
        fallbackAppName: String = "StereoStudio",
        preferredBundle: Bundle? = nil
    ) {
        self.isJapanese = isJapanese
        self.fallbackAppName = fallbackAppName
        self.preferredBundle = preferredBundle
        self._selectedIsJapanese = State(initialValue: isJapanese)
    }

    private var appDisplayName: String {
        (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? fallbackAppName
    }

    private var helpWindowTitle: String {
        selectedIsJapanese ? "\(appDisplayName) ヘルプ" : "\(appDisplayName) Help"
    }

    private var resolvedOnlineManualURL: URL? {
        StudioDocumentationSupport.onlineManualURL(
            forAppName: fallbackAppName,
            isJapanese: selectedIsJapanese
        ) ?? StudioDocumentationSupport.onlineManualURL(
            forAppName: appDisplayName,
            isJapanese: selectedIsJapanese
        )
    }

    public var body: some View {
        NavigationStack {
            HelpWebView(
                helpFileName: selectedIsJapanese ? "help_ja" : "help_en",
                preferredBundle: preferredBundle
            )
            .background(Color(NSColor.windowBackgroundColor))
            .edgesIgnoringSafeArea(.all)
            .frame(minWidth: 600, minHeight: 400)
            .toolbar {
                ToolbarItem(placement: .automatic) {
                    Picker(
                        selectedIsJapanese ? "言語" : "Language",
                        selection: $selectedIsJapanese
                    ) {
                        Text("日本語").tag(true)
                        Text("English").tag(false)
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 150)
                    .help(selectedIsJapanese ? "ヘルプの表示言語を切り替え" : "Switch Help language")
                }

                if let manualURL = resolvedOnlineManualURL {
                    ToolbarItem(placement: .automatic) {
                        Button {
                            NSWorkspace.shared.open(manualURL)
                        } label: {
                            Label(
                                selectedIsJapanese ? "オンラインマニュアル" : "Online Manual",
                                systemImage: "globe"
                            )
                        }
                        .help(selectedIsJapanese ? "ブラウザでオンラインマニュアルを開く" : "Open Online Manual in browser")
                    }
                }

                ToolbarItem(placement: .confirmationAction) {
                    Button(selectedIsJapanese ? "閉じる" : "Close") {
                        dismiss()
                    }
                }
            }
        }
        .navigationTitle(helpWindowTitle)
        .onChange(of: isJapanese) { _, newValue in
            selectedIsJapanese = newValue
        }
        .onAppear {
            // Find the window and disable state restoration so it doesn't auto-open next launch
            DispatchQueue.main.async {
                if let window = NSApplication.shared.windows.first(where: {
                    $0.title == "\(appDisplayName) ヘルプ" || $0.title == "\(appDisplayName) Help"
                }) {
                    window.isRestorable = false
                }
            }
        }
    }
}

import AppKit
import SwiftUI
import WebKit

public struct HelpWebView: NSViewRepresentable {
    public let helpFileName: String

    public init(helpFileName: String) {
        self.helpFileName = helpFileName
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
        if let url = Bundle.main.url(forResource: helpFileName, withExtension: "html") {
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
    @Environment(\.dismiss) private var dismiss

    public init(isJapanese: Bool, fallbackAppName: String = "StereoStudio") {
        self.isJapanese = isJapanese
        self.fallbackAppName = fallbackAppName
    }

    private var appDisplayName: String {
        (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? fallbackAppName
    }

    private var helpWindowTitle: String {
        isJapanese ? "\(appDisplayName) ヘルプ" : "\(appDisplayName) Help"
    }

    public var body: some View {
        NavigationStack {
            HelpWebView(helpFileName: isJapanese ? "help_ja" : "help_en")
                .background(Color(NSColor.windowBackgroundColor))
                .edgesIgnoringSafeArea(.all)
                .frame(minWidth: 600, minHeight: 400)
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button(isJapanese ? "閉じる" : "Close") {
                            dismiss()
                        }
                    }
                }
        }
        .navigationTitle(helpWindowTitle)
        .onAppear {
            // Find the window and disable state restoration so it doesn't auto-open next launch
            DispatchQueue.main.async {
                if let window = NSApplication.shared.windows.first(where: { $0.title == helpWindowTitle }) {
                    window.isRestorable = false
                }
            }
        }
    }
}

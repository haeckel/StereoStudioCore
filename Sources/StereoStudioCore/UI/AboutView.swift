import SwiftUI

/// アプリ別のブランド表示設定
public struct AboutBrandInfo {
    /// 共通マイルストーンエディション名（表示ラベル専用・SemVer とは独立）
    public static let defaultEditionLabel = "2026.12 · Shared Model Hub"

    public let prefixTitle: String
    public let suffixTitle: String
    public let badgeLetter: String
    public let subtitleKey: String?
    public let engineTagline: String
    public let editionLabel: String?
    public let versionOverride: String?
    public let fallbackVersion: String
    public let fallbackBuild: String
    public let websiteURL: URL?
    public let websiteLabel: String?
    public let copyrightText: String
    public let windowWidth: CGFloat
    public let windowHeight: CGFloat

    public init(
        prefixTitle: String,
        suffixTitle: String = "Stereo",
        badgeLetter: String,
        subtitleKey: String? = "premium_subtitle",
        engineTagline: String,
        editionLabel: String? = AboutBrandInfo.defaultEditionLabel,
        versionOverride: String? = nil,
        fallbackVersion: String = "0.1.0",
        fallbackBuild: String = "1",
        websiteURL: URL? = nil,
        websiteLabel: String? = nil,
        copyrightText: String,
        windowWidth: CGFloat = 520,
        windowHeight: CGFloat = 400
    ) {
        self.prefixTitle = prefixTitle
        self.suffixTitle = suffixTitle
        self.badgeLetter = badgeLetter
        self.subtitleKey = subtitleKey
        self.engineTagline = engineTagline
        self.editionLabel = editionLabel
        self.versionOverride = versionOverride
        self.fallbackVersion = fallbackVersion
        self.fallbackBuild = fallbackBuild
        self.websiteURL = websiteURL
        self.websiteLabel = websiteLabel
        self.copyrightText = copyrightText
        self.windowWidth = windowWidth
        self.windowHeight = windowHeight
    }

    public static let panorStereo = AboutBrandInfo(
        prefixTitle: "Panor",
        suffixTitle: "Stereo",
        badgeLetter: "P",
        subtitleKey: "premium_subtitle",
        engineTagline: "Apple Silicon Native | Panoramic & High-Fidelity 2.5D Stereo Engine",
        fallbackVersion: "0.5.0",
        fallbackBuild: "1",
        websiteURL: URL(string: "https://panorstereo.p-media.jp/"),
        websiteLabel: "panorstereo.p-media.jp",
        copyrightText: "© 2026 PanorStereo Project. All rights reserved.",
        windowWidth: 520,
        windowHeight: 400
    )

    public static let depthStereo = AboutBrandInfo(
        prefixTitle: "Depth",
        suffixTitle: "Stereo",
        badgeLetter: "D",
        subtitleKey: "premium_subtitle",
        engineTagline: "Apple Silicon Native | High-Fidelity 2.5D Depth Stereo Engine",
        fallbackVersion: "0.4.0",
        fallbackBuild: "0.4.0",
        websiteURL: URL(string: "https://depthstereo.p-media.jp/"),
        websiteLabel: "depthstereo.p-media.jp",
        copyrightText: "© 2026 DepthStereo Project. All rights reserved.",
        windowWidth: 520,
        windowHeight: 380
    )

    public static let splatStereo = AboutBrandInfo(
        prefixTitle: "Splat",
        suffixTitle: "Stereo",
        badgeLetter: "S",
        subtitleKey: "premium_subtitle",
        engineTagline: "Apple Silicon Native | Dual 3DGS Engine (SHARP & InfiniSplat)",
        fallbackVersion: "2.3.0",
        fallbackBuild: "2.3.0",
        websiteURL: URL(string: "https://splatstereo.p-media.jp/"),
        websiteLabel: "splatstereo.p-media.jp",
        copyrightText: "© 2026 SplatStereo Project. All rights reserved.",
        windowWidth: 520,
        windowHeight: 380
    )

    public static let twoDToStereo = AboutBrandInfo(
        prefixTitle: "2Dto",
        suffixTitle: "Stereo",
        badgeLetter: "2",
        subtitleKey: nil,
        engineTagline: "2D Photo & Video to Stereoscopic 3D / Spatial Media Studio",
        fallbackVersion: "0.2.0",
        fallbackBuild: "1",
        websiteURL: URL(string: "https://2dtostereo.p-media.jp/"),
        websiteLabel: "2dtostereo.p-media.jp",
        copyrightText: "© 2026 StereoStudio Labs / P-Media. All rights reserved.",
        windowWidth: 540,
        windowHeight: 390
    )
}

// MARK: - Premium About View

public struct AboutView: View {
    public let brand: AboutBrandInfo
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var colorScheme
    @State private var isHoveringClose = false

    public init(brand: AboutBrandInfo = .panorStereo) {
        self.brand = brand
    }

    private var formattedVersion: String {
        if let override = brand.versionOverride {
            return override
        }
        let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? brand.fallbackVersion
        let buildNumber = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? brand.fallbackBuild
        return "Version \(appVersion) (\(buildNumber))"
    }

    public var body: some View {
        ZStack {
            // Premium Gradient Background (Dynamic for Light/Dark Mode)
            LinearGradient(
                gradient: Gradient(colors: colorScheme == .dark ? [
                    Color(red: 0.05, green: 0.05, blue: 0.07),
                    Color(red: 0.08, green: 0.08, blue: 0.11)
                ] : [
                    Color(red: 0.94, green: 0.95, blue: 0.97),
                    Color(red: 0.97, green: 0.98, blue: 0.99)
                ]),
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .ignoresSafeArea()

            // Outer Border Glow (Dynamic)
            RoundedRectangle(cornerRadius: 24)
                .stroke(
                    LinearGradient(
                        colors: colorScheme == .dark ? [
                            Color.palestineGreen.opacity(0.35),
                            Color.palestineRed.opacity(0.15),
                            Color.clear
                        ] : [
                            Color.palestineGreen.opacity(0.20),
                            Color.palestineRed.opacity(0.10),
                            Color.clear
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1.5
                )
                .ignoresSafeArea()

            // Subtle Grid pattern or radial glow (Dynamic)
            RadialGradient(
                gradient: Gradient(colors: [
                    Color.palestineGreen.opacity(colorScheme == .dark ? 0.08 : 0.05),
                    Color.clear
                ]),
                center: .center,
                startRadius: 0,
                endRadius: 300
            )
            .ignoresSafeArea()

            VStack(spacing: 22) {
                // Top Close button
                HStack {
                    Spacer()
                    Button(action: {
                        dismiss()
                    }) {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 20))
                            .foregroundColor(isHoveringClose ? .palestineRed : .secondary.opacity(0.6))
                            .scaleEffect(isHoveringClose ? 1.1 : 1.0)
                            .animation(.spring(response: 0.2, dampingFraction: 0.6), value: isHoveringClose)
                    }
                    .buttonStyle(.plain)
                    .onHover { hovering in
                        isHoveringClose = hovering
                    }
                }
                .padding(.top, -10)
                .padding(.trailing, -10)

                // Beautiful App Icon with shadow & border
                ZStack {
                    RoundedRectangle(cornerRadius: 28)
                        .fill(Color.black.opacity(colorScheme == .dark ? 0.4 : 0.15))
                        .frame(width: 120, height: 120)
                        .blur(radius: 10)
                        .offset(y: 6)

                    if let image = NSImage(named: "NSApplicationIcon") {
                        Image(nsImage: image)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 112, height: 112)
                            .clipShape(RoundedRectangle(cornerRadius: 26))
                            .overlay(
                                RoundedRectangle(cornerRadius: 26)
                                    .stroke(
                                        LinearGradient(
                                            colors: [.white.opacity(0.2), .clear],
                                            startPoint: .top,
                                            endPoint: .bottom
                                        ),
                                        lineWidth: 1.5
                                    )
                            )
                    } else {
                        RoundedRectangle(cornerRadius: 26)
                            .fill(
                                LinearGradient(
                                    colors: [Color.palestineGreen, Color(red: 0.0, green: 0.35, blue: 0.18)],
                                    startPoint: .top,
                                    endPoint: .bottom
                                )
                            )
                            .frame(width: 112, height: 112)
                            .overlay(
                                Text(brand.badgeLetter)
                                    .font(.system(size: 64, weight: .black, design: .rounded))
                                    .foregroundColor(.white)
                            )
                    }
                }

                // App Title & Subtitle
                VStack(spacing: 8) {
                    HStack(spacing: 0) {
                        Text(brand.prefixTitle)
                            .font(.system(size: 34, weight: .black, design: .rounded))
                            .foregroundColor(colorScheme == .dark ? .white : .black)
                        Text(brand.suffixTitle)
                            .font(.system(size: 34, weight: .black, design: .rounded))
                            .foregroundColor(.palestineGreen)
                    }
                    .shadow(color: Color.palestineGreen.opacity(colorScheme == .dark ? 0.4 : 0.25), radius: 12, x: 0, y: 0)

                    if let subtitleKey = brand.subtitleKey {
                        let resolved = studioLocalized(subtitleKey)
                        if resolved != subtitleKey {
                            Text(verbatim: resolved)
                                .font(.system(.subheadline, design: .rounded))
                                .fontWeight(.semibold)
                                .foregroundColor(colorScheme == .dark ? .gray : .secondary)
                                .multilineTextAlignment(.center)
                        }
                    }
                }

                // Version Block
                VStack(spacing: 6) {
                    Text(formattedVersion)
                        .font(.system(.body, design: .monospaced))
                        .fontWeight(.bold)
                        .foregroundColor(colorScheme == .dark ? .white.opacity(0.95) : .primary)

                    if let edition = brand.editionLabel, !edition.isEmpty {
                        Text(edition)
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .foregroundColor(.palestineGreen)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 2)
                            .background(Color.palestineGreen.opacity(colorScheme == .dark ? 0.14 : 0.10))
                            .clipShape(Capsule())
                    }

                    Text(brand.engineTagline)
                        .font(.system(.caption, design: .rounded))
                        .fontWeight(.medium)
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 10)
                .background(colorScheme == .dark ? Color.white.opacity(0.03) : Color.black.opacity(0.03))
                .cornerRadius(14)
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(
                            LinearGradient(
                                colors: colorScheme == .dark ? [.white.opacity(0.08), .clear] : [.black.opacity(0.08), .clear],
                                startPoint: .top,
                                endPoint: .bottom
                            ),
                            lineWidth: 1
                        )
                )

                // Official Website Link
                if let websiteURL = brand.websiteURL {
                    Button(action: {
                        NSWorkspace.shared.open(websiteURL)
                    }) {
                        HStack(spacing: 6) {
                            Image(systemName: "globe")
                                .font(.system(size: 11, weight: .semibold))
                            Text(brand.websiteLabel ?? websiteURL.absoluteString)
                                .font(.system(size: 11, weight: .semibold, design: .rounded))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 9, weight: .bold))
                        }
                        .foregroundColor(colorScheme == .dark ? .white.opacity(0.85) : .primary.opacity(0.85))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(colorScheme == .dark ? Color.white.opacity(0.06) : Color.black.opacity(0.05))
                        .cornerRadius(8)
                    }
                    .buttonStyle(.plain)
                }

                Spacer()

                // Copyright Notice
                Text(brand.copyrightText)
                    .font(.system(size: 11, design: .rounded))
                    .foregroundColor(.secondary.opacity(0.6))
            }
            .padding(28)
        }
        .frame(width: brand.windowWidth, height: brand.windowHeight)
    }
}

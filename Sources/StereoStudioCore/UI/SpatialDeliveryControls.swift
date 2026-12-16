import SwiftUI

/// 写真.app への登録と Vision Pro 等への AirDrop 連携をワンクリックで提供する共通 SwiftUI メニューボタン
public struct SpatialDeliveryMenuButton: View {
    public let isEnabled: Bool
    public let isJapanese: Bool
    public let prepareItems: @MainActor () async throws -> [SpatialDeliveryItem]
    public let onStatusUpdate: @MainActor (String) -> Void

    @State private var isDelivering = false
    @State private var showPermissionAlert = false
    @State private var errorMessage: String?

    public init(
        isEnabled: Bool,
        isJapanese: Bool = (Locale.preferredLanguages.first?.hasPrefix("ja") ?? false),
        prepareItems: @escaping @MainActor () async throws -> [SpatialDeliveryItem],
        onStatusUpdate: @escaping @MainActor (String) -> Void = { _ in }
    ) {
        self.isEnabled = isEnabled
        self.isJapanese = isJapanese
        self.prepareItems = prepareItems
        self.onStatusUpdate = onStatusUpdate
    }

    public init(
        isEnabled: Bool,
        isJapanese: Bool = (Locale.preferredLanguages.first?.hasPrefix("ja") ?? false),
        prepareItem: @escaping @MainActor () async throws -> SpatialDeliveryItem?,
        onStatusUpdate: @escaping @MainActor (String) -> Void = { _ in }
    ) {
        self.isEnabled = isEnabled
        self.isJapanese = isJapanese
        self.prepareItems = {
            if let item = try await prepareItem() {
                return [item]
            }
            return []
        }
        self.onStatusUpdate = onStatusUpdate
    }

    public var body: some View {
        Menu {
            Button {
                deliver(to: .photos)
            } label: {
                Label(
                    isJapanese ? "「写真」アプリに保存" : "Save to Photos",
                    systemImage: "photo.on.rectangle.angled"
                )
            }

            Button {
                deliver(to: .airDrop)
            } label: {
                Label(
                    isJapanese ? "AirDrop で送信..." : "Send via AirDrop...",
                    systemImage: "paperplane.fill"
                )
            }
        } label: {
            if isDelivering {
                ProgressView()
                    .controlSize(.small)
                    .frame(width: 16, height: 16)
                    .padding(.vertical, 5)
            } else {
                Image(systemName: "square.and.arrow.up")
                    .padding(.vertical, 7)
            }
        }
        .menuStyle(.borderedButton)
        .disabled(!isEnabled || isDelivering)
        .help(isJapanese ? "「写真」アプリへ保存 / AirDrop で送信" : "Save to Photos / Send via AirDrop")
        .alert(
            isJapanese ? "「写真」アプリへのアクセス権限" : "Photos Access Required",
            isPresented: $showPermissionAlert
        ) {
            Button(isJapanese ? "システム設定を開く" : "Open System Settings") {
                SpatialDeliveryService.openPhotosPrivacySettings()
            }
            Button(isJapanese ? "閉じる" : "Close", role: .cancel) {}
        } message: {
            Text(
                isJapanese
                    ? "空間写真・空間動画を「写真」アプリへ保存するには、システム設定 ＞ プライバシーとセキュリティ ＞ 写真 でアクセスを許可してください。"
                    : "To save spatial photos and videos to Photos, please allow access in System Settings > Privacy & Security > Photos."
            )
        }
        .alert(
            isJapanese ? "共有エラー" : "Delivery Error",
            isPresented: Binding(
                get: { errorMessage != nil },
                set: { if !$0 { errorMessage = nil } }
            )
        ) {
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    private enum Destination {
        case photos
        case airDrop
    }

    private func deliver(to destination: Destination) {
        guard !isDelivering else { return }
        isDelivering = true
        onStatusUpdate(isJapanese ? "空間メディアを準備中..." : "Preparing spatial media...")

        Task { @MainActor in
            defer { isDelivering = false }
            do {
                let items = try await prepareItems()
                guard !items.isEmpty else {
                    onStatusUpdate(isJapanese ? "書き出しの準備をキャンセルしました。" : "Delivery cancelled.")
                    return
                }
                let containsSpatial = items.contains { $0.kind == .spatialPhoto || $0.kind == .spatialVideo }
                switch destination {
                case .photos:
                    onStatusUpdate(isJapanese ? "「写真」アプリへ登録中..." : "Saving to Photos...")
                    try await SpatialDeliveryService.shared.saveToPhotoLibrary(items)
                    if containsSpatial {
                        onStatusUpdate(isJapanese ? "「写真」アプリへ空間メディアとして保存しました（iCloud で Vision Pro と自動同期されます）。" : "Saved spatial media to Photos (syncs via iCloud to Vision Pro).")
                    } else {
                        onStatusUpdate(isJapanese ? "「写真」アプリへ保存しました。" : "Saved to Photos.")
                    }
                case .airDrop:
                    onStatusUpdate(isJapanese ? "AirDrop 共有シートを起動中..." : "Opening AirDrop...")
                    try await SpatialDeliveryService.shared.sendViaAirDrop(items)
                    onStatusUpdate(isJapanese ? "AirDrop 共有を完了しました。" : "AirDrop delivery completed.")
                }
            } catch let deliveryError as SpatialDeliveryError {
                if deliveryError == .photoLibraryPermissionDenied {
                    showPermissionAlert = true
                } else {
                    errorMessage = deliveryError.localizedDescription
                }
                onStatusUpdate(deliveryError.localizedDescription)
            } catch {
                errorMessage = error.localizedDescription
                onStatusUpdate(error.localizedDescription)
            }
        }
    }
}

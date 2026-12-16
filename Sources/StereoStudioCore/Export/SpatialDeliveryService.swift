import AppKit
import Foundation
import Photos

/// 配信・共有する空間メディアの種別
public enum SpatialDeliverableKind: Sendable, Equatable {
    case spatialPhoto
    case spatialVideo
    case image
    case video

    var photoResourceType: PHAssetResourceType {
        switch self {
        case .spatialPhoto, .image:
            return .photo
        case .spatialVideo, .video:
            return .video
        }
    }
}

/// 写真.app 登録や AirDrop 送信へ渡すメディア項目
public struct SpatialDeliveryItem: Sendable, Equatable {
    public let url: URL
    public let kind: SpatialDeliverableKind
    public let isTemporaryFile: Bool

    public init(url: URL, kind: SpatialDeliverableKind, isTemporaryFile: Bool = false) {
        self.url = url
        self.kind = kind
        self.isTemporaryFile = isTemporaryFile
    }
}

/// 空間メディア配信・連携時のエラー
public enum SpatialDeliveryError: LocalizedError, Sendable, Equatable {
    case invalidFileURL(URL)
    case photoLibraryPermissionDenied
    case photoLibrarySaveFailed(String)
    case airDropUnavailable
    case airDropFailed(String)

    public var errorDescription: String? {
        let isJa = Locale.preferredLanguages.first?.hasPrefix("ja") ?? false
        switch self {
        case .invalidFileURL(let url):
            return isJa
                ? "出力ファイルが見つかりません: \(url.lastPathComponent)"
                : "Output file not found: \(url.lastPathComponent)"
        case .photoLibraryPermissionDenied:
            return isJa
                ? "「写真」アプリへの追加権限が許可されていません。システム設定 ＞ プライバシーとセキュリティ ＞ 写真 からアクセスを許可してください。"
                : "Access to Photos is not authorized. Please allow access in System Settings > Privacy & Security > Photos."
        case .photoLibrarySaveFailed(let detail):
            return isJa
                ? "「写真」アプリへの保存に失敗しました: \(detail)"
                : "Failed to save to Photos: \(detail)"
        case .airDropUnavailable:
            return isJa
                ? "この環境では AirDrop 共有サービスを利用できません。"
                : "AirDrop sharing service is unavailable on this Mac."
        case .airDropFailed(let detail):
            return isJa
                ? "AirDrop 送信に失敗しました: \(detail)"
                : "AirDrop sharing failed: \(detail)"
        }
    }
}

/// PhotoKit の権限取得・保存処理を抽象化するバックエンド（テスト差し替え用）
public protocol PhotoLibraryDeliveryBackend: Sendable {
    func requestAddOnlyAuthorization() async -> PHAuthorizationStatus
    func addAsset(at fileURL: URL, resourceType: PHAssetResourceType) async throws
}

public struct SystemPhotoLibraryBackend: PhotoLibraryDeliveryBackend {
    public init() {}

    public func requestAddOnlyAuthorization() async -> PHAuthorizationStatus {
        let current = PHPhotoLibrary.authorizationStatus(for: .addOnly)
        if current == .notDetermined {
            return await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        }
        return current
    }

    public func addAsset(at fileURL: URL, resourceType: PHAssetResourceType) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            PHPhotoLibrary.shared().performChanges({
                let request = PHAssetCreationRequest.forAsset()
                let options = PHAssetResourceCreationOptions()
                options.shouldMoveFile = false
                request.addResource(with: resourceType, fileURL: fileURL, options: options)
            }, completionHandler: { success, error in
                if let error {
                    continuation.resume(throwing: SpatialDeliveryError.photoLibrarySaveFailed(error.localizedDescription))
                } else if success {
                    continuation.resume()
                } else {
                    continuation.resume(throwing: SpatialDeliveryError.photoLibrarySaveFailed("Unknown PhotoKit error"))
                }
            })
        }
    }
}

/// 空間写真・空間動画の「写真.app 登録」および「Vision Pro 等への AirDrop 連携」を一元管理するサービス
@MainActor
public final class SpatialDeliveryService: NSObject {
    public static let shared = SpatialDeliveryService()

    private let photoBackend: any PhotoLibraryDeliveryBackend
    private var activeAirDropCoordinators: [UUID: AirDropSessionCoordinator] = [:]

    public init(photoBackend: any PhotoLibraryDeliveryBackend = SystemPhotoLibraryBackend()) {
        self.photoBackend = photoBackend
        super.init()
    }

    /// 配信用の一時ファイル出力先を生成する（ディレクトリも自動作成）
    public static func makeTemporaryDeliveryURL(filename: String, ext: String) throws -> URL {
        let sanitizedBase = filename
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let safeName = sanitizedBase.isEmpty ? "StereoStudio_Spatial" : sanitizedBase
        let cleanExt = ext.trimmingCharacters(in: CharacterSet(charactersIn: ".")).isEmpty
            ? "heic"
            : ext.trimmingCharacters(in: CharacterSet(charactersIn: "."))

        let sessionDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("StereoStudioDelivery", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        return sessionDir.appendingPathComponent("\(safeName).\(cleanExt)")
    }

    /// 「写真」アプリへ空間写真 / 空間動画 / 画像を登録する（メタデータ保持のため PHAssetCreationRequest を使用）
    public func saveToPhotoLibrary(_ item: SpatialDeliveryItem) async throws {
        try await saveToPhotoLibrary([item])
    }

    /// 複数の項目をまとめて「写真」アプリへ登録する（左右個別 L/R 等に対応）
    public func saveToPhotoLibrary(_ items: [SpatialDeliveryItem]) async throws {
        defer { items.forEach(cleanupIfTemporary) }
        guard !items.isEmpty else { return }

        for item in items {
            guard FileManager.default.fileExists(atPath: item.url.path) else {
                throw SpatialDeliveryError.invalidFileURL(item.url)
            }
        }

        let status = await photoBackend.requestAddOnlyAuthorization()
        guard status == .authorized || status == .limited else {
            throw SpatialDeliveryError.photoLibraryPermissionDenied
        }

        for item in items {
            try await photoBackend.addAsset(at: item.url, resourceType: item.kind.photoResourceType)
        }
    }

    /// Vision Pro など近接デバイスへ AirDrop 共有シートを起動する（送信完了まで一時ファイルを保持し、完了後に削除）
    public func sendViaAirDrop(_ item: SpatialDeliveryItem) async throws {
        try await sendViaAirDrop([item])
    }

    /// 複数の項目をまとめて AirDrop 共有シートで送信する
    public func sendViaAirDrop(_ items: [SpatialDeliveryItem]) async throws {
        guard !items.isEmpty else { return }
        for item in items {
            guard FileManager.default.fileExists(atPath: item.url.path) else {
                items.forEach(cleanupIfTemporary)
                throw SpatialDeliveryError.invalidFileURL(item.url)
            }
        }

        guard let service = NSSharingService(named: .sendViaAirDrop) else {
            items.forEach(cleanupIfTemporary)
            throw SpatialDeliveryError.airDropUnavailable
        }

        let shareItems: [Any] = items.map(\.url)
        guard service.canPerform(withItems: shareItems) else {
            items.forEach(cleanupIfTemporary)
            throw SpatialDeliveryError.airDropUnavailable
        }

        let sessionID = UUID()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let coordinator = AirDropSessionCoordinator(
                service: service,
                onComplete: { [weak self] result in
                    items.forEach { self?.cleanupIfTemporary($0) }
                    self?.activeAirDropCoordinators.removeValue(forKey: sessionID)
                    switch result {
                    case .success:
                        continuation.resume()
                    case .failure(let error):
                        continuation.resume(throwing: error)
                    }
                }
            )
            activeAirDropCoordinators[sessionID] = coordinator
            service.delegate = coordinator
            service.perform(withItems: shareItems)
        }
    }

    /// macOS システム設定の「プライバシーとセキュリティ ＞ 写真」を開く
    public static func openPhotosPrivacySettings() {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Photos") else {
            return
        }
        NSWorkspace.shared.open(url)
    }

    /// 3D/2.5D スタジオのアクティブな Metal シーンから現在の設定で配信用アイテムを取得する
    public static func requestActiveSceneDelivery() async throws -> [SpatialDeliveryItem] {
        try await withCheckedThrowingContinuation { continuation in
            let box = SpatialDeliveryCallbackBox(continuation)
            NotificationCenter.default.post(
                name: .stereoStudioRequestImageDelivery,
                object: box
            )
            // 万一ハンドラが登録されていない場合のタイムアウト保護
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 30_000_000_000)
                box.failIfPending(SpatialDeliveryError.photoLibrarySaveFailed("Scene render timed out."))
            }
        }
    }

    private func cleanupIfTemporary(_ item: SpatialDeliveryItem) {
        guard item.isTemporaryFile else { return }
        let fm = FileManager.default
        try? fm.removeItem(at: item.url)
        let parent = item.url.deletingLastPathComponent()
        if parent.deletingLastPathComponent().lastPathComponent == "StereoStudioDelivery" {
            let remaining = (try? fm.contentsOfDirectory(atPath: parent.path)) ?? []
            if remaining.isEmpty {
                try? fm.removeItem(at: parent)
            }
        }
    }
}

@MainActor
private final class AirDropSessionCoordinator: NSObject, NSSharingServiceDelegate {
    private let service: NSSharingService
    private var onComplete: ((Result<Void, Error>) -> Void)?

    init(service: NSSharingService, onComplete: @escaping (Result<Void, Error>) -> Void) {
        self.service = service
        self.onComplete = onComplete
        super.init()
    }

    func sharingService(_ sharingService: NSSharingService, didShareItems items: [Any]) {
        finish(with: .success(()))
    }

    func sharingService(_ sharingService: NSSharingService, didFailToShareItems items: [Any], error: Error) {
        let nsError = error as NSError
        // ユーザーによるキャンセルはエラー扱いにせず正常終了とする
        if nsError.domain == NSCocoaErrorDomain && nsError.code == NSUserCancelledError {
            finish(with: .success(()))
        } else {
            finish(with: .failure(SpatialDeliveryError.airDropFailed(error.localizedDescription)))
        }
    }

    private func finish(with result: Result<Void, Error>) {
        guard let callback = onComplete else { return }
        onComplete = nil
        service.delegate = nil
        callback(result)
    }
}

public extension Notification.Name {
    static let stereoStudioRequestImageDelivery = Notification.Name("StereoStudioRequestImageDelivery")
}

/// アクティブなシーンから非同期で配信アイテムを受け取るためのコールバックラッパー
@MainActor
public final class SpatialDeliveryCallbackBox {
    private var continuation: CheckedContinuation<[SpatialDeliveryItem], Error>?

    public init(_ continuation: CheckedContinuation<[SpatialDeliveryItem], Error>) {
        self.continuation = continuation
    }

    public func succeed(_ items: [SpatialDeliveryItem]) {
        continuation?.resume(returning: items)
        continuation = nil
    }

    public func fail(_ error: Error) {
        continuation?.resume(throwing: error)
        continuation = nil
    }

    public func failIfPending(_ error: Error) {
        guard let cont = continuation else { return }
        continuation = nil
        cont.resume(throwing: error)
    }
}

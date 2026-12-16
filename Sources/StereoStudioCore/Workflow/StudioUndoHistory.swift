import Foundation

/// スナップショットとアクション名を保持する Undo/Redo エントリ
public struct StudioUndoEntry<Snapshot> {
    public let snapshot: Snapshot
    public let actionName: String?

    public init(snapshot: Snapshot, actionName: String? = nil) {
        self.snapshot = snapshot
        self.actionName = actionName
    }
}

/// スナップショット配列ベースの汎用 Undo/Redo スタック管理クラス
public final class StudioSnapshotUndoStack<Snapshot> {
    private var undoStack: [StudioUndoEntry<Snapshot>] = []
    private var redoStack: [StudioUndoEntry<Snapshot>] = []
    public let maxDepth: Int

    public var canUndo: Bool { !undoStack.isEmpty }
    public var canRedo: Bool { !redoStack.isEmpty }
    public var undoActionName: String? { undoStack.last?.actionName }
    public var redoActionName: String? { redoStack.last?.actionName }

    public init(maxDepth: Int = 50) {
        self.maxDepth = max(1, maxDepth)
    }

    public func push(
        _ snapshot: Snapshot,
        actionName: String? = nil,
        isEqual: ((Snapshot, Snapshot) -> Bool)? = nil
    ) {
        if let isEqual, let last = undoStack.last, isEqual(last.snapshot, snapshot) {
            return
        }
        undoStack.append(StudioUndoEntry(snapshot: snapshot, actionName: actionName))
        if undoStack.count > maxDepth {
            undoStack.removeFirst()
        }
        redoStack.removeAll()
    }

    public func undo(currentSnapshot: Snapshot) -> Snapshot? {
        guard let entry = undoStack.popLast() else { return nil }
        redoStack.append(StudioUndoEntry(snapshot: currentSnapshot, actionName: entry.actionName))
        if redoStack.count > maxDepth {
            redoStack.removeFirst()
        }
        return entry.snapshot
    }

    public func redo(currentSnapshot: Snapshot) -> Snapshot? {
        guard let entry = redoStack.popLast() else { return nil }
        undoStack.append(StudioUndoEntry(snapshot: currentSnapshot, actionName: entry.actionName))
        if undoStack.count > maxDepth {
            undoStack.removeFirst()
        }
        return entry.snapshot
    }

    public func clear() {
        undoStack.removeAll()
        redoStack.removeAll()
    }
}

/// macOS 標準 UndoManager 向けの相互再帰登録ヘルパー
public enum StudioUndoHelper {
    /// 相互再帰で Undo/Redo を何度でも往復できる安全な登録ヘルパー
    public static func registerValueChange<Target: AnyObject, Value>(
        undoManager: UndoManager?,
        target: Target,
        actionName: String? = nil,
        oldValue: Value,
        newValue: Value,
        apply: @escaping (Target, Value) -> Void
    ) {
        guard let um = undoManager else { return }
        um.registerUndo(withTarget: target) { t in
            apply(t, oldValue)
            registerValueChange(
                undoManager: um,
                target: t,
                actionName: actionName,
                oldValue: newValue,
                newValue: oldValue,
                apply: apply
            )
        }
        if let actionName, !um.isUndoing, !um.isRedoing {
            um.setActionName(actionName)
        }
    }
}

import type { MemoryLayersTranslations } from './types_memory_layers'

export const jaMemoryLayers: MemoryLayersTranslations = {
  activeProvider: '有効なメモリプロバイダー',
  selectedProvider: '選択中のメモリプロバイダー',
  selectedDesc: current => `まだ有効ではありません。この選択が保存されるまで、セッションは ${current} を使い続けます。`,
  builtinMemory: '組み込みメモリのみ',
  noProvider: 'なし — 組み込みメモリのみ',
  noProviderDesc:
    'Hermes は下の組み込みレイヤーのみを使用します。追加するには、設定 › メモリとコンテキストで外部プロバイダーを選択してください。',
  providerDesc: name => `${name} は組み込みレイヤーに加えて、すべてのセッションに独自の想起を追加します。`,
  providerNotReadyDesc: name =>
    `${name} は保存済みのプロバイダーですが、準備ができるまで想起は追加されません。組み込みレイヤーはどちらの場合も機能します。`,
  providerUnknownDesc: name =>
    `${name} は保存済みのプロバイダーです。準備ができているかを Hermes は読み取れませんでした。`,
  statusUnavailable: 'メモリの状態を取得できません',
  statusUnavailableDesc: 'どのメモリプロバイダーが有効か、また準備ができているかを読み取れませんでした。',
  retry: '再試行',
  status: {
    ready: '準備完了',
    needs_config: '設定が必要',
    unavailable: '利用不可',
    missing: '未インストール'
  },
  builtinLayer: '組み込みレイヤー',
  onByDefault: '既定でオン',
  on: 'オン',
  off: 'オフ',
  onlyFile: file => `${file} のみ`,
  builtinDesc:
    'MEMORY.md と USER.md は外部プロバイダーとは別の Hermes 自身のメモリです。どちらも既定でセッションに読み込まれ、設定 › メモリとコンテキストのメモリとユーザープロファイルの切り替えでそれぞれオフにできます。プロバイダーはこのレイヤーに追加されるもので、置き換えることはありません。',
  pendingMemory: {
    title: '承認待ちのメモリ変更',
    description: 'Hermes がメモリに保存しようとしている変更を、反映前に確認します。',
    loading: '承認待ちのメモリ変更を読み込み中…',
    emptyTitle: '承認待ちのメモリ変更はありません',
    emptyDescription:
      '確認待ちの変更はありません。承認がオンのとき、新しいメモリ書き込みがここに表示されます。',
    originBackground: 'バックグラウンドレビュー',
    originForeground: '提案された編集',
    originUnknown: 'メモリの変更',
    targetMemory: 'エージェントのメモリ (MEMORY.md)',
    targetUser: 'あなたのプロフィール (USER.md)',
    actionAdd: '追加',
    actionEdit: '編集',
    actionRemove: '削除',
    before: '変更前',
    after: '変更後',
    stale: '古い内容',
    unpinned: '確認できません',
    staleWhy:
      '提案後にエントリが変わったため、そのままでは適用できません。破棄してから、もう一度 Hermes に依頼してください。',
    unpinnedWhy:
      'この変更の元になったエントリが見つかりません。破棄してから、もう一度 Hermes に依頼してください。',
    approve: '承認',
    discard: '破棄',
    approveAll: 'すべて承認',
    discardAll: 'すべて破棄',
    done: '完了',
    retry: '再試行',
    approvalGateOn: '承認ゲート: オン',
    approvalGateOff: '承認ゲート: オフ',
    loadFailed: '承認待ちのメモリ変更を読み込めませんでした。',
    approveFailed: 'この変更を承認できませんでした。',
    discardFailed: 'この変更を破棄できませんでした。',
    partialFailure: count => `${count} 件の変更を適用できず、一覧に残っています。`,
    pendingRowDesc: count => `${count} 件の変更が確認待ちです。`,
    pendingRowAction: '確認',
    reviewChanges: '変更を確認'
  }
}

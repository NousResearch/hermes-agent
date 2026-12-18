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
  reviewChat: {
    title: 'このチャットを見直す',
    action: 'このチャットを見直す',
    running: '見直し中…',
    untitled: '無題のチャット',
    noChatDesc: '先にチャットを開いてください。見直しは1つのチャットだけを読み、他のチャットから記憶を再構築しません。',
    scopeDesc: title => `設定済みのレビューモデルで「${title}」だけを読みます。他のチャットは読みません。`,
    lastReview: '前回の見直し',
    readMessages: count => `このチャットの ${count} 件のメッセージを読みました`,
    pendingDesc: 'バックグラウンドで実行中です。完了するまで何も保存されません。',
    notStartedDesc: '見直しは開始されませんでした。',
    failedDesc: error => `失敗: ${error}。何も変更されていません。`,
    unknownError: 'レビューモデルがエラーを返しました',
    stoppedDesc: '新しいターンが始まったため停止しました。それ以上の変更はありません。',
    unchangedDesc: '完了: このチャットに保存すべき内容はありませんでした。記憶は変わっていません。',
    savedDesc: count =>
      `${count} 件の変更を保存しました。新しいチャットで読み込まれます。開いているチャットは開始時の記憶のままです。`,
    stagedDesc: count =>
      `${count} 件の変更が承認待ちです (/memory pending または /skills pending)。承認されるまで有効になりません。`,
    state: {
      pending: '実行中',
      not_started: '未開始',
      failed: '失敗',
      stopped: '停止',
      unchanged: '変更なし',
      saved: '保存済み',
      staged: '承認待ち'
    }
  }
}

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
  details: {
    title: '記憶された詳細',
    desc: n => `Journey に保存された ${n} 件の詳細を検索：プロフィール情報、環境メモ、日付未確認のエントリ。`,
    descEmpty: 'Hermes があなたと環境について保存した内容を検索します（Journey と同じエントリ）。',
    open: '検索',
    dialogTitle: '記憶された詳細',
    dialogDesc: 'このプロフィールのプロフィール情報（USER.md）と環境メモ（MEMORY.md）。検索はプレビューだけでなく各エントリの全文を対象にします。',
    searchPlaceholder: '記憶された詳細を検索',
    filters: {
      all: 'すべて',
      profile: 'プロフィール情報',
      environment: '環境メモ',
      unverified: '日付未確認',
    },
    loading: '記憶された詳細を読み込み中…',
    loadFailed: '記憶された詳細を読み込めませんでした。',
    retry: '再試行',
    empty: 'このプロフィールにはまだ何も保存されていません。',
    noMatches: '一致するエントリはありません。',
    clearSearch: '検索とフィルターをクリア',
    matchFurther: '本文の後半に一致：',
    sourceLabel: { profile: 'プロフィール情報', memory: '環境メモ' },
    dateUnverified: '日付未確認',
    dateUnverifiedDesc: 'この日付はメモリファイルの最終保存日時であり、Hermes がこのエントリを学習した日時ではありません。',
    dateUnknown: '日付不明',
    savedOn: date => `ファイル保存日 ${date}`,
    back: '結果に戻る',
    edit: '編集',
    cancel: 'キャンセル',
    save: '保存',
    saving: '保存中…',
    loadingEntry: 'エントリを読み込み中…',
    entryFailed: 'エントリ全体を読み込めませんでした。保存済みのプレビューを表示しています。'
  }
}

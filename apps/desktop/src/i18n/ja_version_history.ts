import type { VersionHistoryTranslations } from './types_version_history'

export const jaVersionHistory: VersionHistoryTranslations = {
  title: 'バージョン履歴',
  previewFile: 'ファイルをプレビュー',
  loading: 'バージョンを読み込み中',
  loadFailed: reason => `バージョンを読み込めませんでした: ${reason}`,
  retry: '再試行',
  emptyTitle: '保存されたバージョンはまだありません',
  emptyBody: 'Hermes はファイルを変更する前にバージョンを保存します。このファイルを含むものはまだありません。',
  disabledTitle: 'チェックポイントがオフです',
  disabledBody:
    '設定 → 安全性でチェックポイントをオンにすると、Hermes はファイルを変更する前にバージョンを保存します。',
  openSettings: 'チェックポイントの設定を開く',
  unsupportedTitle: 'ここではバージョン履歴を利用できません',
  unsupportedBody: 'この会話は古い Hermes で動作しています。更新すると、ファイルのバージョンを表示して復元できます。',
  noSessionTitle: '先に会話を開いてください',
  noSessionBody: '保存されたバージョンを見るには、同じプロジェクトフォルダーで会話を開いてください。',
  sandboxTitle: 'このフォルダーのバージョンはありません',
  sandboxBody:
    'この会話はコンテナーまたは SSH 経由で作業しています。Hermes がバージョンを保存するのは、Hermes が動作しているコンピューターのフォルダーだけです。',
  current: '現在',
  beforeEdit: 'ファイル編集の前',
  beforeCommand: command => `実行前: ${command}`,
  beforeRestore: '復元の前',
  changes: '変更点',
  changesHint: '復元による変更: 緑の行が戻り、赤の行がなくなります。',
  same: '現在のファイルと同じです。',
  unavailable: 'このバージョンはプレビューできません。',
  restore: 'このバージョンを復元',
  restoring: '復元中…',
  confirmTitle: name => `${name} を復元しますか？`,
  confirmBody: when =>
    `ファイルを ${when} のバージョンに戻します。現在の内容は置き換えられます。ほかのファイルとこの会話は変わりません。`,
  restored: when => `${when} のバージョンを復元しました。`,
  conflict:
    '比較を開いた後にファイルが変更されたため、何も復元されませんでした。比較は最新の状態になりました。確認してから、もう一度復元してください。',
  restoreFailed: reason => `ファイルは復元されませんでした。${reason}`,
  unsaved:
    'このファイルにはプレビューで未保存の編集があります。バージョンを復元する前に、保存するかキャンセルしてください。',
  saveCopy: 'コピーを保存',
  copySaved: when => `${when} のバージョンのコピーを保存しました。`,
  copyFailed: reason => `コピーは保存されませんでした。${reason}`
}

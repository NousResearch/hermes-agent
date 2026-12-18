import type { PreviewUploadTranslations } from './types_preview_uploads'

export const jaPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'アップロードするファイルを準備…',
  stagePickerTitle: 'エージェントがアップロードできるファイルを選択',
  stagedTitle: 'アップロードの準備完了',
  stagedMessage: names => `${names} — 10 分間エージェントが使用できます。アップロードごとに確認します。`,
  stageRefused: names => `準備できませんでした（読み取り不可または 25 MB 超）: ${names}`,
  consentTitle: 'このファイルをアップロードしますか？',
  consentBody: (name, size, origin) => `エージェントが ${name}（${size}）を ${origin} に送信しようとしています。`,
  consentFingerprint: hash => `フィンガープリント ${hash}`,
  consentNote: 'この内容のまま、このサイトへ、1 回だけ。ファイルが変わるかサイトが違えば再度確認します。',
  upload: 'アップロード',
  dontUpload: 'アップロードしない'
}

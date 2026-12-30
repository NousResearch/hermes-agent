import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const jaReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'エクスポート',
  tip: 'このレポートを Markdown、Word、PDF でエクスポート',
  title: 'このバージョンをエクスポート',
  snapshotNote: 'ここに表示されているテキストを、ファイルの隣のフォルダーにエクスポートします。',
  checking: 'このコンピューターでエクスポートできる形式を確認しています…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'ドキュメント環境が必要です。Hermes にセットアップを依頼してください。',
    python_docx_missing: 'python-docx がインストールされていません',
    needs_word: 'Word エクスポートが必要ですが、利用できません',
    libreoffice_missing: 'LibreOffice がインストールされていません',
    remote_workspace:
      'このファイルは SSH ワークスペースにあります。エクスポートは Hermes が動作しているコンピューターで実行されます',
    not_written: 'この形式は書き出されませんでした'
  },
  unsupported: 'このバックエンドはレポートをエクスポートできません。Hermes を更新すると利用できます。',
  preflightFailed: '利用可能な形式を確認できませんでした',
  exportAction: count => `${count} 形式をエクスポート`,
  exporting: 'エクスポート中…',
  doneTitle: 'レポートをエクスポートしました',
  doneMessage: (files, folder) => `${folder} に ${files}`,
  skipped: items => `エクスポートされなかった形式: ${items}`,
  unverified: formats => `リンクまたは引用が失われた形式: ${formats}`,
  openPdf: 'PDF を開く',
  openCopy: 'コピーを開く',
  showInFolder: 'フォルダーに表示',
  failedTitle: 'エクスポートに失敗しました'
}

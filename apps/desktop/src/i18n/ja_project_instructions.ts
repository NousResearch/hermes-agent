// The project instructions dialog's copy (ja), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const jaProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'プロジェクトの指示…',
  title: 'プロジェクトの指示',
  description:
    'このプロジェクトで新しいチャットがフォルダーごとに読み込むルールです。保存は新しいチャットに適用され、開いているチャットは開始時の指示のままです。',
  loading: '指示を読み込んでいます…',
  loadFailed: 'プロジェクトの指示を読み込めませんでした',
  conflict: 'これらのフォルダーは異なるルールを読み込みます。新しいチャットは開始したフォルダーのルールに従います。',
  primary: '新しいチャットはここで開始',
  missingFolder: 'フォルダーが見つかりません',
  noRules: '指示ファイルがありません。ここで開始するチャットにはプロジェクトのルールがありません。',
  status: {
    loaded: '読み込み済み',
    truncated: '読み込み済み（サイズ上限で切り詰め）',
    flagged: '読み込み済み（安全スキャンで警告）',
    shadowed: '未読み込み：優先度の高いファイルが使われます',
    blocked: '未読み込み：安全スキャンでブロック',
    empty: '未読み込み：空のファイル',
    unreadable: '未読み込み：読み取れません',
    skipped: '未読み込み：プロジェクト外',
    suppressed: '未読み込み：Hermes のインストールフォルダー'
  },
  tokens: count => `約 ${count.toLocaleString()} トークン`,
  fileLabel: name => `このフォルダーの ${name}`,
  editHint: 'ここにある .hermes.md は AGENTS.md、CLAUDE.md、.cursorrules より優先されます。',
  editPlaceholder: 'このフォルダーの新しいチャットが従うルール…',
  notCreated: 'まだ作成されていません。保存すると作成されます。',
  saved: '保存しました。このフォルダーの新しいチャットで使われます。',
  saveFailed: 'プロジェクトの指示を保存できませんでした',
  stale:
    '開いた後にこのファイルがディスク上で変更されたため、編集は保存されませんでした。再読み込みして現在のファイルを確認してください。',
  reload: '再読み込み',
  linked: 'このファイルはリンクです。リンク先のファイルを編集してください。',
  managed: 'このエージェントのプロジェクトの指示は管理されているため、ここでは表示も編集もできません。'
}

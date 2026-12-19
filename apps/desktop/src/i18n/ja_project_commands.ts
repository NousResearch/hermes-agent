import type { ProjectCommandsCopy } from './types_project_commands'

export const jaProjectCommands: ProjectCommandsCopy = {
  menu: 'プロジェクトのコマンド',
  heading: project => `プロジェクトのコマンド · ${project}`,
  review: 'プロジェクトのコマンドを確認…',
  reviewChanged: 'コマンドが変更されました。確認してください…',
  reviewTitle: 'プロジェクトのコマンドを確認',
  reviewIntro: file =>
    `これらのコマンドは ${file} から読み込まれています。選んだときだけ、このデバイスの新しいターミナルタブで実行されます。`,
  reviewChangedIntro: file =>
    `前回信頼した後に ${file} が変更されました。このバージョンを信頼する前に、すべてのコマンドを確認してください。`,
  trust: 'これらのコマンドを信頼する',
  folder: 'フォルダー',
  environment: '環境変数',
  platforms: 'プラットフォーム',
  allPlatforms: 'すべて',
  none: 'なし',
  neverRun: 'この worktree ではまだ実行していません',
  lastPassed: when => `前回の実行は成功 · ${when}`,
  lastFailed: (code, when) => `前回の実行は失敗（終了コード ${code}） · ${when}`,
  skipped: count => `${count} 件の項目はルールに反するため無視されました`,
  invalid: 'コマンドファイルが "commands" リストを含む有効な JSON ではありません。',
  tooLarge: 'コマンドファイルが大きすぎて読み込めません。',
  missing: label => `「${label}」はプロジェクトのコマンドファイルにもうありません。`,
  exited: (label, code) => `${label} はコード ${code} で終了しました。ターミナルメニューから再実行できます。`
}

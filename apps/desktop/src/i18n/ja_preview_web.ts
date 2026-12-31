import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The in-app browser pane's copy (`preview.web`), composed by ja.ts.
export const jaPreviewWeb: TranslationOverride<Translations['preview']['web']> = {
  embeddedPreviewHint: '埋め込みプレビューを許可しないサイトもあります。元のページをブラウザーのタブで開いてください。',
  appFailedToBoot: 'プレビューアプリの起動に失敗しました',
  serverNotFound: 'サーバーが見つかりません',
  siteSignInTitle: 'このサイトにサインイン',
  siteSignInBody:
    'このサイトがユーザー名とパスワードを求めています。この要求はサイトからのもので、Hermes からのものではありません。',
  siteSignInUser: 'ユーザー名',
  siteSignInPassword: 'パスワード',
  siteSignInRetry: 'サイトがこのユーザー名とパスワードを受け付けませんでした。もう一度お試しください。',
  siteSignInSubmit: 'サインイン',
  permissionAsk: {
    camera: 'このサイトがカメラの使用を求めています。',
    microphone: 'このサイトがマイクの使用を求めています。',
    both: 'このサイトがカメラとマイクの使用を求めています。'
  },
  permissionAllow: '許可',
  permissionBlock: 'ブロック',
  permissionLasts: '許可はこのサイトに対して、アプリを終了するまで有効です。',
  permissionSystemRefused:
    'このコンピューターは Hermes によるカメラまたはマイクの使用を許可していません。システムのプライバシー設定で許可してから、ページを再読み込みしてください。',
  captureAway: {
    camera: (site: string) => `${site} はカメラを使用できます`,
    microphone: (site: string) => `${site} はマイクを使用できます`,
    both: (site: string) => `${site} はカメラとマイクを使用できます`
  },
  captureShow: 'ページを表示',
  captureEnd: '停止',
  captureStop: {
    camera: 'このページはカメラを使用できます。クリックすると停止してページを再読み込みします。',
    microphone: 'このページはマイクを使用できます。クリックすると停止してページを再読み込みします。',
    both: 'このページはカメラとマイクを使用できます。クリックすると停止してページを再読み込みします。'
  },
  certificateTitle: 'このサイトの証明書は信頼されていません',
  certificateBody: 'このサイトの身元を保証するものがこのコンピューターにないため、ページを開きませんでした。',
  certificateLocalBody:
    'この証明書を保証するものがこのコンピューターにありません。自分のマシンやネットワーク上のサーバーではよくあることです。サーバーに心当たりがある場合だけ開いてください。アプリを終了するまで有効です。',
  certificateOpenAnyway: 'それでも開く',
  remoteLoopback:
    'このアドレスはエージェントを実行しているマシンを指しており、このマシンではありません。ブラウザペインはページをローカルで読み込むため、リモートの開発サーバーにはポート転送か到達可能なホスト名が必要です。',
  failedToLoad: 'プレビューの読み込みに失敗しました',
  tryAgain: '再試行',
  restarting: 'Hermes を再起動中...',
  askRestart: 'Hermes にサーバーの再起動を依頼',
  lookingRestart: taskId => `Hermes は再起動するプレビューサーバーを検索中です (${taskId})`,
  restartingTitle: 'プレビューサーバーを再起動中',
  restartingMessage: 'Hermes はバックグラウンドで作業中です。進捗はプレビューコンソールで確認してください。',
  startRestartFailed: message => `サーバー再起動を開始できませんでした: ${message}`,
  restartFailed: 'サーバーの再起動に失敗しました',
  hideConsole: 'プレビューコンソールを非表示',
  showConsole: 'プレビューコンソールを表示',
  hideDevTools: 'プレビュー DevTools を非表示',
  openDevTools: 'プレビュー DevTools を開く',
  zoom: 'ズーム',
  zoomIn: '拡大',
  zoomOut: '縮小',
  resetZoom: (percent: number) => `ズームをリセット (${percent}%)`,
  goBack: '戻る',
  goForward: '進む',
  reload: 'ページを再読み込み',
  address: 'アドレス',
  addressPlaceholder: '検索またはアドレスを入力',
  stopLoading: '読み込みを中止',
  searchWeb: text => `「${text}」をウェブで検索`,
  recentPages: '最近のページ',
  clearRecentPages: 'すべて消去',
  removeRecentPage: page => `${page} を削除`,
  blankPageBody: '上のアドレス欄に入力するか、Hermes にページを開くよう頼んでください。',
  finishedRestarting: message => `Hermes がプレビューサーバーの再起動を完了しました${message ? `: ${message}` : ''}`,
  failedRestarting: message => `サーバーの再起動に失敗しました: ${message}`,
  unknownError: '不明なエラー',
  restartedTitle: 'プレビューサーバーが再起動しました',
  reloadingNow: 'プレビューを再読み込み中です。',
  restartFailedTitle: 'プレビューの再起動に失敗しました',
  restartFailedMessage: 'Hermes がサーバーを再起動できませんでした。',
  stillWorking:
    'Hermes はまだ作業中ですが、再起動の結果がまだ届いていません。サーバーコマンドがフォアグラウンドで実行されている可能性があります。',
  workspaceReloading: 'ワークスペースが変更され、プレビューを再読み込み中',
  fileChanged: url => `ファイルが変更され、プレビューを再読み込み中: ${url}`,
  filesChanged: (count, url) => `${count} 件のファイルが変更され、プレビューを再読み込み中: ${url}`,
  watchFailed: message => `プレビューファイルを監視できませんでした: ${message}`,
  moduleMimeDescription:
    'モジュールスクリプトが間違った MIME タイプで提供されています。通常、静的ファイルサーバーがプロジェクトの開発サーバーの代わりに Vite/React アプリを提供していることを意味します。',
  loadFailedConsole: (code, message) => `読み込みに失敗しました${code ? ` (${code})` : ''}: ${message}`,
  unreachableDescription: 'プレビューページに到達できませんでした。',
  openTarget: url => `${url} を開く`,
  fallbackTitle: 'プレビュー',
  vaultFill: '保存済みのログインを入力',
  vaultTitle: site => `${site} の保存済みログイン`,
  vaultLoading: '保存済みのログインを読み込み中…',
  vaultEmpty: 'このサイトの保存済みログインはありません',
  vaultUnlock: name => `${name} のロックを解除`,
  vaultOpenSettings: '認証情報ボールトの設定を開く',
  vaultFilled: label => `${label} を入力しました。フォームを確認してからサインインしてください。`,
  vaultFillFailed: 'ログインを入力できませんでした',
  vaultLoadFailed: '保存済みのログインを読み込めませんでした',
  vaultPageNotReady: 'ページを読み込み中です。完了してから再試行してください。'
}

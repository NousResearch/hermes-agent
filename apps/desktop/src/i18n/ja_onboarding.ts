import type { TranslationOverrides } from './define-locale'

export const jaOnboarding: TranslationOverrides['onboarding'] = {
  headerTitle: 'Hermes Agent のセットアップをしましょう',
  headerDesc: 'チャットを始めるにはモデルプロバイダーを接続してください。ほとんどのオプションはワンクリックです。',
  preparingInstall: 'Hermes はインストールを完了中です。初回実行では通常 1 分以内に完了します。',
  starting: 'Hermes を起動中…',
  setupSlowTitle: 'セットアップにいつもより時間がかかっています。',
  setupSlowBody: 'Hermes はバックグラウンドで起動を続けています。',
  continueWithoutSetup: 'セットアップせずに続行',
  lookingUpProviders: 'プロバイダーを検索中...',
  collapse: '折りたたむ',
  otherProviders: 'その他のプロバイダー',
  haveApiKey: 'API キーをお持ちです',
  chooseLater: '後でプロバイダーを選択します',
  recommended: '推奨',
  otherProvider: {
    title: provider => `${provider} は現在使用できません`,
    message: other => `${other} は接続されたままです。チャットを続けるには、そのモデルを選択してください。`,
    chooseModel: 'モデルを選択'
  },
  connected: '接続済み',
  featuredPitch: '1 つのサブスクリプションで 300 以上の最先端モデル — Hermes を実行するための推奨方法',
  fireworksPitch: '直接モデル API — Fireworks がホストする最先端モデル',
  localModelsTitle: 'モデルをローカルで実行',
  localModelsPitch: 'アカウント不要——モデルをダウンロードしてこのマシンで実行',
  openRouterPitch: '1 つのキーで数百のモデル — 堅実なデフォルト',
  apiKeyOptions: {
    fireworks: {
      short: 'モデル API に直接接続',
      description: 'Fireworks AI がホストするモデルに直接アクセスします。'
    },
    openrouter: {
      short: '1 つのキーで多くのモデル',
      description: '1 つのキーで数百のモデルをホスト。新規インストールのデフォルトとして最適。'
    },
    openai: { short: 'GPT クラスのモデル', description: 'OpenAI モデルへの直接アクセス。' },
    gemini: { short: 'Gemini モデル', description: 'Google Gemini モデルへの直接アクセス。' },
    xai: { short: 'Grok モデル', description: 'xAI Grok モデルへの直接アクセス。' },
    local: {
      short: 'セルフホスト',
      description:
        'ローカルまたはセルフホストの OpenAI 互換エンドポイント（vLLM、llama.cpp、Ollama など）に Hermes を接続。'
    }
  },
  backToSignIn: 'サインインに戻る',
  getKey: 'キーを取得',
  replaceCurrent: '現在の値を置き換え',
  pasteApiKey: 'API キーを貼り付け',
  couldNotSave: '認証情報を保存できませんでした。',
  connecting: '接続中',
  update: '更新',
  flowSubtitles: {
    api_key: 'API キーで接続',
    pkce: 'ブラウザーを開いてサインインし、ここに戻ります',
    device_code: 'ブラウザーで確認ページを開きます — Hermes が自動接続します',
    external: 'ターミナルで一度サインインして、チャットに戻ります'
  },
  startingSignIn: provider => `${provider} のサインインを開始中...`,
  verifyingCode: provider => `${provider} でコードを確認中...`,
  connectedProvider: provider => `${provider} が接続されました`,
  connectedPicking: provider => `${provider} が接続されました。デフォルトモデルを選択中...`,
  signInFailed: 'サインインに失敗しました。再試行してください。',
  signInExpired:
    '承認待ちでタイムアウトしました。多くの場合、開いたタブのサインインページが止まっている（サーバー側の問題）ためです。そのページでサインインを完了してから再試行してください。解決しない場合は API キーまたは CLI を利用してください。',
  pickDifferentProvider: '別のプロバイダーを選択',
  signInWith: provider => `${provider} でサインイン`,
  openedBrowser: provider => `${provider} をブラウザーで開きました。`,
  authorizeThere: 'そこで Hermes を承認してください。',
  copyAuthCode: 'ブラウザが自動的に戻らない場合は、ブラウザのアドレスバーから認証コードまたはコールバック URL 全体をコピーして以下に貼り付けてください。',
  pasteAuthCode: '認証コードまたはコールバック URL を貼り付け',
  reopenAuthPage: '認証ページを再度開く',
  waitingAuthorize: '承認を待っています...',
  runOnMachine: machine => `このコンピューターではなく、${machine} で実行してください。`,
  externalPending: provider =>
    `${provider} は独自の CLI からサインインします。ターミナルでこのコマンドを実行してから、戻って「サインインしました」を選択してください:`,
  qwenOAuthDiscontinued:
    'Qwen OAuth サインインは提供終了しました。ターミナルでこのコマンドを実行し、API キーを使う Qwen プロバイダーを選んでから、戻って「サインインしました」を選択してください:',
  signedIn: 'サインインしました',
  deviceCodeOpened: provider => `${provider} をブラウザーで開きました。そこにこのコードを入力してください:`,
  reopenVerification: '確認ページを再度開く',
  copy: 'コピー',
  defaultModel: 'デフォルトモデル',
  defaultReadyDesc: 'デフォルトモデルは今すぐ、またはいつでもコンポーザーから変更できます。',
  defaultUnchangedDesc: 'デフォルトモデルは変更されていません。新しいモデルはモデルピッカーから利用できます。',
  freeTier: '無料プラン',
  pro: 'Pro',
  free: '無料',
  price: (input, output) => `${input} 入力 / ${output} 出力 per Mtok`,
  change: '変更',
  startChatting: '始める',
  docs: provider => `${provider} ドキュメント`,
  cliSignIn: {
    intro: 'ブラウザでサインインページが開きます。そこで承認すれば、残りは Hermes が行います。',
    runYourself: 'ターミナルを使う場合は、コマンドを自分で実行',
    starting: 'サインインページを開いています…',
    opened:
      'ブラウザでサインインページを開きました。そこで承認すると自動で完了します。代わりにコードが表示された場合は、下に貼り付けてください。',
    startButton: 'サインインページを開く',
    rowSubtitle: 'ブラウザでサインイン',
    codeLabel: 'サインインページのコード',
    codePlaceholder: 'コードを貼り付け',
    reopen: 'サインインページを再度開く',
    waiting: 'ブラウザでの完了を待っています…',
    accountAddedTitle: 'アカウントを追加しました',
    signedInAgainTitle: 'サインインしました',
    accountAdded: provider =>
      `${provider} のアカウントをもう 1 つ追加しました。プランの上限に達すると、Hermes は次のアカウントに切り替えます。`,
    signedInAgain: provider => `${provider} のアカウントに再度サインインしました。`,
    accountsTitle: 'アカウント',
    accountsIntro: 'Hermes は一度に 1 つのアカウントを使い、プランの上限に達すると次に切り替えます。',
    addAccount: provider => `${provider} のアカウントを追加`,
    stateActive: '使用中',
    stateReady: '待機中',
    stateSignedOut: 'サインアウト済み',
    stateRateLimited: time => `プランの上限に到達 · ${time} に再開`,
    signInAgain: '再度サインイン',
    remove: label => `${label} を削除`,
    removeDetail:
      'Hermes はこのアカウントの使用をやめ、このコンピューター上のサインイン情報を削除します。アカウント自体は変更されません。'
  }
}

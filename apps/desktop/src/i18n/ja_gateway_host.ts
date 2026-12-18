import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into ja.ts.
export const jaGatewayHost: GatewayHostTranslations = {
  unavailableTitle: 'ゲートウェイ設定は利用できません',
  unavailableDesc: 'デスクトップ IPC ブリッジはゲートウェイ設定を公開していません。',
  webappHostTitle: 'Hermes ホスト',
  webappHostDesc:
    'Webapp は常にそれを配信する Hermes ホスト上で動作します。下の保存済み接続はこのマシンの一覧で、Hermes Desktop アプリと共有されます。他のゲートウェイにはこのホスト経由で接続します。',
  webappOauthPaste: {
    title: 'サインインを完了',
    description: 'サインインのタブが読み込めないアドレスで止まった場合（このブラウザがゲートウェイのマシン上にない場合）、そのアドレスをここに貼り付けてください。',
    placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
    finish: '完了',
    failed: 'サインインを完了できませんでした'
  },
  webAccess: {
    title: 'Web アクセス',
    intro: 'スマートフォンや別のコンピューターから、Nous アカウントでサインインしてこのコンピューターの Hermes を開きます。サインインした人はこのコンピューターでコマンドを実行できます。',
    failed: 'Web アクセスを変更できませんでした',
    running: '実行中',
    stopped: '停止中',
    starting: '起動中',
    stopping: '停止処理中',
    restartNeeded: '再起動が必要',
    unavailable: '利用できません',
    notRunningDetail: '起動すると、別のデバイスから Hermes を開けます。',
    needsNous: '先に「プロバイダー」で Nous アカウントにサインインしてください。',
    runningLan: '同じネットワーク上のデバイスでこのアドレスを開いてください。',
    runningPublic: 'あなたの URL 経由で提供中です。',
    runningLocal: 'このコンピューターからのみ開けます。他のデバイスから開くには、停止してからもう一度起動してください。',
    pendingOn: '保存しました。ゲートウェイの再起動後に Web アプリが提供されます。',
    pendingOff: 'オフにしましたが、ゲートウェイは再起動するまで Web アプリを提供し続けます。',
    unavailableDetail: reason => `ゲートウェイが Web アプリを提供できませんでした: ${reason}`,
    restartBusy: '保存しました。チャットが実行中のため、ゲートウェイは再起動しませんでした。終了したら「ゲートウェイを再起動」を選んでください。',
    restartFailed: '保存しましたが、ゲートウェイを再起動できませんでした。「ゲートウェイを再起動」を選んで再試行してください。',
    restartFailedBecause: reason => `ゲートウェイを再起動できませんでした: ${reason}`,
    startTimedOut: 'ゲートウェイが 90 秒以内に Web アプリを提供しませんでした。',
    stopTimedOut: 'ゲートウェイが 90 秒以内に Web アプリの提供を停止しませんでした。',
    startStages: {
      preparing: 'Web アプリを準備しています。ビルドには数分かかることがあります。',
      building: 'Web アプリをビルドしています。数分かかることがあります。',
      registering: 'このアドレスの Nous サインインを設定しています。',
      restarting: 'Web アプリを提供するためにゲートウェイを再起動しています。'
    },
    startElapsed: time => `経過時間 ${time}`,
    start: '開始',
    stop: '停止',
    restartGateway: 'ゲートウェイを再起動',
    modeLan: 'このネットワーク',
    modeLanDetail: url => `Wi-Fi 上のデバイスで ${url} を開きます。信頼できるネットワークでのみ使用してください。`,
    lanUnencrypted: '接続は暗号化されていません。同じネットワーク上の他の人が送受信の内容を読み取れる可能性があります。',
    noLan: 'このコンピューターには、他のデバイスから到達できるネットワークアドレスがありません。',
    modePublic: '独自の URL',
    modePublicDetail: port => `Tailscale Serve やトンネルなど、すでに運用している HTTPS アドレスで、http://127.0.0.1:${port} に転送するもの。`,
    multiAccount: providers =>
      `${providers} によるサインインでは複数のアカウントが入れる場合があります。サインインした人は全員あなたとして動作し、同じチャット、メモリー、エージェント、ターミナルを使います。一人ひとりに専用のプロファイルまたは Hermes インスタンスを用意してください。`,
    multiAccountDocs: 'Hermes の所有者は一人',
    viewers: {
      title: 'サインイン中のデバイス',
      intro: 'このコンピューターの Web アプリにサインインしているデバイスです。1 台をサインアウトするとそのアクセスが終わり、開いている接続が閉じます。他のデバイス、実行中のチャット、このコンピューターの保存済み接続はそのまま続きます。',
      empty: 'まだサインインしたデバイスはありません。',
      failed: 'サインイン中のデバイスを読み込めませんでした。',
      account: (user, provider) => `${user} · ${provider} でサインイン`,
      lastContact: time => `最終接続 ${time}`,
      openConnections: count => `開いている接続 ${count} 件`,
      fullAccess: 'サインインしたアカウントとしてのフルアクセス',
      signedOut: 'サインアウト済み',
      signOut: 'サインアウト',
      sharedLimit: provider => `${provider} でサインインするデバイスは 1 つの資格情報を共有しているため、1 台だけをサインアウトすることはできません。すべてをサインアウトするにはその資格情報を変更してください。`,
      confirmTitle: device => `${device} をサインアウトしますか？`,
      confirmDescription: (device, user) => `${device}（${user}）はすぐにアクセスを失い、開いている接続が閉じます。他のデバイスと実行中のチャットは続きます。戻るには新たにサインインが必要です。`,
      revokeFailed: reason => `デバイスをサインアウトできませんでした: ${reason}`,
      revoked: device => `${device} をサインアウトしました`
    }
  },
  userDevice: {
    section: 'あなたのコンピューター',
    title: 'このコンピューターでの実行',
    description:
      '別のマシンで動くこのエージェントが、このコンピューターでコマンドの実行、ファイルの読み取りと編集、アプリの操作を行えるようにします。設定はエージェントごとです。Hermes のコマンド承認は引き続き適用されます。',
    overviewDescription: 'このコンピューターでコマンドの実行、ファイルの編集、アプリの操作',
    status: (os, shell) => `${os} · ${shell}`,
    noGitBash:
      'ここでコマンドを実行するには Git for Windows が必要です。git-scm.com からインストールし、Hermes を再起動してください。',
    computerUseOn: 'コンピューター操作を利用できます。',
    computerUseOff: 'このコンピューターにはコンピューター操作がインストールされていません。',
    failed: 'この設定を変更できませんでした',
    notAsked: '未確認: このエージェントが初めてこのコンピューターを使おうとしたときに確認します。'
  }
}

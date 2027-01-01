import type { TranslationOverrides } from './define-locale'

type SettingsOverrides = NonNullable<TranslationOverrides['settings']>

/** Japanese copy for the plugin settings surfaces: Settings ▸ Plugins pages and
 *  the Desktop plugin install flow. */
export const jaPluginSettings = {
  pluginPages: {
    blurb:
      'インストール済みプラグインが追加するオプションです。各プラグインに専用ページがあり、サブページを持つものもあります。',
    empty: '設定を持つプラグインはまだありません。',
    manage: 'プラグインを管理',
    agentSettings: 'エージェント設定',
    pageCount: (n: number) => `${n} ページ`,
    missing: 'このプラグインには設定ページがありません。無効化またはアンインストールされた可能性があります。'
  },
  plugins: {
    openFolder: 'デスクトッププラグインフォルダーを開く',
    installModal: {
      sourceHeading: 'ソースコード',
      viewRepository: 'リポジトリを表示',
      viewPluginFiles: 'プラグインのファイルを表示',
      includesHeading: 'このパッケージの内容',
      agentLabel: 'エージェントプラグイン',
      desktopLabel: 'デスクトップ UI',
      profileLabel: 'インストール先のプロファイル',
      agentTargetLocal: (profile, dir) => `${profile} バックエンドにインストールします（${dir}）`,
      agentTargetRemote: profile => `接続中の ${profile} バックエンドにインストールします`,
      desktopTarget: 'このアプリのローカル desktop-plugins フォルダーにインストールします',
      desktopTargetFromPackage: '上のパッケージからこのアプリに読み込みます。すべてのプロファイルで共通です',
      desktopOnlyNote: 'デスクトップ専用のパッケージは、バックエンドのエージェントプラグインをインストールしません。',
      desktopUnavailable: 'この環境ではデスクトッププラグインをインストールできません。',
      insecureWarning:
        'この URL は安全でないスキームまたはローカルのスキームを使っています。本番環境では https:// または git@ を使ってください。',
      install: 'インストール',
      installing: 'インストール中…',
      probing: 'リポジトリを確認中…',
      runInBackground: 'バックグラウンドで実行',
      installUncertain:
        'Hermes はインストール結果の待機を終了しましたが、プラグインのインストールはまだ進行中の可能性があります。この画面を閉じ、再インストールする前にプラグイン一覧を再スキャンしてください。',
      installFromGit: 'Git からインストール',
      reviewRepository: 'リポジトリを確認',
      repoPlaceholder: 'https://github.com/owner/repo',
      toolsConnected: n => `${n} 個のツールを接続しました`,
      skillsReady: names =>
        names.length === 1 ? `スキル ${names[0]} の準備ができました` : `${names.length} 個のスキルの準備ができました`,
      nextChat: 'ほかのツールは次のチャットで使えます',
      serverNotConnected: (server, reason) =>
        `MCP サーバー ${server} は接続されていません${reason ? `: ${reason}` : '。'}`,
      verified: '確認済み',
      unverified: '未確認',
      reviewedByNous: 'Nous がレビュー済み。',
      installsAndEnables: profile => `${profile} にインストールし、すぐに有効になります。`,
      installsOnly: profile => `${profile} にインストールします。`,
      advanced: '詳細設定',
      versionLabel: 'バージョン',
      reviewedPin: sha => (sha ? `レビュー済みのピン ${sha}` : 'レビュー済みのピン'),
      latestCommit: '最新のコミット',
      sourceMoved: sha =>
        sha
          ? `レビュー後にリポジトリが変更されました。インストールする前に新しいバージョン（コミット ${sha}）を確認してください。`
          : 'レビュー後にリポジトリが変更されました。新しいバージョンを読み込んでいます…',
      legacyBackendConfirm:
        'このバックエンドはこのアプリより古いため、レビューしたバージョンがそのままインストールされることを保証できません。その後リポジトリが変更されていれば、新しいバージョンがインストールされます。この保証を得るにはバックエンドを更新してください。',
      installAnyway: 'このままインストール',
      partialInstall: sha =>
        sha
          ? `プラグインは一部だけインストールされました。エージェント部分はコミット ${sha} でインストール済みですが、レビュー後にリポジトリが変更されたため、デスクトップ部分は続けてインストールできませんでした。「詳細」で強制再インストールをオンにすると両方を表示中のバージョンに置き換えます。キャンセルするとエージェント部分だけが残ります。`
          : 'プラグインは一部だけインストールされました。エージェント部分はインストール済みですが、レビュー後にリポジトリが変更されたため、デスクトップ部分は続けてインストールできませんでした。「詳細」で強制再インストールをオンにすると両方を表示中のバージョンに置き換えます。キャンセルするとエージェント部分だけが残ります。',
      nothingToInstall: 'このパッケージにはここでインストールするものがありません。'
    }
  }
} satisfies Pick<SettingsOverrides, 'pluginPages' | 'plugins'>

/** Japanese copy for the Capabilities ▸ Plugins tab: the page blurb and a plugin's folder access. */
export const jaPluginsTab = {
  capabilitiesTitle: 'ホストの権限',
  pinInspectionFailed: (pin, reason) => `コミット ${pin} を検査できませんでした: ${reason}`,
  pinInspectionMismatch: pin => `コミット ${pin} は未検査です。インストール前に再確認してください。`,
  pageBlurb: 'プラグインはこのアプリ、エージェント、または両方を拡張できます。それぞれに独立したスイッチがあります。',
  restartRequired: '再起動が必要',
  restartRequiredTip: 'このプラグインを有効にするには Hermes を再起動してください。',
  restartRequiredToast: (name: string) => `${name} をオンにしました。反映するには Hermes を再起動してください。`,
  restartRequiredBanner: (count: number, names: string) =>
    count === 1
      ? `${names} を反映するには Hermes の再起動が必要です。`
      : `${count} 個のプラグインを反映するには Hermes の再起動が必要です：${names}。`,
  folderAccess: {
    title: 'フォルダーへのアクセス',
    hint: (name: string) =>
      `${name} はこれらのフォルダー内のファイルを読み取り、変更できます。取り消しはすぐに反映されます。`,
    revoke: '取り消す',
    revokeLabel: (path: string) => `${path} へのアクセスを取り消す`,
    revoked: (name: string, path: string) => `${name} は ${path} を使用できなくなりました。`,
    revokeFailed: (name: string) => `${name} のフォルダーアクセスを取り消せませんでした`,
    pickerTitle: (name: string) => `${name} 用のフォルダーを選択`,
    pickerButton: 'アクセスを許可',
    refusedProtected: (name: string) =>
      `${name} はこのフォルダーを使用できません。Hermes の設定、キー、またはプラグインデータが含まれています。それらを含まないフォルダーを選択してください。`,
    loadFailed: (name: string) => `${name} と共有しているフォルダーを読み込めませんでした。`
  },
  leftoverAccess: {
    title: '保存されたアクセス権が残っています',
    message: (name: string, ids: string) =>
      `${name} を削除しましたが、次の ID のフォルダーまたはページへのアクセス権が保存されたままです: ${ids}。これを使用しているインストール済みプラグインは確認されていません。`,
    uncertain: '別のプラグインのものである可能性があります。',
    clear: 'アクセス権を消去',
    cleared: '保存されたアクセス権を消去しました。',
    clearFailed: '保存されたアクセス権を消去できませんでした'
  }
} satisfies NonNullable<NonNullable<TranslationOverrides['skills']>['plugins']>

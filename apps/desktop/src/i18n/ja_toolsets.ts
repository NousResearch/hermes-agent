import type { TranslationOverrides } from './define-locale'

export const jaToolsets: NonNullable<TranslationOverrides['settings']>['toolsets'] = {
  loadingConfig: '設定を読み込み中',
  savedTitle: '認証情報を保存しました',
  savedMessage: key => `${key} を更新しました。`,
  removedTitle: '認証情報を削除しました',
  removedMessage: key => `${key} を削除しました。`,
  failedSave: key => `${key} の保存に失敗しました`,
  failedRemove: key => `${key} の削除に失敗しました`,
  failedReveal: key => `${key} の表示に失敗しました`,
  removeConfirm: key => `.env から ${key} を削除しますか？`,
  set: '設定済み',
  notSet: '未設定',
  selectedTitle: 'プロバイダーを選択しました',
  selectedMessage: provider => `${provider} が有効になりました。`,
  failedSelect: provider => `${provider} の選択に失敗しました`,
  failedLoad: 'ツール設定の読み込みに失敗しました',
  noProviderOptions:
    'このツールセットにはプロバイダーのオプションがありません。有効にすれば現在の設定で動作します。',
  noProviders: '現在このツールセットに利用可能なプロバイダーがありません。',
  ready: '準備完了',
  needsSignIn: 'サインインが必要',
  needsSetup: 'セットアップが必要',
  activeBackend: '使用中',
  activeBackendHint: 'これが現在アクティブなバックエンドです',
  browserAxesHint:
    'Browser Use はブラウザーのドライバーを選択します。プロバイダーはブラウザーの実行場所を決めます。両方を同時に有効にできます。',
  useBackend: 'このバックエンドを使う',
  nousIncluded: 'Nous サブスクリプションに含まれています。有効にするには Nous Portal にサインインしてください。',
  nousAuthNeededTitle: 'Nous Portal にサインイン',
  nousAuthNeededMessage: provider =>
    `${provider} は保存されましたが、Nous Portal にサインインするまで有効になりません。`,
  nousAuthSignIn: 'サインイン',
  nousAuthDoneTitle: 'Nous Portal に接続しました',
  nousAuthDoneMessage: 'サブスクリプションのバックエンドが有効になりました。',
  nousAuthFailed: 'Nous Portal のサインインが完了しませんでした',
  oauthAuthDoneTitle: provider => `${provider} に接続しました`,
  oauthAuthDoneMessage: 'サインインが完了しました。このバックエンドを使用できます。',
  oauthAuthFailed: provider => `${provider} のサインインが完了しませんでした`,
  noApiKeyRequired: 'API キーは不要です。',
  postSetupHint: step =>
    `このバックエンドは一度だけインストールが必要です (${step})。このマシン上で実行され、数分かかる場合があります。`,
  postSetupInstalledHint: 'インストール済みです。問題がある場合のみセットアップを再実行してください。',
  postSetupRun: 'セットアップを実行',
  postSetupRerun: 'セットアップを再実行',
  postSetupInstalled: 'インストール済み',
  postSetupRunning: 'インストール中…',
  postSetupStarting: '開始中…',
  postSetupCompleteTitle: 'セットアップ完了',
  postSetupCompleteMessage: step => `${step} をインストールしました。`,
  postSetupErrorTitle: 'セットアップはエラーで終了しました',
  postSetupErrorMessage: step => `${step} のログを確認してください。`,
  postSetupFailed: step => `${step} のセットアップの実行に失敗しました`,
  webSearchActive: backend => `検索: ${backend}`,
  webExtractActive: backend => `抽出: ${backend}`,
  webCapabilityUnset: '未設定',
  webUseForSearch: '検索に使用',
  webUseForExtract: '抽出に使用',
  webUsedForSearch: '検索バックエンド',
  webUsedForExtract: '抽出バックエンド',
  webCapabilitySelectedMessage: (provider, capability) =>
    `${provider} がウェブ${capability === 'search' ? '検索' : '抽出'}を担当します。`,
  failedSelectCapability: provider => `${provider} の設定に失敗しました`,
  terminalBackend: {
    sectionTitle: '実行バックエンド',
    loading: '実行バックエンドを確認中…',
    failedLoad: 'ターミナルバックエンドの読み込みに失敗しました',
    ready: '準備完了',
    needsSetup: 'セットアップが必要',
    unavailable: '利用不可',
    inUse: '使用中',
    selectedTitle: 'バックエンドを選択しました',
    selectedMessage: backend => `ターミナルコマンドは ${backend} で実行されます。新しいセッションに適用されます。`,
    failedSelect: backend => `${backend} の選択に失敗しました`,
    needsSetupHint: 'このバックエンドは選択されていますが、セットアップが完了するまでコマンドは失敗します。',
    needsSetupConfirmTitle: backend => `それでも ${backend} を選択しますか？`,
    needsSetupConfirmDescription: detail =>
      `${detail} この変更後に開始されるセッションは、セットアップが完了するまでターミナルとファイルツールを使用できません。`,
    needsSetupConfirmDescriptionGeneric:
      'このバックエンドはまだセットアップされていません。この変更後に開始されるセッションは、セットアップが完了するまでターミナルとファイルツールを使用できません。',
    needsSetupConfirmAction: 'それでも選択する'
  },
  browserRealProfile: {
    unavailable:
      '使用できません。Hermes を実行しているマシンに既定ブラウザとして Chrome、Edge、Brave、Chromium のいずれも設定されていないため、コピーするプロファイルがありません。クラウドエージェントには常にありません。',
    unavailableNoProfile:
      'まだ使用できません。Hermes を実行しているマシンの既定ブラウザが一度も起動されていないため、コピーするプロファイルがありません。一度起動してプロファイルを作成してから、もう一度お試しください。',
    label: '実際のブラウザプロファイルを使用',
    description:
      'ブラウザのログイン情報と Cookie を管理されたスナップショットにコピーし、エージェントはそれを使ってブラウジングします。アプリ内ブラウザにもそれでログインします。実際のプロファイルが直接開かれることはありません。新しいセッションに適用されます。',
    enabledTitle: '実プロファイルブラウジング：オン',
    enabledMessage: '新しいセッションはブラウザプロファイルのスナップショットでブラウジングします。',
    disabledTitle: '実プロファイルブラウジング：オフ',
    disabledMessage:
      'プロファイルのスナップショットは削除され、アプリ内ブラウザもそのログインから外れます。新しいセッションはクリーンなブラウザを使用します。',
    failedSave: '実プロファイル設定を保存できませんでした',
    reimportSignins: 'ログイン情報を再インポート',
    importingSignins: 'ログイン情報をインポート中…',
    signinsImportedTitle: 'アプリ内ブラウザのログイン',
    signinsImported: count => `ブラウザプロファイルの Cookie ${count} 件でアプリ内ブラウザにログインしました。`,
    signinsRemote:
      'このバックエンドは別のマシンで動作しているため、そのブラウザプロファイルはアプリ内ブラウザにインポートされません。',
    signinsFailed: 'アプリ内ブラウザにログイン情報をインポートできませんでした',
    picker: {
      browserLabel: 'ブラウザ',
      browserDescription: 'エージェントがログイン情報を使用する、インストール済みのブラウザ。',
      profileLabel: 'ブラウザプロファイル',
      profileDescription: 'そのブラウザ内のプロファイル。Cookie によって、エージェントがどのアカウントでログインするかが決まります。',
      systemDefault: 'システムの既定',
      systemDefaultNamed: (browser: string) => `システムの既定（${browser}）`,
      lastUsed: '最後に使用',
      lastUsedNamed: (profile: string) => `最後に使用（${profile}）`,
      notInstalled: '未インストール',
      noProfile: '未起動',
      noAccess: 'アクセス権なし',
      noAccessHelp: (browser: string) =>
        `Hermes は ${browser} のファイルを読み取れません。アクセス権を修正するか、別のブラウザを選択してください。`,
      failedLoad: 'このマシンのブラウザを一覧表示できませんでした',
      browsingAs: (target: string) => `${target} としてブラウジング`
    },
    prompt: {
      title: 'サイトにログインしたまま利用',
      body: 'Hermes がブラウザプロファイルのスナップショットでブラウジングできるようにすると、エージェントでもアプリ内ブラウザでも、サイトはログイン済みの状態で開きます。',
      bulletSnapshot: 'Cookie とログイン情報は管理されたスナップショットにコピーされます。',
      bulletLiveProfile: '実際のブラウザプロファイルが直接開かれることはありません。',
      bulletLocal: 'データがこのコンピュータの外に出ることはありません。',
      bulletTarget: (target: string) => `${target} を使用します。設定でいつでも変更できます。`,
      dontShowAgain: '今後表示しない',
      notNow: '今はしない',
      enable: 'プロファイルを使用'
    }
  }
}

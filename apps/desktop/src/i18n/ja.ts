// health: allow FILE_LINES -- locale data: translated copy for the usage-window plan UI (allowance gauges, multiplier/Free chips, the limit card), one key per string
import { defineFieldCopy } from '@/app/settings/field-copy'

import { defineLocale, type TranslationOverrides } from './define-locale'
import { introJa } from './intro-ja'
import { jaApproval } from './ja_approval'
import { jaBoot } from './ja_boot'
import { jaCatalog, jaSkillDeepLink } from './ja_catalog'
import { jaClarify } from './ja_clarify'
import { jaConnectors } from './ja_connectors'
import { jaCronControl } from './ja_cron_control'
import { jaDesktopHalf } from './ja_desktop_half'
import { jaErrorCard } from './ja_error_card'
import { jaErrorCodes } from './ja_error_codes'
import { jaFirstRun } from './ja_first_run'
import { jaGatewayHost } from './ja_gateway_host'
import { jaInbox } from './ja_inbox'
import { jaLocalModels } from './ja_local_models'
import { jaMemoryLayers } from './ja_memory_layers'
import { jaModelMenu } from './ja_model_menu'
import { jaModelSettings } from './ja_model_settings'
import { jaNotices } from './ja_notices'
import { jaNotifications } from './ja_notifications'
import { jaOnboarding } from './ja_onboarding'
import { jaPersonalities } from './ja_personalities'
import { jaPluginPreviewAccess } from './ja_plugin_preview_access'
import { jaPluginUpdateAll } from './ja_plugin_update_all'
import { jaPluginSettings, jaPluginsTab } from './ja_plugins'
import { jaPreviewWeb } from './ja_preview_web'
import { jaProjects } from './ja_projects'
import { jaPromptCache } from './ja_prompt_cache'
import { jaReportExport } from './ja_report_export'
import { jaReviewContext } from './ja_review_context'
import { jaSharedMetrics } from './ja_shared_metrics'
import { jaThemePicker } from './ja_theme_picker'
import { jaUpdateChannel } from './ja_update_channel'
import { jaUpdateWait } from './ja_update_wait'
import { jaVersionHistory } from './ja_version_history'
import { portalComposerCopy } from './portal-composer-copy'
import { simplifiedAgentsCopy } from './simplified-agents'

export const jaOverrides = {
  githubPrLink: {
    stateMerged: 'マージ済み',
    stateOpen: 'オープン',
    stateDraft: 'ドラフト',
    stateClosed: 'クローズ',
    branch: 'ブランチ',
    privateRepo: 'プライベートリポジトリ'
  },
  linearIssueLink: {
    stateTriage: 'トリアージ',
    stateBacklog: 'バックログ',
    stateUnstarted: '未着手',
    stateStarted: '進行中',
    stateCompleted: '完了',
    stateCanceled: 'キャンセル',
    priorityUrgent: '緊急',
    priorityHigh: '高',
    priorityMedium: '中',
    priorityLow: '低',
    priority: '優先度',
    assignee: '担当者',
    labels: 'ラベル'
  },
  simplifiedAgents: simplifiedAgentsCopy['ja'],
  keybinds: {
    categories: {
      editor: 'ファイルエディター（固定キー）'
    },
    actions: {
      'browser.reload': 'ブラウザーのページ: 再読み込み',
      'browser.hardReload': 'ブラウザーのページ: キャッシュを使わず再読み込み',
      'browser.address': 'ブラウザーのページ: アドレス欄へ移動',
      'browser.print': 'ブラウザーのページ: PDF に印刷',
      'editor.save': 'ファイルを保存',
      'editor.comment': '行のコメントを切り替え',
      'editor.indent': 'インデントを増やす',
      'editor.outdent': 'インデントを減らす',
      'editor.moveLine': '行を上 / 下へ移動',
      'editor.deleteLine': '行を削除',
      'editor.undo': '元に戻す',
      'editor.redo': 'やり直す',
      'editor.cancel': '編集をキャンセル',
      'agents.new': '新しいプロファイル（プロファイルページ）',
      'nav.back': '戻る',
      'nav.forward': '進む',
      'view.editPreview': 'プレビュー中のファイルを編集',
      'composer.voice': '音声会話を開始 / 停止',
      'composer.dictate': '音声入力を開始 / 停止'
    }
  },
  gatewayGroupOpen: {
    opening: 'グループチャットを開いています…',
    lookupFailed: 'ゲートウェイでこのグループを検索できませんでした。もう一度お試しください。',
    missing: 'このグループチャットはもう存在しません。'
  },
  catalog: jaCatalog,
  connectors: jaConnectors.connectors,
  externalOpenFailed: {
    title: 'このリンクを開けませんでした',
    message: 'このアドレスを開くブラウザが登録されていません。リンクをコピーして手動で開いてください。',
    copyUrl: 'リンクをコピー',
    close: '閉じる'
  },
  sharedMetrics: jaSharedMetrics,
  inbox: jaInbox,
  firstRun: jaFirstRun,
  intro: introJa,
  sessionImport: jaConnectors.sessionImport,
  common: {
    apply: '適用',
    back: '戻る',
    save: '保存',
    saving: '保存中…',
    cancel: 'キャンセル',
    change: '変更',
    choose: '選択',
    clear: 'クリア',
    close: '閉じる',
    collapse: '折りたたむ',
    confirm: '確認',
    connect: '接続',
    connecting: '接続中',
    continue: '続ける',
    bots: 'ボット',
    copied: 'コピーしました',
    copy: 'コピー',
    copyFailed: 'コピーに失敗しました',
    delete: '削除',
    docs: 'ドキュメント',
    done: '完了',
    error: 'エラー',
    expand: '展開',
    failed: '失敗',
    formatJson: 'JSON を整形',
    free: '無料',
    loading: '読み込み中…',
    notSet: '未設定',
    refresh: '更新',
    remove: '削除',
    replace: '置き換え',
    retry: '再試行',
    run: '実行',
    send: '送信',
    set: '設定',
    skip: 'スキップ',
    suggestions: '候補',
    update: '更新',
    tryHint: term => `「${term}」を試す`,
    on: 'オン',
    off: 'オフ'
  },

  chatAgentChip: {
    hideAgentName: 'エージェント名を隠す',
    showAgentName: 'エージェント名を表示'
  },

  fileMenu: {
    revealFinder: 'Finder で表示',
    revealExplorer: 'エクスプローラーで表示',
    revealFileManager: '格納フォルダーを開く',
    revealInSidebar: 'ファイルツリーで表示',
    copyPath: 'パスをコピー',
    copyRelativePath: '相対パスをコピー',
    download: 'ダウンロード',
    downloadSaved: '保存しました',
    downloadFailed: 'ダウンロードに失敗しました',
    rename: '名前を変更…',
    delete: '削除',
    renameTitle: '名前を変更',
    renameLabel: '新しい名前',
    deleteTitle: name => `${name} を削除しますか？`,
    deleteBody: 'ゴミ箱に移動します。そこから復元できます。',
    pathCopied: 'パスをコピーしました',
    revealMissing: 'そのフォルダーはこのコンピューターにありません'
  },

  boot: jaBoot.boot,

  notifications: {
    region: '通知',
    providerAuth: {
      signInExpired: provider => `${provider} のサインインの有効期限が切れました。もう一度サインインしてください。`
    },
    hide: '非表示',
    show: '表示',
    more: count => `他 ${count} 件の通知`,
    clearAll: 'すべてクリア',
    dismiss: '通知を閉じる',
    details: '詳細',
    copyDetail: '詳細をコピー',
    copyDetailFailed: '通知の詳細をコピーできませんでした',
    backendOutOfDateTitle: 'バックエンドが古いです',
    backendOutOfDateMessage:
      'Hermes バックエンドがこのデスクトップビルドより古く、正常に動作しない場合があります。更新して揃えてください。',
    desktopOutOfDateTitle: 'アプリが古いです',
    desktopOutOfDateMessage:
      'この Hermes アプリは接続先のバックエンドより古く、正常に動作しない場合があります。アプリを更新して揃えてください。',
    updateDesktopApp: 'アプリを更新',
    installMethodUnsupportedTitle: 'サポート対象外のインストール方法',
    updateHermes: 'Hermes を更新',
    updateReadyTitle: '更新の準備ができました',
    updateReadyMessage: count => `${count} 件の新しい変更が利用可能です。`,
    updateReadyMessageUnknown: '新しい更新が利用可能です。',
    seeWhatsNew: '新機能を見る',
    mcp: {
      needsAuthTitle: 'MCP サーバーの再認証が必要です',
      needsAuthMessage: name => `${name} MCP の再認証が必要です。`,
      errorTitle: 'MCP サーバーに接続できません',
      errorMessage: name => `${name} MCP のヘルスチェックに失敗しました。`,
      signIn: 'サインイン',
      view: '表示',
      disable: '無効化',
      disabledMessage: name => `${name} MCP を無効にしました。機能 → MCP からいつでも再有効化できます。`,
      disableFailed: name => `${name} MCP を無効にできませんでした。`
    },
    configIssues: {
      title: 'config.yaml に問題があります',
      message: (count: number) =>
        `config.yaml に ${count} 件の問題が見つかりました。修正するまで該当の設定は無視される場合があります。`
    },
    errors: {
      elevenLabsNeedsKey: 'ElevenLabs STT には ELEVENLABS_API_KEY が必要です。',
      noSttProvider: 'このエージェントで使える音声認識プロバイダーがありません。設定 → 音声 で選んでください。',
      elevenLabsRejectedKey: 'ElevenLabs が API キーを拒否しました (401)。',
      diskFull: 'ディスク容量不足です — 空きを作ってからもう一度お試しください。',
      gatewayAuthFailed: 'ゲートウェイ認証に失敗しました — API_SERVER_KEY を確認してください。',
      methodNotAllowed:
        'デスクトップバックエンドがそのリクエストを拒否しました (405 Method Not Allowed)。Hermes Desktop を再起動してください。',
      microphonePermission: 'マイクのアクセス許可が拒否されました。',
      tooLarge: 'エラーメッセージが大きすぎるため表示できません。',
      errorPage: (status: null | number) =>
        status === null
          ? 'サーバーがエラーを返しました。もう一度お試しください。'
          : `サーバーがエラーを返しました (${status})。もう一度お試しください。`,
      openaiRejectedApiKey: 'OpenAI が API キーを拒否しました。',
      openaiTtsNeedsKey: 'OpenAI TTS には VOICE_TOOLS_OPENAI_KEY または OPENAI_API_KEY が必要です。',
      codeSkewRestartRequired:
        'アップデート後、このバックエンドは古いコードのままです。再起動して新しいコードを読み込んでください。',
      gatewayNoReply:
        'Hermes の応答に時間がかかっています。混み合っている可能性があります。少し待ってから再度お試しください。',
      gatewayDisconnected: 'Hermes との接続が切れました。自動的に再接続します。少し待ってから再度お試しください。',
      gatewayConnectionChanged: '処理中に Hermes が再接続しました。再度お試しください。',
      gatewayNotConnected: 'Hermes はまだ接続されていません。少し待ってから再度お試しください。',
      gatewayUnreachable: 'Hermes に接続できません。起動していることを確認してから再度お試しください。',
      gatewayRestarting: 'Hermes を再起動しています。少し待ってから再度お試しください。'
    },
    voice: {
      configureSpeechToText: '音声モードを使用するには音声認識を設定してください。',
      couldNotStartSession: '音声セッションを開始できませんでした',
      autoFallback: (engine, vendor, next) =>
        `${engine} はお使いの ${vendor} アカウントで開始できなかったため、この通話では自動で${next}を使います。`,
      authFallbackQuota: (engine, account, vendor) =>
        `${account} の音声枠を使い切ったため、この ${engine} 通話は ${vendor} API キーで行います（分単位で課金）。`,
      authFallbackRefused: (engine, account, vendor) =>
        `${account} プランで ${engine} が拒否されたため、この通話は ${vendor} API キーで行います（分単位で課金）。`,
      authFallbackToNous: (engine, account, vendor, fromKey) =>
        fromKey
          ? `${vendor} API キーではこの ${engine} 通話を受けられなかったため、Nous クレジットで通話します（秒単位で課金）。`
          : `${account} プランではこの ${engine} 通話を受けられなかったため、Nous クレジットで通話します（秒単位で課金）。`,
      subscriptionRefused: (engine, account, vendor, hasKey) =>
        hasKey
          ? `${account} プランで ${engine} を開始できませんでした。音声枠を使い切ったか、プランに音声が含まれていません。続けるには ${engine} を ${vendor} API キーに切り替えてください。`
          : `${account} プランで ${engine} を開始できませんでした。音声枠を使い切ったか、プランに音声が含まれていません。続けるには ${vendor} API キーを追加してください。`,
      useApiKey: vendor => `${vendor} API キーを使う`,
      microphoneAccessDenied: 'マイクへのアクセスが拒否されました。',
      microphoneConstraintsUnsupported: 'このデバイスはマイクの制約をサポートしていません。',
      microphoneFailed: 'マイクが失敗しました',
      microphoneInUse: 'マイクは他のアプリで使用中です。',
      microphoneNeedsHttps:
        'マイクには安全な接続が必要です。使うには、Webapp を HTTPS か 127.0.0.1 への SSH トンネル経由で開いてください。',
      microphonePermissionDenied: 'マイクのアクセス許可が拒否されました。',
      microphoneBlockedByWindows:
        'Windows がマイクをブロックしています。Windows の設定 > プライバシーとセキュリティ > マイクで Hermes Agent(またはデスクトップ アプリ)をオンにして、もう一度お試しください。',
      microphoneStartFailed: 'マイクの録音を開始できませんでした。',
      microphoneUnsupported: 'このランタイムはマイク録音をサポートしていません。',
      noMicrophone: 'マイクが見つかりませんでした。',
      chosenMicrophoneMissing: name => `「${name}」が接続されていません。既定のマイクを使用します。`,
      noSpeechDetected: '音声が検出されませんでした',
      playbackFailed: '音声再生に失敗しました',
      ackCode: '対応中です。',
      ackDefault: '少々お待ちください。',
      ackSteer: '了解です、追加します。',
      ackWeb: '今確認します。',
      promptApproval: what =>
        `Hermesが次を実行しようとしています: ${what}。進めてよいですか？「はい」か「いいえ」で答えてください。`,
      promptChoices: list => `選択肢: ${list}。`,
      promptNotChosen: 'まだ何も選んでいません。',
      fullAnswerInChat: '詳しい回答はチャットにあります。',
      progressCode: 'まだ作業中です。細かいところを確認しています。',
      progressCodeLater: 'まだ作業中です。全体をまとめています。',
      progressDefault: 'まだ作業中です。',
      progressDefaultLater: 'まだ作業中です。もう少しかかります。',
      progressRead: 'まだ調べています。詳しい内容を読んでいます。',
      progressReadLater: 'まだ読んでいます。要点をまとめています。',
      progressSearch: 'まだ調べています。情報源を確認しています。',
      progressSearchLater: 'まだ調べています。見つけたものを比べています。',
      speechFailed: p =>
        `返答を読み上げられません: ${p} でエラーが発生しました。返答はチャットに残ります。設定 > 音声 を確認してください。`,
      speechKeyRejected: p => `返答を読み上げられません: ${p} がキーを拒否しました。設定 > 音声 で修正してください。`,
      speechProviderUnknown: '音声プロバイダー',
      speechUnavailable:
        '返答を読み上げられません: このエージェントには音声が設定されていません。返答はチャットに残ります。',
      recordingFailed: '音声録音に失敗しました',
      sayStopToEnd: phrase => `「${phrase}」と言うと音声チャットを終了できます。`,
      transcriptionFailed: '音声文字起こしに失敗しました',
      transcriptionUnavailable: '音声文字起こしはまだ利用できません。',
      tryRecordingAgain: 'もう一度録音してください。',
      unavailable: '音声は利用できません',
      liveEnded: 'ライブ音声セッションが終了しました',
      liveEndedConnectionLost: 'ライブ音声セッションの接続が切れました。',
      liveEndedClosed: 'ライブ音声セッションはサービス側で終了されました。',
      liveEndedSessionLimit: 'ライブ音声通話がサービスの 10 分間の上限に達しました。',
      liveCallAgain: 'もう一度かける',
      liveError: 'ライブ音声',
      liveDelegationFailed: 'リクエストを Hermes に渡せませんでした',
      liveUnavailable: reason => `ライブ音声チャットは利用できません: ${reason}。代わりに音声認識を使います。`
    },
    native: {
      approvalTitle: '承認が必要です',
      approvalTitleNamed: session => `承認が必要です — ${session}`,
      approveAction: '承認',
      rejectAction: '拒否',
      accessTitle: 'フォルダーアクセスが必要です',
      accessTitleNamed: session => `フォルダーアクセスが必要です — ${session}`,
      accessReadBody: folder => `読み取り専用: ${folder}`,
      accessReadWriteBody: folder => `読み取り/書き込み: ${folder}`,
      networkTitle: 'サイトへのアクセスが必要です',
      networkTitleNamed: session => `サイトへのアクセスが必要です — ${session}`,
      scheduleTitle: 'Hermes がジョブをスケジュールしようとしています',
      scheduleTitleNamed: session => `Hermes がジョブをスケジュールしようとしています — ${session}`,
      scheduleEditTitle: 'Hermes がスケジュール済みジョブを変更しようとしています',
      scheduleEditTitleNamed: session => `Hermes がスケジュール済みジョブを変更しようとしています — ${session}`,
      spendTitle: 'Hermes が有料動画を開始しようとしています',
      spendTitleNamed: session => `Hermes が有料動画を開始しようとしています — ${session}`,
      allowAction: '許可',
      denyAction: '拒否',
      inputTitle: '入力が必要です',
      inputTitleNamed: session => `入力が必要です — ${session}`,
      inputBody: 'Hermes が応答を待っています。',
      turnDoneTitle: 'Hermes が完了しました',
      turnDoneBody: 'メッセージが完了しました。',
      turnErrorTitle: 'ターンが失敗しました',
      backgroundDoneTitle: 'バックグラウンドタスクが完了しました',
      backgroundFailedTitle: 'バックグラウンドタスクが失敗しました',
      creditsTitle: 'クレジット'
    }
  },

  ...jaNotices,

  sendDiagnostics: {
    title: 'Nous に診断情報を送信',
    privacyNotice:
      'デバッグバンドルを Nous 内部ストレージにアップロードします（公開ペーストではありません）。システム情報（OS、バージョン、プロバイダー、設定済み API キーの種類 — キー自体は含まれません）と、エージェント/ゲートウェイ/デスクトップの完全なログ（各最大 512 KB。会話内容、ツール出力、ファイルパスを含む可能性が高い）が含まれます。シークレットはアップロード前にマスクされます。閲覧できるのは Nous スタッフと許可された Discord モデレーターのみで、14 日後に自動削除されます。',
    upload: 'アップロード',
    uploading: 'アップロード中…',
    cancel: 'キャンセル',
    close: '閉じる',
    copyLink: 'リンクをコピー',
    uploadIdFallback: id => `表示リンクが返されませんでした — サポートにアップロード ID ${id} をお伝えください`,
    doneTitle: '診断情報を送信しました',
    doneDescription:
      'バンドルは非公開でアップロードされました。サポートスレッドで以下のリンクを共有すると、チームがログを確認できます。',
    failedTitle: 'アップロードに失敗しました',
    failedHint:
      'ターミナルから `hermes debug share --nous` を実行するか、`hermes debug share --local` でアップロードせずにレポートを表示することもできます。',
    handoffLead: '続きは次の場所で:',
    links: {
      github: 'GitHub Issues',
      portal: 'Nous Portal サポート',
      discord: 'Discord'
    }
  },

  titlebar: {
    hideSidebar: 'サイドバーを非表示',
    showSidebar: 'サイドバーを表示',
    search: '検索',
    searchTitle: 'セッション、ビュー、アクションを検索',
    swapSidebarSides: 'サイドバーの向きを切り替え',
    hideRightSidebar: '右サイドバーを非表示',
    showRightSidebar: '右サイドバーを表示',
    unreadSessions: count => (count === 1 ? '未読セッション 1 件' : `未読セッション ${count} 件`),
    muteHaptics: '触覚フィードバックをオフ',
    unmuteHaptics: '触覚フィードバックをオン',
    openSettings: '設定を開く',
    openStarmap: 'メモリグラフを開く',
    resetHudLayout: 'HUD のサイズと位置をリセット'
  },

  language: {
    label: '言語',
    description: 'デスクトップインターフェイスの言語を選択します。',
    saving: '言語を保存中…',
    saveError: '言語の更新に失敗しました',
    switchTo: '言語を切り替え',
    searchPlaceholder: '言語を検索…',
    noResults: '言語が見つかりません'
  },

  settings: {
    connections: {
      updateAllConfirmTitle: 'すべての場所で Hermes を更新しますか？',
      updateAllConfirmDesc: 'これらすべてで Hermes が更新・再起動されます。実行中のターンは復帰するまで停止します。',
      updateSkippedRunningWork: 'まだ更新されていません: ここで作業が実行中です',
      updateSkippedTargetChanged: '更新されていません: 確認したアドレスとは別のアドレスを指しています',
      updateUpToDate: '最新',
      updateAvailableShort: 'アップデートあり',
      updateAllNothing: 'すべてのインスタンスが最新です。',
      updateAllUnknown: '確認できないため、そのままにします'
    },
    memoryLayers: jaMemoryLayers,
    personalities: jaPersonalities,
    // Window plans (Nous subscription with included usage). Other billing strings: overlay-gaps.json.
    billing: {
      keepGoingOnCredits: {
        title: 'クレジットで続行',
        description: '含まれる利用量を使い切ったらクレジットを使います。オフ: Hermes はリセットを待ちます。',
        approveInBrowser: '変更するにはブラウザでリモート支出を承認してください。承認するとすぐに適用されます。',
        openAgain: 'もう一度開く',
        cancel: 'キャンセル',
        approvedRetry: 'リモート支出は承認されましたが、変更を保存できませんでした。',
        tryAgain: '再試行'
      },
      state: {
        usage: {
          window: {
            today: '今日',
            week: '今週',
            month: '今月',
            topTier: '大型モデル（月間）',
            barLabel: title => `${title}の含まれる利用量の使用率`,
            captionPaused: '一時停止中: サブスクリプションの支払いに失敗しました',
            captionPausedOther: '一時停止中: ポータルの請求をご確認ください',
            captionTopTierUsedUp: '月間の枠を使い切りました。残りはクレジットで支払われます',
            captionTopTierUsedUpKeepGoingOff: '月間の枠を使い切りました。他の含まれるモデルは引き続き使えます',
            captionResetsIn: duration => `${duration}後にリセット`,
            captionIncluded: '含まれる利用量',
            valueUsed: percent => `${percent} 使用`
          }
        }
      }
    },
    uninstallSection: {
      dangerZone: '危険ゾーン',
      checkingInstalled: 'インストール内容を確認中…',
      uninstallHermes: 'Hermes をアンインストール',
      chooseHowMuch:
        '削除する範囲を選択してください。完了するためにアプリが閉じます。インストーラーを開き直せばいつでも戻れます。',
      confirmUninstall: 'アンインストールの確認',
      confirmBody: what => `${what} が削除されます。この操作は取り消せません。`,
      appLabel: 'アプリ：',
      couldNotStart: 'アンインストールを開始できませんでした。',
      uninstalling: 'アンインストール中…',
      yesUninstall: 'はい、アンインストール',
      options: {
        gui: {
          title: 'Chat GUI のみアンインストール',
          description: 'このデスクトップアプリを削除します。Hermes エージェント、設定、チャットはすべて残ります。',
          consequence: 'デスクトップ Chat GUI（このアプリとそのデータ）'
        },
        lite: {
          title: 'GUI とエージェントをアンインストール、データは保持',
          description:
            'アプリと Hermes エージェントを削除しますが、将来の再インストールに備えて設定・チャット・シークレットは保持します。',
          consequence: 'Chat GUI と Hermes エージェント（設定・チャット・シークレットは保持）'
        },
        full: {
          title: 'すべてアンインストール',
          description:
            'アプリ、エージェント、すべてのユーザーデータ（設定、チャット、定期ジョブ、シークレット、ログ）を削除します。',
          consequence: 'すべて——Chat GUI、Hermes エージェント、およびすべての設定・チャット・シークレット・ログ'
        }
      }
    },
    subpages: {
      appearanceTheme: 'テーマ',
      appearanceTypography: 'フォントと表示倍率',
      appearanceWindowLayout: 'ウィンドウとレイアウト',
      appearanceChatDisplay: 'チャット表示',
      appearancePet: 'ペット',
      appearanceGeneral: '一般',
      modelMain: 'メインモデル',
      modelAuxiliary: '補助モデル',
      modelMoa: 'エージェントの協調',
      modelFallbacks: '代替モデル',
      chatBehavior: '動作',
      chatAttachments: '添付ファイル',
      workspaceProjects: 'プロジェクトと検出',
      workspaceShell: 'シェル環境',
      workspaceFiles: 'ファイルと実行',
      safetyApprovals: '承認',
      safetyPrivacy: 'プライバシーとネットワーク',
      safetyCheckpoints: 'チェックポイント',
      browserProfile: 'ブラウザープロファイル',
      browserNetwork: 'ローカル・プライベート URL',
      memoryPersistent: '永続メモリ',
      memoryContext: 'コンテキストと圧縮',
      voiceConversation: '音声会話',
      voiceTranscription: '音声認識',
      voiceSpeech: '音声合成',
      advancedRuntime: 'エージェントの制限',
      advancedTools: 'ツールへのアクセス',
      advancedTerminal: 'ターミナルのバックエンド',
      advancedOutput: '出力の制限',
      advancedDelegation: 'サブエージェント',
      advancedDesktop: 'デスクトップと起動',
      gatewayConnection: 'プライマリゲートウェイ',
      gatewayDevices: '保存済みの接続',
      gatewayManagedUpdates: 'リモート更新',
      gatewayManagedUpdatesUnavailable: 'リモート更新には、管理対象 SSH の更新に対応したデスクトップ版が必要です。',
      gatewayManagedUpdatesEmpty: '保存済みの接続に SSH 接続を追加すると、ここで更新を管理できます。',
      keyboardShortcuts: 'キー割り当て',
      hudGesture: 'HUDジェスチャー',
      screenCapture: '画面キャプチャ',
      notificationAlerts: 'デスクトップ通知',
      notificationSounds: 'サウンド',
      archivedSessions: 'アーカイブと保持',
      defaultDirectory: '既定のプロジェクトフォルダー',
      vaultCredentials: '保存済みの認証情報',
      vaultSources: 'パスワードマネージャー',
      appUpdates: 'バージョンと更新',
      uninstall: 'アンインストール',
      billingOverview: '概要',
      billingPlans: 'プラン'
    },
    plugins: jaPluginSettings.plugins,
    closeSettings: '設定を閉じる',
    exportConfig: '設定を書き出す',
    importConfig: '設定を読み込む',
    resetToDefaults: 'デフォルトに戻す',
    resetConfirm: 'すべての設定を Hermes のデフォルトに戻しますか？',
    exportFailed: '書き出しに失敗しました',
    resetFailed: 'リセットに失敗しました',
    pluginPages: jaPluginSettings.pluginPages,
    nav: {
      providers: 'プロバイダー',
      providerAccounts: 'アカウント',
      providerApiKeys: 'API キー',
      providerCustomEndpoints: 'カスタムエンドポイント',
      providerLocalModels: 'ローカルモデル',
      gateway: 'ゲートウェイ',
      apiKeys: 'ツールとキー',
      keybinds: 'キーボードショートカット',
      keysTools: 'ツール',
      keysSettings: '設定',
      keysCustom: 'カスタム',
      mcp: 'MCP',
      archivedChats: 'アーカイブ済みチャット',
      sessions: 'セッション',
      usage: '使用状況',
      system: 'システム',
      backup: 'バックアップと移行',
      backupOnly: 'バックアップ',
      about: '情報',
      billing: '請求',
      notifications: '通知',
      vault: 'パスワードとログイン',
      plugins: 'プラグイン'
    },
    vault: {
      title: 'パスワードとログイン',
      blurb:
        '「GitHub にログインして」と言えば、エージェントが代わりにサインインします。初めてサインインページに出会ったときにその場でログイン情報を尋ね、以降は自動で処理します。パスワードはこのマシン上で暗号化され、ページに直接入力されます。モデルは一切見ません。',
      count: n => `${n} 件保存済み`,
      loadFailed: 'ボールト項目を読み込めませんでした',
      empty: 'まだ何も保存されていません',
      emptyDesc:
        'ここで何かを追加する必要はありません。エージェントにサイトへのサインインを頼むと、その場で一度だけログイン情報を尋ねます。事前に登録したい場合は「追加」を使ってください。',
      add: '追加',
      addTitle: 'ログイン情報・カード・住所を追加',
      addDescription: 'このマシン上に暗号化して保存されます。エージェントがパスワードを見ることはありません。',
      added: '保存しました。',
      adding: '保存中…',
      addConfirm: '保存',
      kindField: '種類',
      kinds: { login: 'ログイン', payment: '支払いカード', address: '住所' },
      labelField: 'ラベル',
      labelPlaceholder: '例: GitHub 仕事用アカウント',
      labelRequired: 'ラベルは必須です。',
      originField: 'サイトのオリジン',
      originPlaceholder: 'https://github.com',
      originPlaceholderCheckout: 'https://shop.example.com',
      originInvalid: 'https://example.com のような有効な URL を入力してください。',
      identifierTypeField: '識別子の種類',
      identifierTypes: { email: 'メール', phone: '電話番号', username: 'ユーザー名' },
      identifierField: '識別子',
      identifierShown: identifier => identifier,
      passwordField: 'パスワード',
      loginFieldsRequired: '識別子とパスワードは必須です。',
      cardNumberField: 'カード番号',
      cardNameField: 'カード名義',
      expMonthField: '有効期限（月）',
      expYearField: '有効期限（年）',
      cvcField: 'CVC',
      postalField: '郵便番号',
      addressLine1Field: '住所 1 行目',
      addressLine2Field: '住所 2 行目',
      cityField: '市区町村',
      stateField: '都道府県 / 地域',
      countryField: '国',
      optional: '（任意）',
      createdOn: date => `追加日 ${date}`,
      deleteAction: '保存済み項目を削除',
      editAction: '保存済み項目を編集',
      editTitle: '保存済み項目を編集',
      editDescription:
        '保存したシークレットは再表示されません。保存済みの値を残すには、シークレット欄を空欄のままにしてください。',
      editConfirm: '変更を保存',
      saving: '保存中…',
      updated: '保存済み項目を更新しました',
      keepSecretPlaceholder: '空欄で現在の値を保持',
      editOutdated: '項目が変更されました。いったん閉じてから開き直し、最新版を編集してください。',
      editUnsupported:
        'このバージョンの Hermes では保存済み項目をまだ編集できません。Hermes を更新するか、この項目を削除して追加し直してください。',
      otpField: '認証キー',
      otpPlaceholder: 'Base32 シークレットまたは otpauth:// リンク',
      otpHint: '2FA を有効にするときにサイトが表示する「セットアップキー」。保存すると Hermes がコードを生成します。',
      twoFactorBadge: '2FA 自動',
      deleteTitle: 'この項目を削除しますか？',
      deleteDescription: label => `「${label}」は暗号化ボールトから削除されます。元に戻せません。`,
      deleteConfirm: '削除',
      sources: {
        title: 'パスワードマネージャー',
        blurb:
          'インストール済みのパスワードマネージャーは自動的に検出されます。エージェントがそこからログイン情報を初めて必要とするときにロック解除を求めます（セッションごとに一度）。メモリに残るのはセッショントークンのみで、エージェントはマスターパスワードやログイン情報を一切見ません。',
        toggleFailed: 'パスワードマネージャーの設定を更新できませんでした',
        notInstalled: name =>
          `未検出です。${name} のコマンドラインツールをインストールしてサインインすると、Hermes が自動的に検出します。`,
        disabledDesc: '検出済みですが、Hermes では無効になっています。',
        lockedDesc:
          '検出済み。エージェントがログイン情報を必要とするときにロック解除を求めます。今すぐ解除することもできます。',
        unlockedDesc:
          '「ロック」を選択するか Hermes が停止するまでロック解除状態が続くため、定期実行タスクやチャットで引き続き使えます。1Password の対話型セッションはそれより早く期限切れになることがあります。',
        statusLocked: 'ロック中',
        statusNotDetected: '未検出',
        statusOff: 'オフ',
        statusUnlocked: 'ロック解除済み',
        unlock: 'ロック解除',
        unlocking: 'ロック解除中…',
        lock: 'ロック',
        unlocked: name => `${name} をこのセッションでロック解除しました。`,
        unlockTitle: name => `${name} のロックを解除`,
        unlockDescription:
          'マスターパスワードを入力してください。このマシン上のパスワードマネージャーに渡された後に破棄され、保存・記録されることも、エージェントに表示されることもありません。',
        masterPasswordPlaceholder: 'マスターパスワード'
      }
    },
    notifications: jaNotifications,
    sections: {
      model: 'モデル',
      chat: 'チャット',
      appearance: '外観',
      workspace: 'ワークスペース',
      safety: '安全性',
      memory: 'メモリとコンテキスト',
      voice: '音声',
      advanced: '詳細'
    },
    searchPlaceholder: {
      about: 'Hermes Desktop について',
      config: '設定を検索…',
      gateway: 'ゲートウェイ接続…',
      keys: 'API キーを検索…',
      mcp: 'MCP サーバーを検索…',
      sessions: 'アーカイブ済みセッションを検索…'
    },
    modeOptions: {
      light: { label: 'ライト', description: '明るいデスクトップ表示' },
      dark: { label: 'ダーク', description: 'まぶしさを抑えたワークスペース' },
      system: { label: '自動', description: 'OS の外観に合わせる' }
    },
    appearance: {
      redesign: {
        toolViewTitle: 'ツール呼び出し',
        toolViewDesc: 'シンプル表示はツールの生データを隠し、テクニカル表示は入出力をすべて表示します。',
        product: 'シンプル',
        introSplashTitle: 'ようこそ画面',
        embedsTitle: 'リンクプレビュー'
      },
      chatTextScaleTitle: 'チャットの文字サイズ',
      chatTextScaleDesc:
        'UI スケールを基準に、会話とメッセージ入力欄の文字を拡大縮小します。サイドバーや操作ボタンのサイズは変わりません。',
      title: '外観',
      intro:
        'デスクトップ専用の表示設定です。モードは明るさ、テーマはアクセントカラーとチャット面のスタイルを制御します。',
      colorMode: 'カラーモード',
      colorModeDesc: '固定モードを選ぶか、Hermes をシステム設定に合わせます。',
      toolViewTitle: 'ツール呼び出しの表示',
      toolViewDesc: 'プロダクト表示は生のツールペイロードを隠し、テクニカル表示は入出力をすべて表示します。',
      hideCodeDiffsTitle: 'コードの差分を非表示',
      hideCodeDiffsDesc: 'ファイル編集は追加・削除行数付きのインラインツール行で表示し、コードは表示しません。',
      hideThreadTimelineTitle: 'スレッドのタイムラインバーを非表示',
      hideThreadTimelineDesc: '各会話の右端にあるナビゲーションバーを非表示にします。',
      reasoningCollapsedTitle: '思考ブロックをデフォルトで折りたたむ',
      reasoningCollapsedDesc: 'ストリーミング中の推論を、開くまで折りたたんだまま利用できるようにします。',
      turnWorkFoldTitle: '完了したターンを1行に折りたたむ',
      turnWorkFoldDesc:
        'ターンが終わると、ツールの行とその間に書かれたメモを「作業しました」の1行に折りたたみます。オフにすると、作業の内容がチャットに残ります。',
      uiScaleTitle: 'UI スケール',
      uiScaleDesc: (percent: number) =>
        `アプリ全体の文字と UI を拡大縮小します。Cmd/Ctrl と +、-、0 でも変更できます。現在: ${percent}%`,
      sessionDensityTitle: 'セッションリストの密度',
      sessionDensityDesc: 'サイドバーのセッションタイトルの下に表示する情報量を選びます。',
      sessionDensityCompact: 'コンパクト',
      sessionDensityComfortable: '標準',
      sessionDensityDetailed: '詳細',
      tabStripTitle: 'タブバー',
      tabStripDesc:
        'ゾーンの上にタブを表示します。自動では、他にチャットやタイルのゾーンがない限り、ペインが1つのときに隠します。',
      tabStripAuto: '自動',
      tabStripAlways: '常に表示',
      tabStripNever: '表示しない',
      appActionsTitle: 'アプリ操作',
      appActionsDesc:
        '設定・レイアウト・HUD をタイトルバーの左右どちらに置くか。右にするとタブ用のスペースが左に残ります。',
      appActionsLeft: '左',
      appActionsRight: '右',
      terminalFontTitle: 'ターミナルフォント',
      terminalFontDesc:
        'Desktop のターミナルで使用するインストール済みフォントを選びます。Nerd Font は Powerlevel10k とシェルアイコンを表示できます。空欄では内蔵の JetBrains Mono を使用します。',
      terminalFontPlaceholder: 'MesloLGS NF または CSS フォントスタック',
      terminalFontPreview: 'グリフのプレビュー',
      terminalFontReset: '既定値を使用',
      chatFontTitle: 'チャットフォント',
      chatFontDesc:
        'チャットとアプリ全体に使うインストール済みフォントを選択します。OpenDyslexic などの読みやすいフォントに便利です。空欄ならテーマのフォントを使います。',
      chatFontPlaceholder: 'OpenDyslexic または CSS フォントスタック',
      chatFontPreview: 'プレビュー',
      chatFontSample: 'いろはにほへと ちりぬるを 0123456789',
      chatFontReset: 'テーマのフォントを使用',
      translucencyTitle: 'ウィンドウの透過',
      translucencyDesc: 'テキストも含めウィンドウ全体を透過させてデスクトップを表示します。',
      translucencyGlassDesc: 'マットガラス: デスクトップが滑らかなぼかしとして透け、テキストは鮮明なまま。',
      translucencyModeClear: 'クリア',
      translucencyModeGlass: 'ガラス',
      translucencyTintTitle: '色味',
      translucencyFadeTitle: 'フェード',
      translucencyFrostTitle: 'くもりの質感',
      translucencyFrost: {
        'under-window': '深い',
        popover: 'やわらか',
        titlebar: '明るい',
        header: 'まぶしい'
      },
      translucencyScopeTitle: '適用範囲',
      translucencyScope: {
        window: 'ウィンドウ全体',
        sidebar: 'サイドバーのみ'
      },
      backdropTitle: 'チャット背景',
      backdropDesc: '会話の背後に表示される淡い彫像の画像。',
      edgeHoverRevealTitle: 'ウィンドウ端のホバーで隠れたサイドバーを表示',
      edgeHoverRevealDesc:
        'ウィンドウの端にポインターを合わせると、非表示のサイドバーやファイルペインがスライド表示されます。オフにすると、切り替えボタンやショートカットを使うまで開きません。',
      composerAutopredictTitle: '入力欄の自動予測',
      composerAutopredictDesc:
        '入力中に、過去のプロンプトからの続きと次のメッセージの候補をゴーストテキストで表示します。',
      userBubbleTitle: 'メッセージの吹き出し',
      userBubbleDesc: '自分のメッセージの透け具合。0 で不透明、100 で枠線だけが残ります。',
      textDirectionTitle: 'テキストの方向',
      textDirectionDesc:
        'チャットのメッセージと入力欄の文字方向を設定します。「自動」は各段落の最初の文字で判断します。混在したテキストの並びがおかしいときは方向を選んでください。コードは常に左から右に表示されます。',
      textDirection: { auto: '自動', rtl: '右から左', ltr: '左から右' },
      introSplashTitle: 'イントロ表示',
      introSplashDesc: '空のチャットに表示されるロゴとプロンプト。',
      modelPricingTitle: 'モデル料金',
      modelPricingDesc: 'モデル選択で、100万トークンあたりの入力・出力・キャッシュ読み取り料金を表示します。',
      reactionsTitle: 'メッセージリアクション',
      reactionsDesc:
        'iMessage風の絵文字タップバック — メッセージにリアクションでき、Hermesもあなたのメッセージにリアクションします。',
      tipsTitle: 'アプリ内ヒント',
      tipsDesc:
        'アプリや Hermes からのヒントをときどき表示します。各ヒントは一度だけ表示されます。利用開始から30日後に自動でオフになりますが、再びオンにできます。',
      tipsReset: (count: number) => `${count}件のヒントをもう一度表示`,
      toursTitle: 'ガイドツアー',
      toursDesc:
        '各ステップを強調しながら、Hermes がアプリを案内します。利用開始から30日後に自動でオフになりますが、再びオンにできます。',
      composerPopoutTitle: 'フローティング入力欄',
      composerPopoutDesc:
        '入力欄をドックからドラッグして外せるようにします。オフの間は画面下部にドッキングされたままです。',
      fileBrowserTitle: 'ファイルブラウザ',
      fileBrowserDesc:
        'ワークスペースを開いているとき、チャットの横にファイルブラウザを表示します。タイトルバーのボタンでも切り替わります。',
      vibeHeartsTitle: 'バイブハート',
      vibeHeartsDesc:
        'ありがとう・愛してる・good bot・ハート絵文字のときに浮かぶハート。上のメッセージリアクションとは別です。',
      embedsTitle: 'インライン埋め込み',
      embedsDesc:
        'リッチプレビューは第三者サイト（YouTube、X など）から読み込まれます。確認は許可するまでプレースホルダーを表示し、常には自動で読み込み、オフはリンクのままにします。',
      embedsAsk: '確認',
      embedsAlways: '常に',
      embedsOff: 'オフ',
      embedsReset: (count: number) => `許可した${count}件のサービスをリセット`,
      resumeLastSessionTitle: '起動時に前回のチャットを再開',
      resumeLastSessionDesc:
        'オンの場合、コールドスタート時に直近のチャットを再び開きます。オフにすると常に新しいチャットから始まります。',
      product: 'プロダクト',
      productDesc: '読みやすいツール活動と簡潔な要約を表示します。',
      technical: 'テクニカル',
      technicalDesc: '生のツール引数、結果、低レベルの詳細を含めます。',
      themeTitle: 'テーマ',
      themeDesc: 'デスクトップ専用のパレットです。選択したモードの上に適用されます。',
      themeProfileNote: profile =>
        `「${profile}」プロファイルに保存されます。プロファイルごとに個別のテーマを保持します。`,
      installTitle: 'VS Code から導入',
      installDesc:
        'Marketplace の拡張機能 ID（例: dracula-theme.theme-dracula）を貼り付けると、その配色テーマをデスクトップ用パレットに変換します。',
      installPlaceholder: 'publisher.extension',
      installButton: 'インストール',
      installing: 'インストール中…',
      installError: 'そのテーマをインストールできませんでした。',
      installed: name => `「${name}」をインストールしました。`,
      removeTheme: 'テーマを削除',
      importedBadge: 'インポート済み',
      pet: {
        title: 'ペット',
        intro:
          'アプリ上に浮かぶ petdex のアニメーションマスコットを採用しましょう。ツール実行中は走り、成功すると喜び、エラーでしょんぼりと、Hermes の状態に反応します。',
        restartHint:
          'ペット機能には再起動が必要です。この機能が追加される前に起動したアプリが動作中です。Hermes を終了して再度開き、このページに戻ってください。',
        scaleTitle: 'サイズ',
        scaleDesc: '浮遊マスコットの大きさを変更します。すべての画面に即時反映されます。',
        roamTitle: '散歩',
        roamDesc: 'アイドル中にペットがウィンドウ内を自由に歩き回ります。',
        chooseTitle: 'ペットを選ぶ',
        chooseDesc: '選ぶと（必要に応じて）インストールされ、アクティブになります。',
        searchPlaceholder: 'ペットを検索…',
        unreachable: 'petdex ギャラリーに接続できませんでした。接続を確認してこのページを開き直してください。',
        noMatch: query => `「${query}」に一致するペットがありません。`,
        installedTag: 'インストール済み',
        generatedTag: '生成',
        countCapped: (cap, total) => `${total} 件中 ${cap} 件を表示中——入力して絞り込めます。`,
        count: n => `${n} 件のペット。`,
        uninstall: name => `${name} をアンインストール`,
        delete: name => `${name} を削除`,
        deleteTitle: name => `${name} を削除しますか？`,
        deleteBody: 'ペットを完全に削除します。再インストールはできません。',
        deleteConfirm: '削除',
        rename: name => `${name} の名前を変更`,
        renameTitle: 'ペットの名前を変更',
        renamePlaceholder: 'ペットに名前を付ける',
        renameSave: '保存',
        exportPet: name => `${name} をエクスポート`,
        adoptFailed: slug => `${slug} を採用できませんでした`,
        uninstallFailed: slug => `${slug} をアンインストールできませんでした`,
        renameFailed: slug => `${slug} の名前を変更できませんでした`,
        exportFailed: slug => `${slug} をエクスポートできませんでした`,
        noneAvailable: 'オンにできるペットがありません。',
        turnOnFailed: 'ペットをオンにできませんでした。',
        turnOffFailed: 'ペットをオフにできませんでした。'
      }
    },
    fieldLabels: defineFieldCopy({
      'voice.voiceChatMode': '通話の種類',
      'voice.gptLive.model': 'GPT-Live モデル',
      'voice.gptLive.voice': 'GPT-Live の音声',
      'voice.gptLive.instructions': 'GPT-Live ペルソナ',
      'voice.clientDirect': '音声プロバイダーに直接接続',
      'stt.streaming': 'ライブ文字起こし',
      'stt.openai.streamingModel': 'OpenAI ライブ文字起こしモデル',
      'stt.xai.model': 'xAI STT モデル',
      'stt.deepinfra.model': 'DeepInfra STT モデル',
      'stt.echoTranscripts': '文字起こしをチャットに表示',
      'tts.deepinfra.model': 'DeepInfra TTS モデル',
      'tts.deepinfra.voice': 'DeepInfra の音声',
      model: 'デフォルトモデル',
      modelContextLength:
        'メインのチャットモデルのみ、検出されたコンテキストウィンドウを上書きします（トークン数）。0 のままにすると、選択したモデルから検出された値を使用します。補助モデル/MoA モデルには影響しません。',
      fallbackProviders: 'フォールバックモデル',
      toolsets: '有効なツールセット',
      timezone: 'タイムゾーン',
      display: {
        personality: '人格',
        showReasoning: '推論ブロック'
      },
      desktop: {
        repoScanEnabled: 'リポジトリの自動検出',
        repoScanRoots: 'リポジトリの検索ルート',
        repoScanExcludePaths: '除外するリポジトリパス'
      },
      agent: {
        maxTurns: '最大エージェントステップ',
        imageInputMode: '画像添付',
        apiMaxRetries: 'API 再試行回数',
        serviceTier: 'サービス階層',
        toolUseEnforcement: 'ツール使用の強制'
      },
      terminal: {
        cwd: '作業ディレクトリ',
        backend: '実行バックエンド',
        timeout: 'コマンドタイムアウト',
        persistentShell: '永続シェル',
        envPassthrough: '環境変数の引き継ぎ',
        dockerImage: 'Docker イメージ',
        singularityImage: 'Singularity イメージ',
        modalImage: 'Modal イメージ',
        daytonaImage: 'Daytona イメージ'
      },
      fileReadMaxChars: 'ファイル読み取り上限',
      toolOutput: {
        maxBytes: 'ターミナル出力上限',
        maxLines: 'ファイルページ上限',
        maxLineLength: '行長上限'
      },
      codeExecution: {
        mode: 'コード実行モード'
      },
      approvals: {
        mode: '承認モード',
        timeout: '承認タイムアウト',
        mcpReloadConfirm: 'MCP 再読み込みの確認'
      },
      commandAllowlist: 'コマンド許可リスト',
      security: {
        redactSecrets: 'シークレットを伏せる',
        allowPrivateUrls: 'プライベート URL を許可'
      },
      browser: {
        allowPrivateUrls: 'ブラウザーのプライベート URL',
        autoLocalForPrivateUrls: 'プライベート URL にはローカルブラウザーを使用'
      },
      checkpoints: {
        enabled: 'ファイルチェックポイント',
        maxSnapshots: 'チェックポイント上限'
      },
      voice: {
        instructions: '音声の指示',
        conciseResponses: '短い音声応答',
        maxRecordingSeconds: '最大録音時間',
        autoTts: '応答を読み上げる',
        greeting: '接続時にあいさつ',
        grokLive: {
          model: 'Grok Voice モデル',
          voice: 'Grok Voice の音声',
          instructions: 'Grok Voice ペルソナ'
        },
        elevenlabsLive: {
          model: 'ElevenLabs Realtime モデル',
          voice: 'ElevenLabs Realtime 音声',
          instructions: 'ElevenLabs Realtime ペルソナ'
        },
        geminiLive: {
          model: 'Gemini Live モデル',
          voice: 'Gemini Live 音声',
          instructions: 'Gemini Live ペルソナ',
          googleSearch: 'Gemini Live Google 検索',
          turnDetection: 'Gemini Live ターン検出'
        }
      },
      stt: {
        language: '話す言語',
        enabled: '音声認識',
        provider: '音声認識プロバイダー',
        local: {
          model: 'ローカル文字起こしモデル',
          language: '文字起こし言語'
        },
        openai: {
          model: 'OpenAI STT モデル'
        },
        groq: {
          model: 'Groq STT モデル'
        },
        mistral: {
          model: 'Mistral STT モデル'
        },
        elevenlabs: {
          modelId: 'ElevenLabs STT モデル',
          languageCode: 'ElevenLabs 言語',
          tagAudioEvents: '音声イベントをタグ付け',
          diarize: '話者分離'
        }
      },
      tts: {
        provider: '音声合成プロバイダー',
        edge: {
          voice: 'Edge 音声'
        },
        openai: {
          model: 'OpenAI TTS モデル',
          voice: 'OpenAI 音声'
        },
        elevenlabs: {
          voiceId: 'ElevenLabs 音声',
          modelId: 'ElevenLabs モデル'
        },
        xai: {
          voiceId: 'xAI (Grok) 音声',
          language: 'xAI 言語',
          speed: '再生速度',
          autoSpeechTags: '自動音声タグ',
          optimizeStreamingLatency: 'ストリーミング遅延最適化',
          sampleRate: 'サンプルレート',
          bitRate: 'ビットレート'
        },
        minimax: {
          model: 'MiniMax TTS モデル',
          voiceId: 'MiniMax 音声'
        },
        mistral: {
          model: 'Mistral TTS モデル',
          voiceId: 'Mistral 音声'
        },
        gemini: {
          model: 'Gemini TTS モデル',
          voice: 'Gemini 音声'
        },
        neutts: {
          model: 'NeuTTS モデル',
          device: 'NeuTTS デバイス'
        },
        kittentts: {
          model: 'KittenTTS モデル',
          voice: 'KittenTTS 音声'
        },
        piper: {
          voice: 'Piper 音声'
        }
      },
      memory: {
        memoryEnabled: '永続メモリ',
        userProfileEnabled: 'ユーザープロファイル',
        memoryCharLimit: 'メモリ予算',
        userCharLimit: 'プロファイル予算',
        provider: 'メモリプロバイダー'
      },
      context: {
        engine: 'コンテキストエンジン'
      },
      compression: {
        enabled: '自動圧縮',
        threshold: '圧縮しきい値',
        codexGpt55Autoraise: 'Codex 圧縮の自動引き上げ',
        targetRatio: '圧縮目標',
        protectLastN: '保護する直近メッセージ'
      },
      auxiliary: {
        compression: {
          timeout: '圧縮モデルのタイムアウト（秒）'
        }
      },
      delegation: {
        model: 'サブエージェントモデル',
        provider: 'サブエージェントプロバイダー',
        maxIterations: 'サブエージェントターン上限',
        maxConcurrentChildren: '並列サブエージェント',
        childTimeoutSeconds: 'サブエージェントタイムアウト',
        reasoningEffort: 'サブエージェント推論強度'
      },
      updates: {
        nonInteractiveLocalChanges: 'アプリ内更新時のローカル変更'
      }
    }),
    fieldDescriptions: defineFieldCopy({
      'voice.clientDirect':
        'このアプリがリモートマシンに接続しているとき、そのマシンの設定とキーを使って音声認識・音声合成プロバイダーを直接呼び出し、音声をマシン経由で送りません。オフにすると、すべての音声がマシンを経由します。',
      'stt.streaming': '話している間に文字を表示します（OpenAI、xAI、ElevenLabs）。失敗した場合は録音を使います。',
      'stt.echoTranscripts': '音声メッセージの生の 🎙️ 文字起こしをチャットに投稿します。',
      'tts.neutts.device': 'NeuTTS のローカル推論デバイス。',
      'tts.xai.autoSpeechTags': '合成の前に LLM が表現用の音声タグ（[laughing]、[sighs]）を台本に挿入します。',
      'tts.xai.bitRate': 'MP3 のビットレート（bps）。コーデックが mp3 のときのみ有効です。',
      'tts.xai.language': '話す言語のコード（en、pt-BR など）、または自動検出の "auto"。',
      'tts.xai.optimizeStreamingLatency': '遅延と品質のバランス。0 = 最高品質、2 = 最小遅延。',
      'tts.xai.sampleRate': '音声のサンプルレート（Hz）。高いほど高品質になり、ファイルも大きくなります。',
      'tts.xai.speed': '再生速度。0.7 = 遅め、1.0 = 標準、1.5 = 速め。',
      'tts.xai.voiceId': 'xAI の音声 ID（例: eve）またはカスタム音声 ID。',
      'voice.gptLive.instructions':
        'ライブ音声ペルソナに追加する文（口調、速さ、言語）。Hermes は独自のシステムプロンプトを維持します。',
      'voice.gptLive.model':
        'OpenAI のライブ音声モデル。空欄のままにすると、Nous クレジットでは gpt-live-1.2、OpenAI API キーでは gpt-live-1.1 を使います。ChatGPT でのサインインは常に独自のモデルを使います。gpt-live-1 は非推奨です。',
      'voice.gptLive.voice': 'GPT-Live モードの音声。カスタム音声 ID も使えます。',
      'voice.voiceChatMode':
        '「自動」は、下のライブ音声のうち開始できる最初のもの（GPT-Live、次に Grok Voice、次に Gemini Live）を選び、どれも使えなければチェーン方式にします。チェーン方式は話した内容を文字にして Hermes に渡し、返答を下のプロバイダーで読み上げます。GPT-Live、Grok Voice、Gemini Live は 1 つのライブ音声モデルと会話し、実際の作業は Hermes に任せます。GPT-Live は ChatGPT のサインインか OpenAI API キー（音声レイヤーは 1 分あたり $0.05）、Grok Voice は SuperGrok / X Premium+ のサインインか xAI API キー、Gemini Live は Gemini API キーで動作し、どれを使うかは下のアカウント欄で選べます。ElevenLabs Realtime は自分で選んだときだけ使われ、ElevenLabs API キーとプランのクレジット（1 分あたり $0.08 とモデルのトークン）を使います。',
      model: 'コンポーザーで別のモデルを選ばない限り、新しいチャットで使用されます。',
      modelContextLength: '0 のままにすると、選択したモデルから検出されたコンテキストウィンドウを使用します。',
      fallbackProviders: 'デフォルトモデルが失敗したときに試す provider:model 形式のバックアップです。',
      display: {
        personality: '新しいセッションのデフォルトのアシスタントスタイルです。',
        showReasoning: 'バックエンドが推論内容を提供したときに表示します。'
      },
      desktop: {
        repoScanEnabled: 'ローカルフォルダを検索して Git リポジトリをプロジェクトに表示します。',
        repoScanRoots: '検索するフォルダです。空の場合はホームディレクトリを検索します。',
        repoScanExcludePaths: 'リポジトリ検出時に除外するフォルダとその配下です。'
      },
      timezone:
        'Hermes がローカル時刻のコンテキストを必要とするときに使用します。空欄ならシステムのタイムゾーンを使います。',
      agent: {
        imageInputMode: '画像添付をモデルへ送る方法を制御します。',
        maxTurns: 'Hermes が 1 回の実行を停止するまでのツール呼び出しターン上限です。'
      },
      terminal: {
        cwd: 'ツールとターミナル作業のデフォルトプロジェクトフォルダーです。',
        persistentShell: 'バックエンドが対応している場合、コマンド間でシェル状態を保持します。',
        envPassthrough: 'ツール実行へ渡す環境変数です。'
      },
      codeExecution: {
        mode: 'コード実行を現在のプロジェクトにどれだけ厳密に制限するかを設定します。'
      },
      fileReadMaxChars: 'Hermes が 1 回のファイル読み取りで取得できる最大文字数です。',
      approvals: {
        mode: '明示的な承認が必要なコマンドを Hermes がどう扱うかを設定します。',
        timeout: '承認プロンプトがタイムアウトするまで待つ時間です。'
      },
      security: {
        redactSecrets: '検出したシークレットを、可能な限りモデルから見える内容から隠します。'
      },
      checkpoints: {
        enabled: 'ファイル編集前にロールバック用スナップショットを作成します。'
      },
      memory: {
        memoryEnabled: '将来のセッションに役立つ永続メモリを保存します。',
        userProfileEnabled: 'ユーザーの好みをまとめた簡潔なプロファイルを維持します。',
        memoryCharLimit: 'Hermes が作業や環境について残すメモ。文字数で数えます。',
        userCharLimit: 'Hermes が把握しているあなたの情報。文字数で数えます。'
      },
      context: {
        engine: '長い会話がコンテキスト上限に近づいたときの管理戦略です。'
      },
      compression: {
        enabled: '会話が大きくなったとき、古いコンテキストを要約します。',
        codexGpt55Autoraise: '対応する ChatGPT Codex OAuth モデルの圧縮しきい値を 85% に引き上げます。'
      },
      auxiliary: {
        compression: {
          timeout: '補助圧縮モデルの呼び出しごとに待機する秒数（既定 120）。遅いローカルモデルでは値を上げてください。'
        }
      },
      voice: {
        instructions:
          'すべての音声会話で Hermes にどう話してほしいかを自分の言葉で書きます（言語、詳しさ、読み方）。音声のターンごとに送られ、GPT-Live のペルソナにも追加されます。入力したメッセージには付きません。',
        conciseResponses:
          '応答が読み上げられるとき、短く話しやすい文（表やコードブロックなし）で答えるよう求めます。オフにすると音声入力をキーボード入力と同じに扱います。',
        autoTts: 'アシスタントの応答を自動で読み上げます。',
        greeting: '通話がつながるとすぐ、ライブ音声が短くあいさつします（「何をしましょうか？」）。',
        grokLive: {
          model: 'フルデュプレックス音声チャットで使用する xAI のリアルタイム音声モデル。',
          voice: 'Grok Voice モードで使用する音声。',
          instructions:
            'Grok Voice の音声ペルソナに追加する指示（口調・ペース・言語）。Hermes 本体のシステムプロンプトは維持されます。'
        },
        elevenlabsLive: {
          model: 'ElevenLabs Realtime モデル：Mini は最速で最安、Max は答える前に推論します。',
          voice: 'ElevenLabs Realtime モードの音声（ElevenLabs Realtime の音声名）。',
          instructions:
            'ElevenLabs 音声ペルソナに追加する文（口調、速さ、言語）。Hermes は独自のシステムプロンプトを維持します。'
        },
        geminiLive: {
          model: 'フルデュプレックス音声チャットで使用する Gemini Live ネイティブ音声モデル。',
          voice: 'Gemini Live モードで使用する音声。',
          instructions:
            'Gemini Live の音声ペルソナに追加する指示（口調・ペース・言語）。Hermes 本体のシステムプロンプトは維持されます。',
          googleSearch: 'Gemini Live が短い音声回答で Google 検索を参照できるようにします。',
          turnDetection: 'Gemini Live の発話検出感度。'
        }
      },
      stt: {
        language:
          '話す言語です。すべての文字起こしプロバイダーにヒントとして送られます（en、es など）。空欄ならプロバイダーが自動検出します。',
        enabled: 'ローカルまたはプロバイダーによる音声文字起こしを有効にします。',
        elevenlabs: {
          languageCode: '任意の ISO-639-3 言語コードです。空欄なら ElevenLabs が自動検出します。'
        }
      },
      updates: {
        nonInteractiveLocalChanges:
          'アプリから Hermes 自身を更新するとき、ローカルのソース変更を保持するか破棄するかを選びます。ターミナル更新では常に確認されます。'
      }
    }),
    about: {
      updates: '更新',
      channel: jaUpdateChannel,
      prestageTitle: 'バックグラウンドで更新を準備',
      prestageDesc: 'Hermes の実行中に更新をダウンロードして準備し、数秒で再起動できるようにします。',
      prestageFailed: 'バックグラウンド更新の設定を保存できませんでした'
    },
    config: {
      minimizeToTrayTitle: 'トレイに最小化',
      minimizeToTrayDesc:
        'ウィンドウの最小化やメインウィンドウを閉じる操作でシステムトレイ（macOS ではメニューバー）に隠し、Hermes を実行し続けます。終了するにはトレイメニューの「Hermes を終了」または Cmd+Q を使います。初期設定はオフで、このデバイスにのみ適用されます。',
      minimizeToTrayUnavailable:
        'システムトレイを利用できないため、通常どおり最小化・終了します。再試行するには一度オフにしてからオンにしてください。',
      none: 'なし',
      noneParen: '(なし)',
      builtinEngine: '内蔵',
      builtinOnly: '内蔵のみ',
      notSet: '未設定',
      commaSeparated: 'カンマ区切りの値',
      searchPlaceholder: '検索…',
      noResults: '結果が見つかりません',
      systemDefault: 'システムのデフォルト',
      loading: 'Hermes の設定を読み込み中...',
      emptyTitle: '設定項目がありません',
      emptyDesc: 'このセクションには調整できる設定がありません。',
      failedLoad: '設定の読み込みに失敗しました',
      autosaveFailed: '自動保存に失敗しました',
      imported: '設定をインポートしました',
      invalidJson: '設定 JSON が無効です',
      keepAwakeTitle: 'コンピューターをスリープさせない',
      keepAwakeDesc:
        '本体のスリープを防ぎます。「実行中のみ」はターンの実行中だけ有効になるため、夜通しの実行を継続しつつ、ノートPCを一週間つけたままにはしません。画面は暗転できます。',
      keepAwakeOff: 'オフ',
      keepAwakeWhileWorking: '実行中のみ',
      keepAwakeAlways: '常に',
      voiceShortcutHintTitle: '音声録音ショートカット',
      voiceShortcutHintDesc:
        '「設定 → キーボードショートカット」で音声録音ショートカット（「Start / stop voice conversation」）を設定します。voice.record_key は CLI と TUI 専用です。',
      desktopReadAloudTitle: 'このアプリで応答を読み上げる',
      desktopReadAloudDesc:
        'Desktop で完了した各応答を読み上げます。入力欄のボタンと同じスイッチで、開いているすべてのウィンドウに適用され、オフにすると読み上げ中の応答も止まります。下の「応答を読み上げる」はメッセージングと CLI 用です。'
    },
    hudModifier: {
      title: 'キーをタップして HUD を呼び出す',
      description:
        'Mac では ⌘ + Option、Windows/Linux では Ctrl + Alt を押して離すと、どのアプリからでも HUD を前面に表示できます。初期設定はオフで、このデバイスにのみ適用されます。',
      permission:
        'システム設定 → プライバシーとセキュリティ → 入力監視で Hermes を許可し、再試行してください。このジェスチャーはキー入力の記録や画面の撮影を行いません。',
      unavailable:
        'HUD ジェスチャーヘルパーを起動できなかったか、予期せず停止しました。再試行するか Hermes を再起動してください。Hermes 内の既存の HUD ショートカットは引き続き使用できます。',
      missingHelper:
        'この Hermes には HUD ジェスチャーヘルパーが含まれていません。Hermes を更新または再インストールしてから再試行してください。',
      unsupportedSession:
        'このデスクトップセッションはグローバルな修飾キータップに対応していません。Linux では X11 が必要です。Wayland には対応していません。'
    },
    screenshot: {
      enabledTitle: 'スクリーンショットのショートカット',
      enabledDesc:
        'どのアプリからでも左右の Command キーを同時に押すと、最前面のウインドウを撮影し、Hermes の現在の下書きに添付します。自動送信はしません。初期設定はオフで、この Mac にのみ適用されます。機密情報が写る可能性があるため、送信前に添付画像を確認してください。',
      statusTitle: 'スクリーンショットのショートカットの状態',
      checking: 'スクリーンショットのショートカットを確認中…',
      disabled: 'スクリーンショットのショートカットはオフです。',
      starting: 'ショートカットの検出を開始しています。まだ使用できません。',
      ready: 'ショートカットを使用できます。撮影した画像は現在の下書きに添付され、送信はされません。',
      inputPermission:
        '入力監視の許可により、他のアプリがアクティブな間も両方の Command キーを検出できます。システム設定 → プライバシーとセキュリティ → 入力監視で Hermes を許可し、ここに戻って再試行してください。',
      screenPermission:
        '画面収録の許可により、このショートカットを使ったときに最前面のアプリのウインドウを撮影できます。システム設定 → プライバシーとセキュリティ → 画面収録で Hermes を許可し、ここに戻って再試行してください。macOS に求められた場合は Hermes を再起動してください。',
      openSettings: 'システム設定を開く',
      retry: '再試行',
      unavailable: 'スクリーンショットのショートカットは使用できません。再試行するか、オフにしてください。',
      errorTitle: 'スクリーンショットのショートカットのエラー',
      loadFailed: 'ショートカットの状態を読み取れませんでした。再試行して現在の設定を確認してください。',
      saveFailed: 'ショートカットの変更を確認できませんでした。再試行して現在の設定を確認してください。',
      permissionFailed: 'システム設定を開けませんでした。プライバシーとセキュリティを手動で開き、再試行してください。',
      captureFailed: '最前面のウインドウを撮影できませんでした。添付も送信もされていません。',
      contextChanged: '撮影中に現在の下書きが変わりました。画像は添付も送信もされていません。'
    },
    quickEntry: {
      enabledTitle: 'クイック入力',
      enabledDesc:
        'グローバルショートカットで小さな入力欄をどこからでも呼び出し、Hermes を開かずにプロンプトを送信します。',
      shortcutTitle: 'クイック入力のショートカット',
      shortcutDesc: '修飾キーが 1 つ以上必要です（例: CommandOrControl+Shift+Space）。',
      active: 'ショートカットは有効です。',
      takenBy: 'このショートカットは他のアプリが使用しています。別のものを選んでください。',
      invalidShortcut: '有効なショートカットではありません。修飾キーを 1 つ以上含めてください。',
      ask: 'Hermes に質問…',
      disconnected: '未接続です。Hermes を開いて再接続してください。',
      sendTo: '送信先',
      targetSession: '送信先のセッション',
      currentChat: '現在のチャット',
      newSession: '新しいセッション',
      captureExpired: 'ウィンドウのキャプチャの有効期限が切れました。',
      unconfirmed: '送信を確認できません。再送前にチャットを確認してください。Esc で閉じます。',
      sendFailed: 'プロンプトを送信できませんでした。',
      wrongChat: '別のチャットに送信された可能性があります。再送前に確認してください。',
      attachWindow: 'ウィンドウ…',
      windowSearch: '名前でウィンドウを検索',
      windowNone: '一致する開いているウィンドウはありません。',
      windowRemove: 'ウィンドウを削除',
      windowCaptureFailed: 'そのウィンドウは閉じられたか、キャプチャできませんでした。何も添付されていません。',
      windowExpired: 'ウィンドウの一覧が古くなっています。もう一度検索してください。',
      windowPermission: '他のアプリのウィンドウをキャプチャするには、Hermes に画面収録を許可してください。',
      windowOwnerUnavailable: 'ウィンドウを所有するアプリを確認できません。別のアプリのウィンドウをお試しください。',
      windowX11FrameUnavailable:
        'X11 のウィンドウ枠を確認できません。各ウィンドウに個別の枠を割り当てるウィンドウマネージャーを使うか、テキストのみを送信してください。',
      windowX11Unavailable:
        'ウィンドウを一覧表示できません。X11 または XWayland が動作中で、xprop と xwininfo がインストールされているか確認してください。',
      windowListFailed: '開いているウィンドウを一覧表示できませんでした。',
      windowReattach: 'ウィンドウの画像は送信されませんでした。含めるにはウィンドウをもう一度添付してください。'
    },
    credentials: {
      pasteKey: 'キーを貼り付け',
      pasteLabelKey: label => `${label} キーを貼り付け`,
      optional: '省略可能',
      enterValueFirst: '最初に値を入力してください。',
      couldNotSave: '認証情報を保存できませんでした。',
      remove: '削除',
      getKey: 'キーを取得',
      saving: '保存中'
    },
    envActions: {
      actions: 'アクション',

      manageInKeys: 'API キーで管理',
      docs: 'ドキュメント',
      hideValue: '値を非表示',
      revealValue: '値を表示',
      replace: '置き換え',
      set: '設定',
      clear: 'クリア'
    },
    gateway: {
      loading: 'ゲートウェイ設定を読み込み中...',
      ...jaGatewayHost,
      title: 'ゲートウェイ接続',
      envOverride: 'env オーバーライド',
      intro:
        'Hermes Desktop はデフォルトで独自のローカルゲートウェイを起動します。別のマシンや信頼できるプロキシの背後で既に動作している Hermes バックエンドをこのアプリで制御する場合は、リモートゲートウェイを使用してください。ゲートウェイ接続はマシン単位の設定で、プロファイルは接続したゲートウェイから検出されます。',
      envOverrideTitle: '環境変数がこのデスクトップセッションを制御しています。',
      envOverrideDesc:
        '保存された設定を使用するには HERMES_DESKTOP_REMOTE_URL と HERMES_DESKTOP_REMOTE_TOKEN の設定を解除してください。',
      localTitle: 'ローカルゲートウェイ',
      localDesc:
        'ローカルホストでプライベートな Hermes バックエンドを起動します。これがデフォルトで、オフラインでも動作します。',
      remoteTitle: 'リモートゲートウェイ',
      remoteDesc:
        'このデスクトップシェルをリモートの Hermes バックエンドに接続します。ホスト型ゲートウェイは OAuth またはユーザー名とパスワードを使用します。自己ホスト型はセッショントークンを使用する場合があります。',
      remoteUrlTitle: 'リモート URL',
      remoteUrlDesc:
        'リモートダッシュボードバックエンドのベース URL。/hermes などのパスプレフィックスもサポートしています。',
      probing: 'このゲートウェイの認証方法を確認中…',
      probeError: 'このゲートウェイにまだ到達できません。URL を確認してください。応答後に認証方法が表示されます。',
      signedIn: 'サインイン済み',
      signIn: 'サインイン',
      signOut: 'サインアウト',
      signInWith: provider => `${provider} でサインイン`,
      authTitle: '認証',
      authSignedInPassword:
        'このゲートウェイはユーザー名とパスワードを使用します。サインイン済みです。セッションは自動的に更新されます。',
      authSignedInOauth:
        'このゲートウェイは OAuth を使用します。サインイン済みです。セッションは自動的に更新されます。',
      authNeedsPassword:
        'このゲートウェイはユーザー名とパスワードを使用します。このデスクトップアプリを承認するにはサインインしてください。',
      authNeedsOauth: provider =>
        `このゲートウェイは OAuth を使用します。このデスクトップアプリを承認するには ${provider} でサインインしてください。`,
      tokenTitle: 'セッショントークン',
      tokenDesc:
        'REST および WebSocket アクセスに使用するダッシュボードセッショントークン。保存済みトークンを維持するには空欄にしてください。',
      existingToken: value => `既存のトークン ${value}`,
      savedToken: '保存済み',
      pasteSessionToken: 'セッショントークンを貼り付け',
      plainTextConfirmTitle: 'ゲートウェイトークンを平文で保存しますか？',
      plainTextConfirmDesc:
        'このマシンで OS のキーリングサービスが見つからなかったため、トークンはアプリの接続設定ファイルに暗号化されずに保存され、このユーザーとして実行される任意のプロセスから読み取れる状態になります。暗号化して保存するには、システムのキーチェーン（Linux では GNOME Keyring または KWallet）をインストールまたは有効化してください。',
      plainTextConfirmAction: '平文で保存',
      plainTextStoredTitle: 'トークンは平文で保存されています',
      plainTextStoredDesc:
        'セキュアストレージが利用できないため、保存済みのトークンはこのマシンのアプリの接続設定ファイルに暗号化されずに保存されています。暗号化するには、システムのキーチェーン（Linux では GNOME Keyring または KWallet）をインストールまたは有効化してください。',
      keychainEncryptionTitle: 'OS キーチェーンで保存済みのシークレットを暗号化',
      keychainEncryptionDesc:
        'デフォルトはオフです。オンにすると、ゲートウェイのトークンとサインイン資格情報がシステムのキーチェーン（Keychain Access、GNOME Keyring、Windows DPAPI）で暗号化されます。システムから許可やパスワードを求められる場合があります。オフの場合は、現在のユーザーのみが読める通常ファイルとして保存されます。',
      keychainEncryptionFailed: 'シークレット暗号化の設定を変更できませんでした',
      testRemote: 'リモートをテスト',
      saveForRestart: '次回起動時のために保存',
      saveAndReconnect: '保存して再接続',
      diagnostics: '診断',
      diagnosticsDesc: 'ファイルマネージャーで desktop.log を表示します。ゲートウェイの起動に失敗した際に役立ちます。',
      openLogs: 'ログを開く',
      incompleteTitle: 'リモートゲートウェイの設定が不完全です',
      incompleteSignIn: 'リモートに切り替える前にリモート URL を入力してサインインしてください。',
      incompleteToken: 'リモートに切り替える前にリモート URL とセッショントークンを入力してください。',
      incompleteSignInTest: 'テストする前にリモート URL を入力してサインインしてください。',
      incompleteTokenTest: 'テストする前にリモート URL とセッショントークンを入力してください。',
      enterUrlFirst: '最初にリモート URL を入力してください。',
      restartingTitle: 'ゲートウェイ接続を再起動中',
      savedTitle: 'ゲートウェイ設定を保存しました',
      restartingMessage: 'Hermes Desktop は保存された設定を使用して再接続します。',
      savedMessage: '次回起動時に保存されます。',
      connectedTo: (baseUrl, version) => `${baseUrl}${version ? ` · Hermes ${version}` : ''} に接続しました`,
      reachableTitle: 'リモートゲートウェイに到達可能',
      signedOutTitle: 'サインアウトしました',
      signOutUnconfirmed: 'ローカルでサインアウトしました。リモートでのサインアウトは確認できませんでした。',
      signedOutMessage: 'リモートゲートウェイセッションをクリアしました。',
      failedLoad: 'ゲートウェイ設定の読み込みに失敗しました',
      signInFailed: 'サインインに失敗しました',
      signOutFailed: 'サインアウトに失敗しました',
      testFailed: 'リモートゲートウェイのテストに失敗しました',
      applyFailed: 'ゲートウェイ設定を適用できませんでした',
      saveFailed: 'ゲートウェイ設定を保存できませんでした',
      sshTitle: 'SSH で接続',
      sshDesc:
        'Hermes は SSH 経由でリモート上に起動され、このアプリにトンネルされます。リモート側で何かを起動・公開する必要はありません。ホストへの鍵ベースの SSH アクセスが前提です。',
      sshTrustHint: '初回に提示されたホスト鍵を信頼して固定し、以後の変更は拒否します。',
      sshHostTitle: 'ホスト',
      sshHostDesc: 'user@host、または ~/.ssh/config の Host エイリアス。',
      sshHostPick: 'ホストを選択…',
      sshHostPickTitle: 'ホスト',
      sshHostPickDesc: '~/.ssh/config の Host エイリアス、または「カスタム」で手入力。',
      sshHostCustom: 'カスタム（手入力）…',
      sshUserTitle: 'ユーザー',
      sshUserDesc: '空欄 = ~/.ssh/config または現在のユーザー。',
      sshUserPlaceholder: '~/.ssh/config から',
      sshPortTitle: 'ポート',
      sshPortDesc: '空欄 = 22 または ~/.ssh/config のポート。',
      sshKeyTitle: '鍵ファイル',
      sshKeyDesc: '秘密鍵のパス。空欄 = ssh-agent または ~/.ssh/config。',
      sshHermesPathTitle: 'Hermes パス（任意）',
      sshHermesPathDesc: 'リモートの hermes バイナリへのフルパス。空欄 = 自動検出。',
      sshHermesPathPlaceholder: '自動検出',
      sshTestConnection: 'SSH をテスト',
      sshConnect: '接続',
      sshButtonsHint: '「保存」は次回起動時に適用され、「接続」は今すぐ再接続します。',
      sshReachable: (host, platform) => `接続可能: ${host}（${platform}）— Hermes を検出`,
      sshIncompleteHost: '接続する前に SSH ホストを入力してください。',
      sshErrUnreachable: 'SSH でそのホストに到達できませんでした。ホスト、ポート、ネットワークを確認してください。',
      sshErrAuth:
        'SSH 認証に失敗しました。鍵を ssh-agent に読み込む（ssh-add）か、~/.ssh/config に IdentityFile を設定してください。Hermes は非対話的に ssh を実行します。',
      sshErrHostKey:
        '前回の接続以降、ホスト鍵が変更されています。想定どおりか確認し、ssh-keygen -R <host> を実行してから再接続してください。',
      sshErrNotInstalled:
        'リモートホストに Hermes がインストールされていません。リモートでインストールする（curl -fsSL https://hermes-agent.nousresearch.com/install.sh | sh）か、Hermes パスを設定してください。',
      sshErrPlatform:
        'サポートされていないリモートプラットフォームです。Hermes Desktop の SSH モードは Linux、macOS、Windows のリモートホストに対応しています。',
      sshRetryPaused: (seconds: number) => `再試行を ${seconds} 秒間停止しています。`,
      sshErrTimeout:
        'SSH 接続がタイムアウトしました。ホストが到達不能、またはスリープ中の可能性があります。SSH 鍵の使用に承認が必要な場合は、承認待ちのリクエストがないか確認してください。',
      sshErrUpdateRequired: 'Desktop SSH で接続する前に、リモートホストの Hermes を更新してください。',
      sshErrInteractiveAuth:
        'Tailscale SSH では対話的なブラウザー確認が必要です。ターミナルで `ssh <host> true` を実行して確認を完了し、再試行してください。Hermes は SSH を非対話的に実行します。',
      sshErrUnknown: 'SSH 接続に失敗しました。'
    },
    keys: {
      loading: 'API キーと認証情報を読み込み中...',
      failedLoad: 'API キーの読み込みに失敗しました',
      empty: 'このカテゴリーにはまだ設定がありません。',
      customTitle: 'カスタムキー',
      customHint:
        '.env にある、Hermes 自身が定義していない環境変数です。スキル、スクリプト、MCP サーバー、独自のツールに使えます。',
      addCustomKey: 'カスタムキーを追加',
      customKeyName: '変数名',
      customKeyNamePlaceholder: '例: MY_SERVICE_API_KEY',
      customKeyExists: '同じ名前の変数がすでに存在します。',
      invalidKeyName: '英字・数字・アンダースコアのみ使用できます（英字またはアンダースコアで始める必要があります）。',
      add: '追加'
    },
    search: {
      placeholder: 'すべての設定を検索...',
      pill: '検索',
      menuPlaceholder: '設定を検索...',
      menuLabel: '設定を検索',
      appearancePlaceholder: '外観を検索...',
      advancedPlaceholder: '詳細設定を検索...',
      noResults: query => `「${query}」に一致する設定がありません。`,
      searchAll: 'すべての設定を検索',
      agentPrefix: 'エージェント'
    },
    customEndpoints: {
      emptyDescription:
        'エージェントごとに独自のカスタムエンドポイントがあります。下で OpenAI 互換のエンドポイントを追加してください。'
    },
    profileScope: {
      appliesTo: '適用対象',
      editsProfile: profile => `このページの変更は「${profile}」プロファイルに適用されます。`
    },
    mcp: {
      loading: 'MCP サーバーを読み込み中...',
      invalidJson: '無効な MCP JSON',
      saveFailed: '保存に失敗しました',
      removeFailed: '削除に失敗しました',
      reloadFailed: 'MCP の再読み込みに失敗しました',
      savedTitle: 'MCP サーバーを保存しました',
      savedMessage: name => `${name} は MCP の再読み込み後に適用されます。`,
      disabled: '無効',
      name: '名前',
      serverJson: 'サーバー JSON',
      remove: '削除',
      capabilitySummary: (tools, prompts, resources) =>
        `${[`ツール ${tools} 個`, ...(prompts ? [`プロンプト ${prompts} 個`] : []), ...(resources ? [`リソース ${resources} 個`] : [])].join('、')} を有効化`,
      costTokens: tokens => `1 呼び出しあたり約 ${tokens} トークン`,
      usage30d: uses => `過去 30 日で ${uses} 回使用`,
      statusConnecting: '接続中…',
      statusNeedsAuth: '認証が必要です',
      statusError: 'エラー',
      statusOff: 'オフ',
      allServers: 'すべてのサーバー',
      authenticatedTitle: '認証済み',
      authenticatedMessage: (server, count) => `${server}: ツール ${count} 個`,
      authenticate: '認証',
      signInKept: server => `${server} への以前のサインインを引き続き使用しています。`,
      keepSignIn: '維持する',
      signedOut: server => `${server} からサインアウトしました。`,
      noOutput: 'まだ出力がありません。',
      deepLinkTitle: 'MCP サーバーを追加しますか？',
      deepLinkDescription:
        'リンクがこの MCP サーバーを Hermes に追加するよう要求しました。下の設定はリンク側から来たものです。内容を必ず確認してください。',
      deepLinkStdioWarning:
        'このサーバーは下記のコマンドでローカルプロセスを実行します。提供元を信頼できる場合のみ続行してください。',
      deepLinkConfirm: 'サーバーを追加',
      deepLinkNameInvalid: '名前は 1〜64 文字の英数字、ドット、ハイフン、アンダースコアです。',
      deepLinkNameConflict: name =>
        `${name} という名前のサーバーは既に存在します。別の名前にするかキャンセルしてください。`,
      deepLinkErrorTitle: 'MCP インストールリンクを拒否しました',
      deepLinkErrorName: 'リンクのサーバー名が欠落しているか無効です。',
      deepLinkErrorConfig: 'リンクの設定が有効な base64 エンコード JSON ではありません。',
      deepLinkErrorShape:
        '設定は文字列の `url` または `command` フィールドを持つ JSON オブジェクトである必要があります。',
      deepLinkErrorUrl: 'サーバー URL は http:// と https:// のみ許可されます。',
      deepLinkErrorTooLarge: '設定ペイロードが 32KB の上限を超えています。'
    },
    model: jaModelSettings,
    localModels: jaLocalModels,
    providers: {
      connectAccount: 'アカウントを接続',
      signInCheckFailed: 'このサインインを確認できませんでした',
      haveApiKey: 'API キーをお持ちですか？',
      intro:
        'サブスクリプションでサインインします。API キーのコピーは不要です。Hermes がアプリ内でブラウザーサインインを代行します。',
      connected: '接続済み',
      collapse: '折りたたむ',
      connectAnother: '別のプロバイダーを接続',
      otherProviders: 'その他のプロバイダー',
      removeConfirm: provider => `${provider} を削除しますか？`,
      openDefaultProfile: 'デフォルトのプロファイルのアカウントを開く',
      removeInherited: (provider, command) =>
        `${provider} はデフォルトのプロファイル経由でログインしています。そこで切断してください。\`${command}\` を実行すると、このプロファイル専用のログインになります。`,
      removeKeyManaged: provider => `${provider} は API キーで設定されています。API Keys から削除してください。`,
      removedTitle: 'アカウントを削除しました',
      removedMessage: provider => `${provider} を削除しました。`,
      revokeFailedTitle: 'ローカルの認証情報を削除しました — リモートでの取り消しに失敗しました',
      revokeFailedMessage: provider =>
        `${provider} のローカルのサインインを削除しましたが、リモートでの取り消しに失敗しました。`,
      revokeFailedMessageWithUrl: (provider, url) =>
        `${provider} のローカルのサインインを削除しましたが、リモートでの取り消しに失敗しました。${url} でアクセスを取り消してください。`,
      manageConnections: '連携アプリを管理',
      signOutLocal: 'このデバイスでサインアウト',
      disconnectAccount: 'アカウントの連携を解除',
      signOutConfirm: 'このアカウントでサインインしている他のデバイスは接続されたままです。',
      disconnectConfirm: 'プロバイダーでの Hermes のアクセスを取り消し、このデバイスの認証情報を削除します。',
      failedRemove: provider => `${provider} を削除できませんでした`,
      noProviderKeys: '利用可能なプロバイダー API キーがありません。',
      searchKeys: 'プロバイダーを検索…',
      noKeysMatch: '一致するプロバイダーがありません。',
      localEndpoint: {
        title: 'ローカル / カスタムエンドポイント',
        description: 'OpenAI 互換のエンドポイント（Zyphra、vLLM、llama.cpp、Ollama など）を指定します。'
      },
      loading: 'プロバイダーを読み込み中...'
    },
    sessions: {
      loading: 'アーカイブ済みセッションを読み込み中…',
      archivedTitle: 'アーカイブ済みセッション',
      archivedIntro:
        'アーカイブ済みチャットはサイドバーでは非表示になりますが、すべてのメッセージは保持されます。サイドバーのチャットを Alt/⌥+Shift クリックするとアーカイブできます。',
      emptyArchivedTitle: 'アーカイブがありません',
      emptyArchivedDesc: 'チャットをアーカイブするとここに表示されます。',
      unarchive: 'アーカイブを解除',
      deletePermanently: '完全に削除',
      messages: count => `${count} 件のメッセージ`,
      restored: '復元しました',
      deleteConfirm: title => `"${title}" を完全に削除しますか？この操作は元に戻せません。`,
      autoArchiveTitle: '古いチャットを自動アーカイブ',
      autoArchiveDesc:
        'しばらく操作していないチャットを自動的にアーカイブします。ピン留めしたチャットはアーカイブされず、削除もされません。アーカイブされたチャットはここに移動します。',
      autoArchiveDaysLabel: 'アーカイブまでの日数',
      autoArchiveDaysUnit: '日間操作なし',
      autoArchiveFailed: '自動アーカイブを更新できませんでした',
      defaultDirTitle: 'デフォルトのプロジェクトディレクトリ',
      defaultDirDesc:
        '別のフォルダーを選択しない限り、新しいセッションはこのフォルダーで開始します。未設定の場合はホームディレクトリが使用されます。',
      defaultDirUpdated: () => 'デフォルトのプロジェクトディレクトリを更新しました',
      defaultsTo: label => `デフォルト: ${label}。`,
      change: '変更',
      choose: '選択',
      clear: 'クリア',
      notSet: '未設定',
      failedLoad: 'アーカイブ済みセッションを読み込めませんでした',
      unarchiveFailed: 'アーカイブ解除に失敗しました',
      deleteFailed: '削除に失敗しました',
      updateDirFailed: 'デフォルトディレクトリを更新できませんでした',
      clearDirFailed: 'デフォルトディレクトリをクリアできませんでした'
    },
    backup: {
      sourceChanged:
        '転送元のアドレスが変更されたか、確認できませんでした。最初からやり直して、転送前に転送元を確認してください。',
      allowAccessTitle: 'Hermes Cloud マシンへのアクセスを許可',
      allowAccessHelp:
        'Nous Portal にはサインイン済みです。この Hermes が Hermes Cloud マシンを開くことを一度許可すると、ここに表示されます。',
      allowAccess: 'Hermes Cloud マシンへのアクセスを許可',
      machinesNotListed: 'クラウドマシンの一覧をまだ取得できません。',
      newAgentTitle: '新しいクラウドマシン',
      pitchTitle: 'Hermes Cloud に移す理由',
      pitchPoints: [
        '常に稼働：このコンピューターがスリープ中や電源オフでも、エージェントは作業し、返信し、ルーチンを実行し続けます。',
        'モバイルアプリでもシームレス：スマホから、履歴も含めて同じエージェントとチャットできます。',
        'どこでも同じエージェント：デスクトップ、Web、モバイルがすべて同じ場所につながります。',
        'このコンピューターはそのまま：エージェントをコピーするだけで、ここから移動はしません。'
      ],
      agentsTitle: 'コピーするエージェント',
      collision: (cloud, name) =>
        `${cloud} にはすでに ${name} という名前のエージェントがあります。このエージェントの新しい名前を選んでください。`,
      invalidName: '小文字、数字、- と _ を使ってください（「default」は不可）。',
      duplicateName: 'ここにある別のエージェントがすでにこの名前になっています。',
      renameLabel: agent => `${agent} の新しい名前`,
      copyAgents: (count, cloud) => `${count} 件のエージェントを ${cloud} にコピー`,
      doneAgents: (count, cloud) =>
        `${count} 件のエージェントが、既存のエージェントと並んで ${cloud} に追加されました。`,
      signInsAgain: (providers, cloud) =>
        `${cloud} で ${providers} に再度サインインしてください。サインイン情報はこのコンピューターから出ません。`,
      notAdded: (name, error) => `追加されませんでした：${name}。${error}`,
      unavailableHere:
        'このエージェントでは使用できません。設定はマシン上の設定ファイルではなくリモート構成に保存されており、バックアップと転送はそのファイルをコピーするためです。'
    },
    toolsets: {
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
          profileDescription:
            'そのブラウザ内のプロファイル。Cookie によって、エージェントがどのアカウントでログインするかが決まります。',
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
  },

  skillDeepLink: jaSkillDeepLink,
  skills: {
    inventoryScopeHint:
      'インストールは選択したエージェントとマシンに適用されます。エージェントごとのツールの有効化と個別設定はエージェント設定で管理します。ホスト型コネクタのアカウントは、同じ Nous アカウントを使うエージェント間で共有されます。',
    agentScopeHint: '変更はこのエージェントにのみ適用されます。既存の会話では現在のツールが維持されます。',
    toolSecretsHint:
      'このエージェントが使う API キー、エンドポイント、プロバイダー。プロバイダーへのログイン情報はエージェント間で共有される場合があります。ホスト型コネクタのアカウントは、同じ Nous アカウントを使うエージェント間で共有されます。',
    openAgentSettings: 'プロファイル設定',
    openToolLibrary: 'ツールライブラリを見る',
    remotePluginHint:
      'プラグインを管理するには、このプロファイルをそのゲートウェイで開いてください。プラグインのインストールには接続中のゲートウェイを使用します。',
    showAllToolsets: (count: number) => `全 ${count} 件を表示`,
    plugins: { ...jaPluginPreviewAccess, ...jaPluginsTab, ...jaPluginUpdateAll, ...jaDesktopHalf },
    hub: {
      search: '検索',
      searching: '検索中…',
      noResults: '一致するスキルがハブにありません。',
      installed: 'インストール済み',
      installStarted: name => `「${name}」をインストール中…`,
      uninstallConfirmTitle: name => `「${name}」を削除しますか？`,
      uninstallConfirmBody: name =>
        `「${name}」をこのエージェントからアンインストールします。後でスキルハブから再インストールできます。`,
      uninstallStarted: name => `「${name}」を削除中…`,
      updateOneUnsupported:
        'このエージェントが動作している Hermes は古いため、スキルを 1 つだけ更新することはできません。「Update installed」を使うか、その Hermes を更新してください。',
      updateSkillStarted: name => `「${name}」を更新中…`
    },
    tabSkills: 'スキル',
    tabToolsets: 'ツールセット',
    all: 'すべて',
    searchSkills: 'スキルを検索...',
    searchToolsets: 'ツールセットを検索...',
    refresh: 'スキルを更新',
    refreshing: 'スキルを更新中',
    loading: '機能を読み込み中...',
    noSkillsTitle: 'スキルが見つかりません',
    noSkillsDesc: '検索を広げるか、別のカテゴリーを試してください。',
    noToolsetsTitle: 'ツールセットが見つかりません',
    noToolsetsDesc: '検索キーワードを広げてください。',
    noDescription: '説明はありません。',
    configured: '設定済み',
    needsKeys: 'キーが必要',
    visionModelHint:
      'ビジョンは補助モデル設定を使用します。画像対応モデルはそこで選択され、ここでプロバイダーごとに選ぶものではありません。',
    visionModelLink: '設定 → モデル でビジョンモデルを選択',
    toolsetsEnabled: (enabled, total) => `${enabled}/${total} ツールセットが有効`,
    configureToolset: label => `${label} を設定`,
    toggleToolset: (label, enabled) => `${label} ツールセットを${enabled ? 'オン' : 'オフ'}にする`,
    skillsLoadFailed: 'スキルの読み込みに失敗しました',
    toolsetsRefreshFailed: 'ツールセットの更新に失敗しました',
    skillEnabled: 'スキルを有効にしました',
    skillDisabled: 'スキルを無効にしました',
    toolsetEnabled: 'ツールセットを有効にしました',
    toolsetDisabled: 'ツールセットを無効にしました',
    appliesToNewSessions: name => `${name} は新しいセッションに適用されます。`,
    failedToUpdate: name => `${name} の更新に失敗しました`,
    sortMostUsed: '使用頻度順',
    sortAlpha: 'A–Z',
    sortMostUsedDesc: '↓ 使用頻度順',
    sortLeastUsedAsc: '↑ 使用頻度が低い順',
    enableAll: 'すべて有効化',
    disableAll: 'すべて無効化',
    disableUnused: '未使用を無効化',
    bulkUpdated: count => `${count} 件を新しいセッション向けに更新しました。`,
    bulkNoChange: '変更するものはありません。',
    usageCount: count => `${count} 回使用`,
    provenance: {
      agent: '学習済み',
      bundled: '組み込み',
      hub: 'ハブ'
    },
    emptyNoneFound: noun => `${noun} が見つかりません`,
    emptyNothingMatches: query => `「${query}」に一致するものはありません。`,
    emptyNoneAvailable: noun => `利用可能な ${noun} はまだありません。`,
    changesApplyNewSessions: '変更は新しいセッションに適用されます。',
    skillUpdated: 'スキルを更新しました',
    edit: '編集',
    lock: 'ロック',
    locked: 'ロック中',
    lockHint: 'ロック中はエージェントがこのスキルを変更できません。自分では引き続き編集できます。',
    unlockedHint: 'ロックすると、エージェントはこのスキルを変更できなくなります。自分では引き続き編集できます。',
    archive: 'アーカイブ',
    skillArchivedTitle: 'スキルをアーカイブしました',
    skillArchivedMessage: 'hermes curator restore で復元できます。',
    officialCatalog: 'インストール可能',
    officialPill: '公式'
  },

  starmap: {
    title: 'メモリグラフ',
    subtitle: (nodes, clusters) => `${clusters} カテゴリの ${nodes} スキル`,
    close: 'メモリグラフを閉じる',
    refresh: '更新',
    memory: 'メモリ',
    filterAll: 'すべて',
    filterUsed: '使用済み',
    filterLearned: '学習済み',
    viewGraph: 'グラフ',
    loadFailed: 'メモリグラフを読み込めませんでした',
    loading: '読み込み中…',
    emptyTitle: 'まだ学習はありません',
    emptyDesc: 'Hermes がスキルやメモリを蓄積すると、ここに表示されます。'
  },
  agents: {
    extendedTranscript: '詳細な実行ログ',
    transcriptTruncated: '最新の 16 KiB を表示',
    transcriptUnavailable: 'ライブログは利用できません',

    close: 'エージェントを閉じる',
    title: 'スポーンツリー',
    subtitle: '現在のターンのライブサブエージェントのアクティビティ。',
    emptyTitle: 'ライブサブエージェントはありません',
    emptyDesc: 'ターンで作業を委任すると、子エージェントの進捗状況がここにストリームされます。',
    running: '実行中',
    failed: '失敗',
    done: '完了',
    streaming: 'ストリーミング中',
    files: 'ファイル',
    moreFiles: count => `+${count} 件のファイル`,
    moreAgents: count => `ほか ${count} 件のエージェント`,
    queued: '待機中',
    waitingActivity: 'アクティビティ待ち',
    steer: '指示',
    steerPlaceholder: 'このサブエージェントへの指示',
    steerQueued: '次のチェックポイントで処理します',
    stopRequested: '停止を要求しました',
    requestRejected: 'サブエージェントが要求を受け付けませんでした',
    requestUnconfirmed: '送信を確認できませんでした。再送する前にサブエージェントの進捗を確認してください。',
    steerUnavailable:
      'このチャットを実行している Hermes ではサブエージェントを誘導できません。このチャットが動作している場所で更新してください。',
    stopUnavailable:
      'このチャットを実行している Hermes では個別のサブエージェントを停止できません。このチャットが動作している場所で更新するか、ターン全体を停止してください。',
    delegation: index => `委任 ${index}`,
    workers: count => `${count} ワーカー`,
    workersActive: count => `${count} アクティブ`,
    agentsCount: count => `${count} エージェント`,
    activeCount: count => `${count} アクティブ`,
    failedCount: count => `${count} 失敗`,
    toolsCount: count => `${count} ツール`,
    filesCount: count => `${count} ファイル`,
    updatedAgo: age => `${age} に更新`,
    ageNow: 'たった今',
    ageSeconds: seconds => `${seconds}秒前`,
    ageMinutes: minutes => `${minutes}分前`,
    ageHours: hours => `${hours}時間前`,
    ageDays: days => `${days}日前`,
    durationSeconds: seconds => `${seconds}秒`,
    durationMinutes: (minutes, seconds) => `${minutes}分 ${seconds}秒`,
    tokens: value => `${value} トーク`
  },

  commandCenter: {
    close: 'コマンドセンターを閉じる',
    paletteTitle: 'コマンドパレット',
    back: '戻る',
    searchPlaceholder: 'セッション、ビュー、アクションを検索',
    goTo: '移動',
    goToSession: 'セッションへ移動',
    branches: 'ブランチ',
    startInBranch: branch => `${branch} で新しい会話`,
    commandCenter: 'コマンドセンター',
    appearance: '外観',
    settings: '設定',
    allAgents: 'すべてのエージェント',
    agentLabel: 'エージェント',
    portalBilling: '請求とクレジットはポータルで管理されます',
    status: 'ステータス',
    troubleshooting: 'トラブルシューティング',
    logs: 'ログ',
    thisDevice: 'このデバイス',
    activeChats: 'アクティブなチャット',
    versionLabel: 'バージョン',
    changeTheme: 'テーマを変更',
    changeColorMode: 'カラーモードを変更…',
    pets: {
      title: 'ペット',
      placeholder: 'ペットを検索…',
      loading: 'petdex ギャラリーを読み込み中…',
      error: 'petdex ギャラリーに接続できません。',
      staleBackend: 'ペット機能を使うには Hermes を再起動してください。',
      empty: '一致するペットがありません。',
      turnOff: 'オフ',
      turnOn: 'オン',
      installed: 'インストール済み',
      generatedTag: '生成',
      adoptFailed: 'ペットを採用できませんでした。',
      toggleFailed: enabled => `ペットを${enabled ? 'オン' : 'オフ'}にできませんでした。`,
      noneAvailable: '利用可能なペットがありません。',
      otherConnection: machine =>
        `このチャットは${machine}で実行されています。ペットを変更するには${machine}に切り替えてください。`,
      unclearConnection:
        'このチャットがどのマシンで実行されているか特定できません。ペットを変更するには別のチャットを開いてください。',
      madeElsewhere: machine => `このペットは${machine}で作成されました。仕上げるには${machine}に切り替えてください。`
    },
    generatePet: {
      title: 'ペットを生成',
      placeholder: '生成するペットを説明…',
      promptHint: '説明を入力して Enter を押すと、4 つの見た目を生成します。',
      readyHint: 'Enter を押すと、説明から 4 つの見た目を生成します。',
      generate: '生成',
      generating: '生成中…',
      retry: '再試行',
      hatch: '孵化',
      spawning: 'スポーン中…',
      hatching: 'ペットを孵化しています…',
      hatchingSub: '命を吹き込んでいます…',
      hatched: '孵化しました！',
      hatchRow: (_state, done, total) => `フレームを描画中… ${done}/${total}`,
      hatchComposing: 'まとめています…',
      hatchSaving: 'もうすぐです…',
      namePlaceholder: 'ペットに名前を付ける',
      staleBackend: 'ペットを生成するには Hermes を更新してください。',
      backgroundHint: 'このウィンドウは閉じても大丈夫です。完了したら Hermes が通知します。',
      slowProviderHint: '数分かかることがあります',
      remix: 'リミックス',
      remixConfirmTitle: 'この見た目でリミックスしますか？',
      remixConfirmBody: 'これを起点に新しい候補を生成します。数分かかることがあります。',
      genericError: '生成に失敗しました。もう一度試すか、候補を選んでください。',
      referenceImageTooLarge: '参照画像が大きすぎます。16 MB 未満の画像を使ってください。',
      referenceImageInvalid: '参照画像を読み込めませんでした。PNG/JPG/WebP/GIF を試してください。',
      adopt: '迎え入れる',
      startOver: 'やり直す'
    },
    installTheme: {
      title: 'テーマをインストール…',
      pageTitle: 'テーマをインストール',
      placeholder: 'VS Code Marketplace を検索...',
      loading: 'Marketplace を検索中...',
      error: 'Marketplace に接続できませんでした。',
      empty: '一致するテーマがありません。',
      install: 'インストール',
      installing: 'インストール中...',
      installed: 'インストール済み',
      installs: count => `${count} 回インストール`
    },
    settingsFields: '設定フィールド',
    mcpServers: 'MCP サーバー',
    archivedChats: 'アーカイブ済みチャット',
    sections: { sessions: 'セッション', system: 'システム', usage: '使用状況' },
    nav: {
      newChat: { title: '新しいセッション', detail: '新しいセッションを開始' },
      settings: { title: '設定', detail: 'Hermes デスクトップを設定' },
      capabilities: { title: 'スキルとツール', detail: 'スキル、ツールセット、プロバイダーを有効化' },
      messaging: { title: 'メッセージング', detail: 'Telegram、Slack、Discord などを設定' },
      artifacts: { title: 'アーティファクト', detail: '生成された出力を閲覧' }
    },
    sectionEntries: {
      sessions: { title: 'セッションパネル', detail: 'セッションの検索、ピン留め、管理' },
      system: { title: 'システムパネル', detail: 'ゲートウェイのステータス、ログ、診断' },
      usage: { title: '使用状況パネル', detail: 'トークンとスキルの活動' }
    },
    providerNavigate: 'ナビゲート',
    providerSessions: 'セッション',
    refresh: '更新',
    refreshing: '更新中...',
    noResults: '一致する結果が見つかりません。',
    pinSession: 'セッションをピン留め',
    unpinSession: 'セッションのピン留めを解除',
    exportSession: 'セッションをエクスポート',
    deleteSession: 'セッションを削除',
    noSessions: 'セッションはまだありません。',
    gatewayRunning: 'メッセージングゲートウェイが実行中',
    gatewayStopped: 'メッセージングゲートウェイが停止中',
    hermesActiveSessions: (version, count) => `Hermes ${version} · アクティブセッション ${count}`,
    restartGateway: 'ゲートウェイを再起動',
    openBrowser: 'ブラウザを開く',
    gatewayRestartFailed: 'ゲートウェイの再起動に失敗しました。',
    sharedGatewayRestartTitle: '共有ゲートウェイを再起動しますか？',
    sharedGatewayRestartDescription: bots => `このデバイス上のすべてのボットが再接続します: ${bots}`,
    sharedGatewayRestartConfirm: 'すべて再起動',
    sharedGatewayRestarted: count => `共有ゲートウェイを再起動しました（${count} ボット）`,
    updateHermes: 'Hermes を更新',
    reloadWindow: 'ウィンドウを再読み込み',
    actionRunning: '実行中',
    actionDone: '完了',
    actionFailed: '失敗',
    actionStartedWaiting: 'アクションが開始されました。ステータスを待機中...',
    loadingStatus: 'ステータスを読み込み中...',
    recentLogs: '最近のログ',
    logSearchPlaceholder: 'ログ行を検索…',
    noLogs: 'ログはまだ読み込まれていません。',
    days: count => `${count}日`,
    statSessions: 'セッション',
    statApiCalls: 'API コール',
    statTokens: 'トークン入力/出力',
    loadingUsage: '使用状況を読み込み中...',
    noUsage: period => `過去 ${period} 日間に使用履歴がありません。`,
    retry: '再試行',
    dailyTokens: '日別トークン',
    input: '入力',
    output: '出力',
    noDailyActivity: '日別アクティビティがありません。',
    topModels: 'よく使うモデル',
    noModelUsage: 'モデルの使用履歴はまだありません。',
    topSkills: 'よく使うスキル',
    noSkillActivity: 'スキルのアクティビティはまだありません。',
    actions: count => `${count} アクション`,
    maintenance: {
      debugShare: 'デバッグ共有',
      debugShareDesc:
        '完全なログを含むデバッグバンドルを Nous チームに非公開で送信します（公開ペーストではありません。14 日後に自動削除）',
      debugShareConfirm: 'デバッグレポートを Nous チームに非公開で送信しますか？',
      debugShareConfirmDesc:
        'デバッグバンドルを公開ペーストではなく Nous の内部ストレージにアップロードします。システム情報（OS、Python と Hermes のバージョン、プロバイダー、設定済みの API キーの種類。キーそのものは含みません）と、エージェント/Hermes サービス/デスクトップの完全なログ（各最大 512 KB。更新ログがあればそれも含む）が含まれ、会話の内容、ツールの出力、ファイルパスが含まれている可能性があります。シークレットはアップロード前に伏せ字にされます。閲覧できるのは Nous のスタッフと許可された Discord モデレーターのみで、14 日後に自動削除されます。',
      debugShareSend: 'Nous に送信',
      debugShareRunning: 'Nous に送信中...',
      debugShareSent: 'Nous チームに非公開で送信しました',
      debugShareSentDesc:
        'このリンクを開けるのは Nous のスタッフのみです。サポートスレッドでリンクまたは参照 ID を共有してください。バンドルは 14 日後に自動削除されます。',
      debugShareViewLink: 'スタッフ用リンク',
      debugShareReference: '参照 ID',
      debugShareFailed: 'デバッグ共有に失敗しました',
      debugShareBackendTooOld:
        '送信されていません：接続先の Hermes が古いため、非公開のデバッグ共有に対応していません。そのマシンで Hermes を更新してから、もう一度お試しください。',
      copyLink: 'リンクをコピー',
      linkCopied: 'リンクをコピーしました',
      copyId: 'ID をコピー',
      idCopied: '参照 ID をコピーしました'
    }
  },

  messaging: {
    sections: { setUp: '設定済み', notSetUp: '未設定' },
    manage: '管理',
    setUp: '設定',
    filter: 'フィルター',
    filterShow: '表示',
    clearSearch: '検索をクリア',
    waitingChip: count => `${count} 件待機中`,
    turnOn: name => `${name} をオンにする`,
    noChanges: '保存する変更はありません',
    emptyTitle: 'メッセージングプラットフォームが見つかりません',
    emptyQuery: query => `「${query}」に一致するプラットフォームはありません。`,
    emptyBody: '別の検索語またはフィルターをお試しください。',
    catalog: {
      sectionTitle: 'インストール可能',
      badges: { official: '公式', verified: '検証済み' },
      notInstalled: '未インストール',
      intro: (name: string) =>
        `${name} は Hermes カタログのプラグインです。インストールすると有効になり、ここで認証情報を入力できます。`,
      disclosure: '開示:',
      install: 'インストール',
      installing: 'インストール中…',
      installed: (name: string) => `${name} をインストールしました`,
      installedDetail: '認証情報を入力して接続してください。',
      installFailed: (name: string) => `${name} をインストールできませんでした`,
      lazyOff:
        'プラグインの自動インストールがオフ (security.allow_lazy_installs) のため、ここからはインストールしません。',
      pluginNeedsPackage: module =>
        `このプラグインには Python パッケージ ${module} が必要ですが、インストールされていません。プラグインを更新または再インストールしてから、ゲートウェイを再起動してください。`,
      pluginNotLoaded: 'このプラグインを読み込めませんでした。原因はゲートウェイのログを確認してください。',
      runCommand: 'ターミナルでインストール:'
    },
    search: 'メッセージングを検索...',
    statusFilter: {
      all: 'すべて',
      bad: 'エラー',
      good: '接続済み',
      muted: '非アクティブ',
      warn: '要対応'
    },
    loading: 'メッセージングプラットフォームを読み込み中...',
    loadFailed: 'メッセージングプラットフォームの読み込みに失敗しました',
    states: {
      connected: '接続済み',
      connecting: '接続中',
      disabled: '無効',
      fatal: 'エラー',
      gateway_stopped: 'メッセージングゲートウェイが停止中',
      not_configured: '設定が必要',
      pending_restart: '再起動が必要',
      retrying: '再試行中',
      startup_failed: '起動失敗'
    },
    unknown: '不明',
    hintPendingRestart: 'この変更を適用するにはステータスバーからゲートウェイを再起動してください。',
    sharedListenerUrl: '共有ゲートウェイのリスナーで提供中:',
    hintGatewayStopped: 'ステータスバーからゲートウェイを起動して接続してください。',
    restartNeeded: '保存しました。新しい設定を反映するにはメッセージングゲートウェイを再起動してください。',
    restartNow: '今すぐ再起動',
    restarting: '再起動中…',
    restartFailedManual: 'ゲートウェイの再起動に失敗しました。手動で再起動し、ゲートウェイのログを確認してください。',
    relayLink: {
      title: 'Team Gateway',
      badge: 'ボットトークン不要',
      intro: (platform: string) =>
        `${platform} は共有の Hermes ボット経由でこのエージェントに届きます。${platform} アカウントをリンクし、ボットにメッセージを送るとエージェントと話せます。`,
      link: (platform: string) => `${platform} をリンク`,
      linkAnother: (platform: string) => `別の ${platform} アカウントをリンク`,
      linkedAccounts: 'リンク済みアカウント',
      unlink: 'リンク解除',
      unlinkFailed: 'アカウントのリンクを解除できませんでした',
      unlinkConfirmTitle: 'このアカウントのリンクを解除しますか？',
      unlinkConfirmDesc: (account, platform) =>
        `${account} は再度リンクするまで ${platform} で Hermes にメッセージを送れなくなります。`,
      stepOpen: (platform: string) => `1. スマートフォンでコードを読み取るか、${platform} でボットを開きます。`,
      stepSend: '2. リンクしたいアカウントから、ボットに次のメッセージを送ります:',
      open: (platform: string) => `${platform} を開く`,
      copy: 'メッセージをコピー',
      copied: 'コピーしました',
      copyFailed: (command: string) => `コピーできませんでした。${command} と入力してください。`,
      waiting: 'ボットがメッセージを受け取るのを待っています。コードは1回だけ使えます。',
      linked: (platform: string) =>
        `${platform} アカウントをリンクしました。ボットにメッセージを送るとエージェントと話せます。`,
      expired: 'コードは使われる前に期限切れになりました。新しいコードを取得してもう一度お試しください。',
      refused: (platform: string) =>
        `${platform} がリンクを拒否しました。新しいコードを取得してもう一度お試しください。`,
      qrAlt: (platform: string) => `共有 ${platform} ボットの QR コード`,
      managed: 'Team Gateway が管理',
      managedNote: (platform: string) =>
        `このインスタンスではメッセージを Team Gateway が扱うため、ゲートウェイは起動のたびに ${platform} の直接接続をオフにします。リレーと併用するには、ゲートウェイの環境に GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true を設定してください（直接接続があるとインスタンスがゼロまでスケールダウンできず、メッセージが二重に届くことがあります）。`,
      managedIntro: 'このエージェントのアカウントは Nous Portal からリンクします。',
      openPortal: 'Nous Portal でアカウントをリンク',
      noNewAccount: (platform: string) =>
        `コードは無効になり、新しいアカウントは表示されませんでした。${platform} アカウントが一覧にない場合は、新しいコードを取得してもう一度お試しください。`
    },
    telegramQr: {
      title: 'Telegram ボットの接続方法を選択',
      subtitle: 'どちらの方法でも、あなたが管理するボットを接続し、資格情報はこの Hermes にのみ保存されます。',
      quickSetup: 'クイックセットアップ',
      recommended: '推奨',
      quickHelp:
        'QR コードをスキャンして Telegram で確認します。Hermes がボットを作成し、あなたの Telegram ユーザー ID を自動検出します。',
      createWithQr: 'QR で作成',
      starting: '開始中…',
      replaceWarning:
        'Telegram の資格情報はすでに設定されています。保存すると新しい QR セットアップまたはトークンが現在のボットを置き換えます。',
      scanHint: 'スマートフォンの Telegram アプリでスキャンするか、このコンピューターでリンクを開いてください。',
      waiting: 'Telegram を待機中…',
      expiresIn: remaining => `有効期限: ${remaining}`,
      expired: '期限切れ',
      openTelegram: 'Telegram を開く',
      ready: 'ボットを作成しました',
      allowedUsers: '許可ユーザー',
      ownerDetected: '所有者を検出',
      addAtLeastOne: 'Telegram ユーザー ID を 1 つ以上追加してください。',
      userIdPlaceholder: 'Telegram ユーザー ID',
      add: '追加',
      numericOnly: 'Telegram ユーザー ID は数字で入力してください。',
      saveAndRestart: '保存して再起動',
      applying: '保存中…',
      pairingExpired: 'Telegram のペアリングが期限切れです。新しい QR セットアップを開始してください。',
      stillWaiting: detail => `Telegram を待機中。エラー後に再試行: ${detail}`,
      savedRestarting: 'Telegram を保存しました。ゲートウェイを再起動中…',
      savedRestartFailed: detail => `Telegram を保存しましたが、ゲートウェイの再起動に失敗しました${detail}`
    },
    credentialsSet: '認証情報を設定しました',
    needsSetup: '設定が必要',
    gatewayStopped: 'メッセージングゲートウェイが停止中',
    getCredentials: '認証情報を取得',
    openSetupGuide: 'セットアップガイドを開く',
    required: '必須',
    recommended: '推奨',
    advanced: count => `詳細設定 (${count})`,
    noTokenNeeded:
      'このプラットフォームはここでトークンが必要ありません。上のセットアップガイドを使用してから、以下で有効にしてください。',
    enabled: '有効',
    disabled: '無効',
    unsavedChanges: '未保存の変更',
    saving: '保存中...',
    saveChanges: '変更を保存',
    saved: '保存しました',
    replaceValue: '現在の値を置き換え',
    openDocs: 'ドキュメントを開く',
    clearField: key => `${key} をクリア`,
    clearConfirmTitle: key => `${key} をクリアしますか？`,
    clearConfirmDesc: platform =>
      `${platform} からこの保存済みの値が削除されます。元に戻すには再度貼り付けてください。`,
    addListEntry: '追加',
    removeListEntry: '削除',
    listEntryPlaceholder: 'ID を入力',
    enableAria: name => `${name} を有効にする`,
    disableAria: name => `${name} を無効にする`,
    platformEnabled: name => `${name} を有効にしました`,
    platformDisabled: name => `${name} を無効にしました`,
    restartToApply: 'この変更はゲートウェイの再起動後に有効になります。',
    setupSaved: name => `${name} の設定を保存しました`,
    restartToReconnect: '新しい認証情報はゲートウェイの再起動後に有効になります。',
    appliedLive: '実行中のゲートウェイに適用されました。',
    connectingLive: '実行中のゲートウェイが新しい認証情報で接続しています。',
    keyCleared: key => `${key} をクリアしました`,
    setupUpdated: name => `${name} の設定が更新されました。`,
    failedUpdate: name => `${name} の更新に失敗しました`,
    failedSave: name => `${name} の保存に失敗しました`,
    failedClear: key => `${key} のクリアに失敗しました`,
    fieldCopy: {
      TELEGRAM_BOT_TOKEN: {
        label: 'ボットトークン',
        help: '@BotFather でボットを作成し、表示されたトークンを貼り付けてください。',
        placeholder: 'Telegram ボットトークンを貼り付け'
      },
      TELEGRAM_ALLOWED_USERS: {
        label: '許可する Telegram ユーザー ID',
        help: '推奨。@userinfobot の数値 ID（1 欄に 1 件）。設定しないと誰でもボットに DM できます。'
      },
      TELEGRAM_PROXY: { label: 'プロキシ URL', help: 'Telegram がブロックされているネットワークでのみ必要です。' },
      DISCORD_BOT_TOKEN: {
        label: 'ボットトークン',
        help: 'Discord Developer Portal でアプリケーションを作成し、ボットを追加してからトークンを貼り付けてください。'
      },
      DISCORD_ALLOWED_USERS: {
        label: '許可する Discord ユーザー ID',
        help: '推奨。Discord ユーザー ID（1 欄に 1 件）。'
      },
      DISCORD_REPLY_TO_MODE: { label: '返信スタイル', help: 'first、all、または off。' },
      DISCORD_ALLOW_ALL_USERS: {
        label: 'すべての Discord ユーザーを許可',
        help: '開発用のみ。true にすると、許可リストなしで誰でもボットに DM できます。'
      },
      DISCORD_HOME_CHANNEL: {
        label: 'ホームチャンネル ID',
        help: 'ボットがプロアクティブなメッセージを送信するチャンネル（Cron 出力、リマインダー）。'
      },
      DISCORD_HOME_CHANNEL_NAME: {
        label: 'ホームチャンネル名',
        help: 'ログやステータス出力でのホームチャンネルの表示名。'
      },
      BLUEBUBBLES_ALLOW_ALL_USERS: {
        label: 'すべての iMessage ユーザーを許可',
        help: 'true にすると BlueBubbles の許可リストをスキップします。'
      },
      MATTERMOST_ALLOW_ALL_USERS: { label: 'すべての Mattermost ユーザーを許可' },
      MATTERMOST_HOME_CHANNEL: { label: 'ホームチャンネル' },
      QQ_ALLOW_ALL_USERS: { label: 'すべての QQ ユーザーを許可' },
      QQBOT_HOME_CHANNEL: {
        label: 'QQ ホームチャンネル',
        help: 'Cron 配信のデフォルトチャンネルまたはグループ。'
      },
      QQBOT_HOME_CHANNEL_NAME: { label: 'QQ ホームチャンネル名' },
      SLACK_BOT_TOKEN: {
        label: 'Slack ボットトークン',
        help: 'Slack アプリをインストール後、OAuth & Permissions のボットトークンを使用してください。',
        placeholder: 'Slack ボットトークンを貼り付け'
      },
      SLACK_APP_TOKEN: {
        label: 'Slack アプリトークン',
        help: 'Socket Mode に必要なアプリレベルのトークンを使用してください。',
        placeholder: 'Slack アプリトークンを貼り付け'
      },
      SLACK_ALLOWED_USERS: {
        label: '許可する Slack ユーザー ID',
        help: '推奨。Slack ユーザー ID（1 欄に 1 件）。'
      },
      MATTERMOST_URL: { label: 'サーバー URL', placeholder: 'https://mattermost.example.com' },
      MATTERMOST_TOKEN: { label: 'ボットトークン' },
      MATTERMOST_ALLOWED_USERS: {
        label: '許可するユーザー ID',
        help: '推奨。Mattermost ユーザー ID（1 欄に 1 件）。'
      },
      MATRIX_HOMESERVER: { label: 'ホームサーバー URL', placeholder: 'https://matrix.org' },
      MATRIX_ACCESS_TOKEN: { label: 'アクセストークン' },
      MATRIX_USER_ID: { label: 'ボットユーザー ID', placeholder: '@hermes:example.org' },
      MATRIX_ALLOWED_USERS: {
        label: '許可する Matrix ユーザー ID',
        help: '推奨。@user:server 形式のユーザー ID（1 欄に 1 件）。'
      },
      SIGNAL_HTTP_URL: {
        label: 'Signal ブリッジ URL',
        placeholder: 'http://127.0.0.1:8080',
        help: '実行中の signal-cli REST ブリッジの URL。'
      },
      SIGNAL_ACCOUNT: { label: '電話番号', help: 'signal-cli ブリッジに登録した番号。' },
      SIGNAL_ALLOWED_USERS: {
        label: '許可する Signal ユーザー',
        help: '推奨。Signal 識別子（1 欄に 1 件）。'
      },
      WHATSAPP_ENABLED: {
        label: 'WhatsApp ブリッジを有効にする',
        help: '以下のトグルで自動的に設定されます。必要な場合を除いてそのままにしてください。'
      },
      WHATSAPP_MODE: { label: 'ブリッジモード' },
      WHATSAPP_ALLOWED_USERS: {
        label: '許可する WhatsApp ユーザー',
        help: '推奨。電話番号または WhatsApp ID（1 欄に 1 件）。'
      }
    },
    platformIntro: {}
  },

  profiles: {
    close: 'プロファイルを閉じる',
    nameHint: '小文字、数字、ハイフン、アンダースコア。文字または数字で始める必要があります。',
    title: 'プロファイル',
    count: count => `${count} プロファイル`,
    search: 'プロファイルを検索...',
    loading: 'プロファイルを読み込み中...',
    newProfile: '新しいプロファイル',
    importProfile: 'プロファイルをインポート…',
    exportProfile: 'プロファイルをエクスポート…',
    imported: 'プロファイルをインポートしました',
    importLeftOut: '共有された config.yaml からコピーしなかった設定（必要なら自分で設定してください）',
    exported: 'プロファイルをエクスポートしました',
    failedImport: 'プロファイルのインポートに失敗しました',
    failedExport: 'プロファイルのエクスポートに失敗しました',
    exportNeedsHost: name =>
      `ブラウザーではプロファイルのアーカイブを保存できません。Hermes ホストで次を実行してください: hermes profile export ${name}`,
    allProfiles: 'すべてのプロファイル',
    showAllProfiles: 'すべてのプロファイルを表示',
    notServedHere: 'ここでは提供されていません',
    switchToProfile: name => `${name} に切り替え`,
    switchToConnection: name => `${name} に切り替え`,
    switchConnectionFailed: name => `${name} に接続できませんでした`,
    manageProfiles: 'プロファイルを管理…',
    fleet: {
      localDevice:
        'このデバイス（ローカルバックエンド — Hermes が無ければインストールし、あれば新しいセッションを開きます）',
      installDeviceTitle: 'このデバイスに Hermes をインストールしますか？',
      installDeviceDesc:
        'Hermes をローカルにインストールしてから、このコンピュータで新しいセッションを開きます。確認するまでインストールは始まりません。',
      installDeviceConfirm: 'ローカルにインストール',
      connectExistingInstead: '代わりに既存環境へ接続'
    },
    remoteOverride: {
      menuItem: 'リモートホストに接続…',
      badge: (host: string) => `${host} で実行中`,
      runHere: 'このコンピューターで実行…',
      sandboxed: 'サンドボックス化',
      title: (profile: string) => `${profile} をリモートホストに接続`,
      description: 'このプロファイルのセッションは、このパソコンではなく指定したリモートの Hermes で実行されます。',
      urlLabel: 'リモートアドレス',
      urlPlaceholder: 'https://hermes.example.com',
      urlInvalid: 'http:// または https:// で始まる完全なアドレスを入力してください',
      tokenLabel: 'アクセストークン',
      tokenPlaceholder: 'リモートのセッショントークンを貼り付け',
      tokenSavedHint: 'トークンは保存済みです。空欄のままにすると保持されます。',
      plainTextOptIn:
        'このパソコンには安全な鍵ストレージがないため、トークンは暗号化されずにディスクへ保存されます。それでも保存する。',
      collisionWarning: (label: string) =>
        `「${label}」という名前のゲートウェイが設定に既に存在します。このプロファイル接続は別物であり、それを変更しません。`,
      confirmTitle: 'このプロファイルをリモートホストに接続しますか？',
      confirmNote: (profile: string, host: string) =>
        `${profile} の新しいチャットは ${host} で実行されます。コマンドの実行やファイルの読み取りはこのパソコンではなくそのコンピュータで行われます。信頼できるホストにのみ接続してください。`,
      confirmBack: '戻る',
      connect: '接続',
      connecting: '接続中…',
      disconnect: 'リモート接続を解除',
      savedTitle: 'プロファイルを接続しました',
      savedMessage: (profile: string, host: string) => `${profile} は ${host} で実行されます`,
      removedTitle: 'リモート接続を解除しました',
      removedMessage: (profile: string) => `${profile} はこのパソコンで実行されます`,
      removeFailed: 'リモート接続を解除できませんでした',
      authFailedTitle: 'リモートホストが保存済みトークンを拒否しました',
      authFailedMessage: (profile: string, host: string) =>
        `${host} が ${profile} 用に保存されたトークンを拒否しました。リモート側で変更された可能性があります。`,
      updateToken: '新しいトークンを入力…'
    },
    actions: 'アクション',

    color: 'カラー…',
    colorFor: 'カラー',
    openInNewWindow: '新しいウィンドウで開く',
    setAsDefault: 'デフォルトに設定',
    defaultProfile: 'デフォルトのプロファイル',
    defaultSet: name => `${name} をデフォルトに設定しました`,
    defaultDescription: 'Hermes の起動時と新しいチャットに使用します。既存のセッションのプロファイルは変わりません。',
    failedSetDefault: 'デフォルトのプロファイルを設定できませんでした',
    setColor: color => `カラー ${color} に設定`,
    autoColor: '自動',
    noProfiles: 'プロファイルが見つかりません。',
    selectPrompt: '詳細を表示するにはプロファイルを選択してください。',
    refresh: 'プロファイルを更新',
    refreshing: 'プロファイルを更新中',
    default: 'デフォルト',
    skills: count => `${count} スキル`,
    env: 'env',
    defaultBadge: 'デフォルト',
    rename: '名前を変更',
    renameMenu: '名前を変更…',
    exportMenu: 'エクスポート…',
    editSoul: 'SOUL.md を編集…',
    copySetup: 'セットアップをコピー',
    copying: 'コピー中...',
    modelLabel: 'モデル',
    skillsLabel: 'スキル',
    notSet: '未設定',
    soulDesc: 'このプロファイルに組み込まれたシステムプロンプトとペルソナの指示。',
    soulMissing:
      'このプロファイルにはまだ SOUL.md がありません。下に指示を入力して保存すると作成できます。config.yaml のペルソナ設定は別途管理されます。',
    soulOptional: '省略可能',
    soulPlaceholder: mode =>
      `このプロファイルのシステムプロンプト / ペルソナ。\n空欄のままにすると ${mode} のデフォルトを使用します。`,
    soulPlaceholderCloned: 'クローン済み',
    soulPlaceholderEmpty: '空',
    unsavedChanges: '未保存の変更',
    loadingSoul: 'SOUL.md を読み込み中...',
    emptySoul: '空の SOUL.md — ペルソナの記述を始めてください...',
    saving: '保存中...',
    saveSoul: 'SOUL を保存',
    deleteTitle: 'プロファイルを削除しますか？',
    deleteDescPrefix: 'これにより ',
    deleteDescMid: ' が削除され、その ',
    deleteDescSuffix: ' ディレクトリが削除されます。この操作は元に戻せません。',
    deleting: '削除中...',
    createDesc: 'プロファイルは独立した Hermes 環境です：設定、スキル、SOUL.md が別々になります。',
    nameLabel: '名前',
    cloneFrom: '複製元',
    cloneFromNone: 'なし（空）',
    cloneFromDesc: '選択したプロファイルから設定、スキル、SOUL.md をコピーします。',
    cloneFromDefault: 'デフォルトプロファイルから設定を複製',
    cloneFromDefaultDesc: 'デフォルトプロファイルから設定、スキル、SOUL.md をコピーします。',
    invalidName: hint => `無効なプロファイル名。${hint}`,
    nameRequired: '名前は必須です',
    creating: '作成中...',
    createAction: 'プロファイルを作成',
    renameTitle: 'プロファイルの名前を変更',
    renameDescPrefix: '名前を変更するとプロファイルディレクトリと ',
    renameDescSuffix: ' 内のラッパースクリプトが更新されます。',
    newNameLabel: '新しい名前',
    renaming: '名前を変更中...',
    created: '作成しました',
    renamed: '名前を変更しました',
    deleted: '削除しました',
    setupCopied: 'セットアップコマンドをコピーしました',
    soulSaved: 'SOUL.md を保存しました',
    failedLoad: 'プロファイルの読み込みに失敗しました',
    failedDelete: 'プロファイルの削除に失敗しました',
    failedCopy: 'セットアップコマンドのコピーに失敗しました',
    failedLoadSoul: 'SOUL.md の読み込みに失敗しました',
    unfinishedDelete: '削除が完了していません',
    failedSaveSoul: 'SOUL.md の保存に失敗しました',
    failedCreate: 'プロファイルの作成に失敗しました',
    failedRename: 'プロファイルの名前変更に失敗しました'
  },

  modelAssignment: {
    saveFailed: 'Hermes はモデルの変更を保存しませんでした。',
    confirmTitle: 'モデル選択の警告',
    confirmDetail: 'このトレードオフを受け入れる場合のみ確認してください。',
    confirmAction: '確認',
    declined: 'モデル変更をキャンセルしました — データ学習ティアの警告を拒否しました。'
  },

  cron: {
    control: jaCronControl,
    close: 'Cron を閉じる',
    title: 'スケジュール済みジョブ',
    count: count => `${count} 件のジョブ`,
    search: 'Cron ジョブを検索...',
    loading: 'Cron ジョブを読み込み中...',
    states: {
      enabled: '有効',
      scheduled: 'スケジュール済み',
      running: '実行中',
      paused: '一時停止中',
      disabled: '無効',
      error: 'エラー',
      completed: '完了'
    },
    deliveryLabels: {
      local: 'このデスクトップ',
      inbox: '受信トレイ',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'メール'
    },
    scheduleLabels: {
      daily: '毎日',
      weekdays: '平日',
      weekly: '毎週',
      monthly: '毎月',
      hourly: '毎時',
      'every-15-minutes': '15 分ごと',
      custom: 'カスタム'
    },
    scheduleHints: {
      daily: '毎日午前 9:00',
      weekdays: '月曜日から金曜日の午前 9:00',
      weekly: '毎週月曜日午前 9:00',
      monthly: '毎月 1 日午前 9:00',
      hourly: '毎時 0 分',
      'every-15-minutes': '15 分ごと',
      custom: 'Cron 構文または自然言語'
    },
    days: {
      '0': '日曜日',
      '1': '月曜日',
      '2': '火曜日',
      '3': '水曜日',
      '4': '木曜日',
      '5': '金曜日',
      '6': '土曜日',
      '7': '日曜日'
    },
    dayFallback: value => `${value}日`,
    everyDayAt: time => `毎日 ${time} に`,
    weekdaysAt: time => `平日 ${time} に`,
    everyDayOfWeekAt: (day, time) => `毎週 ${day} ${time} に`,
    monthlyOnDayAt: (dayOfMonth, time) => `毎月 ${dayOfMonth} 日 ${time} に`,
    topOfHour: '毎時 0 分',
    everyHourAt: minute => `毎時 :${minute} に`,
    newCron: '新しい Cron',
    emptyDescNew:
      'Cron 式でプロンプトを実行するスケジュールを設定します。Hermes が実行して、選択した宛先に結果を送信します。',
    emptyDescSearch: '検索キーワードを広げてください。',
    emptyTitleNew: 'スケジュールされたジョブがまだありません',
    emptyTitleSearch: '一致なし',
    last: '前回',
    next: '次回',
    noRuns: 'まだ実行されていません',
    queuedRun: '待機中の実行',
    manage: '管理',
    showRuns: '実行履歴を表示',
    hideRuns: '実行履歴を隠す',
    runHistory: '実行履歴',

    actionsTitle: 'Cron ジョブのアクション',
    resume: '再開',
    pause: '一時停止',
    resumeTitle: '再開',
    pauseTitle: '一時停止',
    triggerNow: '今すぐ実行',
    edit: 'Cron を編集',
    deleteTitle: 'Cron ジョブを削除しますか？',
    deleteDescPrefix: 'これにより ',
    deleteDescSuffix: ' が完全に削除され、即座に実行が停止されます。',
    deleting: '削除中...',
    resumed: 'Cron を再開しました',
    paused: 'Cron を一時停止しました',
    triggered: 'Cron をトリガーしました',
    deleted: 'Cron を削除しました',
    created: 'Cron を作成しました',
    updated: 'Cron を更新しました',
    failedLoad: 'Cron ジョブの読み込みに失敗しました',
    failedUpdate: 'Cron ジョブの更新に失敗しました',
    failedTrigger: 'Cron ジョブのトリガーに失敗しました',
    failedDelete: 'Cron ジョブの削除に失敗しました',
    failedSave: 'Cron ジョブの保存に失敗しました',
    editTitle: 'Cron ジョブを編集',
    createTitle: '新しい Cron ジョブ',
    editDesc: 'スケジュール、プロンプト、または配信先を更新します。変更は次回の実行時に適用されます。',
    createDesc:
      'プロンプトを自動実行するスケジュールを設定します。Cron 構文または「15 分ごと」などのフレーズを使用します。',
    nameLabel: '名前',
    namePlaceholder: '例: 日次サマリー',
    promptLabel: 'プロンプト',
    scriptLabel: 'スクリプト',
    scriptBadge: 'スクリプト',
    promptPlaceholder: '実行ごとにエージェントが行う内容は？',
    frequencyLabel: '頻度',
    deliverLabel: '配信先',
    deliverNeedsHomeChannel: '先にホームチャンネルを設定してください',
    modelLabel: 'モデル',
    modelDefault: 'デフォルト（グローバルモデル）',
    customScheduleLabel: 'カスタムスケジュール',
    customPlaceholder: '0 9 * * * または weekdays at 9am',
    customHint: 'Cron 式、または「every hour」「weekdays at 9am」のようなフレーズ。',
    optional: '省略可能',
    promptRequired: 'プロンプトは必須です。',
    promptScheduleRequired: 'プロンプトとスケジュールは必須です。',
    scheduleRequired: 'スケジュールは必須です。',
    scriptOnlyEditHint: 'スクリプトのみのジョブ（AI プロンプトなし）。ジョブ ID:',
    saveChanges: '変更を保存',
    createAction: 'Cron を作成',
    tabs: {
      jobs: 'ジョブ',
      blueprints: 'ブレーンプリント'
    },
    blueprints: {
      tab: 'ブレーンプリント',
      startFrom: '開始点',
      custom: 'カスタム',
      subtitle: 'すぐに使える自動化',
      dialogDesc: '詳細を入力してスケジュールします。',
      scheduleIt: 'スケジュールする',
      scheduling: 'スケジュール中...',
      scheduled: 'ブレーンプリントをスケジュールしました',
      loading: 'ブレーンプリントを読み込み中...',
      failedLoad: 'ブレーンプリントの読み込みに失敗しました',
      emptyTitle: '利用できるブレーンプリントはありません',
      emptyDesc: 'このバックエンドで利用できる自動化ブレーンプリントはありません。'
    }
  },

  artifacts: {
    search: 'アーティファクトを検索...',
    refresh: 'アーティファクトを更新',
    refreshing: 'アーティファクトを更新中',
    indexing: '最近のセッションのアーティファクトをインデックス中',
    tabAll: 'すべて',
    tabImages: '画像',
    tabFiles: 'ファイル',
    tabLinks: 'リンク',
    noArtifactsTitle: 'アーティファクトが見つかりません',
    noArtifactsDesc: 'セッションで生成された画像やファイルの出力がここに表示されます。',
    failedLoad: 'アーティファクトの読み込みに失敗しました',
    openFailed: '開くことができませんでした',
    itemsImage: '画像',
    itemsLink: 'リンク',
    itemsFile: 'ファイル',
    itemsGeneric: '項目',
    zero: '0',
    rangeOf: (start, end, total) => `${total} 件中 ${start}-${end}`,
    goToPage: (itemLabel, page) => `${itemLabel} ページ ${page} に移動`,
    colTitleLink: 'リンクタイトル',
    colTitleFile: '名前',
    colTitleDefault: 'タイトル / 名前',
    colLocationLink: 'URL',
    colLocationFile: 'パス',
    colLocationDefault: '場所',
    colSession: 'セッション',
    kindImage: '画像',
    kindFile: 'ファイル',
    kindLink: 'リンク',
    chat: 'チャット',
    copyUrl: 'URL をコピー',
    copyPath: 'パスをコピー'
  },

  artifactCard: {
    kind: { code: 'コード', html: 'インタラクティブページ', svg: 'グラフィック' },
    generating: lines => `生成中… ${lines} 行`,
    versionBadge: count => `${count} 個のバージョン`,
    open: '開く'
  },

  artifactPreview: {
    versionOf: (current, total) => `${total} 中 v${current}`,
    olderVersion: '前のバージョン',
    newerVersion: '次のバージョン',
    latest: '最新',
    copyContent: 'コンテンツをコピー',
    download: 'ダウンロード',
    openInBrowser: 'ブラウザで開く',
    openInBrowserFailed: 'ブラウザで開けませんでした',
    missingTitle: 'アーティファクトを利用できません',
    missingBody: 'このアーティファクトはローカルレジストリに存在しません。'
  },

  sidebar: {
    profileRail: 'プロファイルバー',
    markAllRead: 'すべて既読にする',
    filter: {
      grouping: 'グループ化',
      ordering: '並び替え',
      show: '表示',
      filters: 'フィルター',
      status: 'ステータス',
      pullRequest: 'プルリクエスト',
      profile: 'プロファイル',
      project: 'プロジェクト',
      archived: 'アーカイブ',
      source: 'ソース',
      hideMessagingChats: 'メッセージングチャットを非表示',
      messagingChatsHidden: 'メッセージングチャットを非表示中',
      resetToDefaults: 'デフォルトに戻す',
      expandAll: 'すべて展開',
      collapseAll: 'すべて折りたたむ',
      inboxStyle: '受信トレイスタイル',
      updated: '更新',
      created: '作成',
      tokens: 'トークン',
      manual: '手動',
      preview: 'プレビュー',
      pr: 'PR',
      needsInput: '入力待ち',
      working: '実行中',
      unread: '未読',
      draft: '下書き',
      idle: 'アイドル',
      open: 'オープン',
      merged: 'マージ済み',
      closed: 'クローズ済み',
      noPR: 'PRなし'
    },
    gatewayGroups: {
      grouping: 'ゲートウェイとプロファイル',
      rename: 'グループ名を変更',
      aliasLabel: '表示名',
      aliasHint: '表示名のみ変更します。ゲートウェイ名とプロファイル名は変わりません。',
      resetName: '名前をリセット',
      moveUp: '上に移動',
      moveDown: '下に移動',
      reorder: 'グループを並べ替え',
      actions: 'グループの操作'
    },
    nav: {
      'new-session': '新しいセッション',
      capabilities: 'スキルとツール',
      messaging: 'メッセージング',
      artifacts: 'アーティファクト',
      cron: 'スケジュール済みジョブ',
      inbox: '受信トレイ'
    },
    searchAria: 'セッションを検索',
    searchPlaceholder: 'セッションを検索…',
    clearSearch: '検索をクリア',
    noMatch: query => `"${query}" に一致するセッションがありません。`,
    results: '結果',
    pinned: 'ピン留め',
    resizePinned: 'ピン留めのサイズを変更（ダブルクリックでリセット）',
    resizeGroupChats: 'グループチャットのサイズを変更（ダブルクリックでリセット）',
    hidePinnedDetails: 'プロファイルとゲートウェイを隠す',
    showPinnedDetails: 'プロファイルとゲートウェイを表示',
    sessions: 'セッション',
    terminal: 'ターミナル',
    files: 'ファイル',
    review: 'レビュー',
    logs: 'ログ',
    cronJobs: 'Cronジョブ',
    groupAriaGrouped: 'セッションを単一リストとして表示',
    groupAriaUngrouped: 'ワークスペースごとにセッションをグループ化',
    showProjects: 'プロジェクトを表示',
    showSessions: 'セッションを表示',
    groupTitleGrouped: 'セッションのグループ化を解除',
    groupTitleUngrouped: 'ワークスペースでグループ化',
    allPinned: 'ここにあるものはすべてピン留めされています。チャットのピン留めを解除すると最近のものに表示されます。',
    shiftClickHint: 'Shift クリックでピン留め · ドラッグで並べ替え',
    noWorkspace: 'ワークスペースなし',
    projectEmpty: 'セッションはまだありません',
    projectLoadFailed: 'セッションの読み込みに失敗しました',
    noSessions: 'セッションはまだありません',
    noFilterMatches: 'このフィルターに一致するセッションはありません',
    projects: jaProjects,
    newSessionIn: label => `${label} で新しいセッション`,
    showMoreIn: (count, label) => `${label} でさらに ${count} 件を表示`,
    loading: '読み込み中…',
    loadMore: 'さらに読み込む',
    loadOlder: '過去のチャットを読み込む',
    loadCount: step => `さらに ${step} 件を読み込む`,
    messageCount: count => `${count} 件のメッセージ`,
    toolCallCount: count => `${count} 件のツール呼び出し`,
    row: {
      pin: 'ピン留め',
      unpin: 'ピン留めを解除',
      pinFailed: 'セッションをピン留めできませんでした',
      unpinFailed: 'セッションのピン留めを解除できませんでした',
      markUnread: '未読にする',
      markRead: '既読にする',
      unreadFailed: '未読状態を更新できませんでした',
      copyId: 'ID をコピー',
      export: 'エクスポート',
      branchFrom: '分岐',
      branchTag: branch => `ブランチ ${branch}`,
      rename: '名前を変更…',
      archive: 'アーカイブ',
      unarchive: 'アーカイブを解除',
      newWindow: '新しいウィンドウ',
      openInTerminal: 'ターミナルで開く',
      alreadyOpen: 'すでに開いています',
      openInNewTabAlreadyOpen: '新しいタブで開く、利用できません、すでに開いています',
      copyIdFailed: 'セッション ID をコピーできませんでした',

      sessionActions: 'セッションアクション',
      sessionRunning: 'セッション実行中',
      needsInput: '入力が必要です',
      waitingForAnswer: '回答を待っています',
      finishedUnread: '完了 — 未読',
      backgroundRunning: 'バックグラウンドタスク実行中',
      draftSession: '下書き — 未送信',
      statusWorking: '作業中',
      statusNeedsYou: '確認待ち',
      statusNeedsInput: '入力待ち',
      statusDelegatingSimple: count => `${count}件実行中`,
      statusDelegatingAdvanced: count => `${count} サブエージェント`,
      popoverWorkingSimple: count => `返信を作成中 · ${count}件のタスクを実行中`,
      popoverWorkingAdvanced: count => `返信を作成中 · ${count}件のサブエージェントを実行中`,
      popoverDelegatingSimple: count => `仕上げ中 · 残り${count}件のタスク`,
      popoverDelegatingAdvanced: count => `${count}件のサブエージェントを実行中`,
      taskStatusRunning: '実行中',
      taskStatusDone: '完了',
      srDelegatingSimple: count => `返信完了、${count}件のタスクが実行中`,
      srDelegatingAdvanced: count => `返信完了、${count}件のサブエージェントが実行中`,
      srAllTasksDoneSimple: 'すべてのタスクが完了しました',
      srAllTasksDoneAdvanced: 'すべてのサブエージェントが完了しました',
      rollupNeedsYou: count => `${count} 確認待ち`,
      rollupWorking: count => `${count} 作業中`,
      rollupRunning: count => `${count} 実行中`,
      handoffOrigin: platform => `${platform} から引き継ぎ`,
      ownedByProfile: profile => `プロファイル: ${profile}`,
      renamed: '名前を変更しました',
      renameFailed: '名前の変更に失敗しました',
      renameTitle: 'セッションの名前を変更',
      renameDesc: '空欄にするとクリアされます。',
      untitledPlaceholder: '無題のセッション',
      deleteTitle: 'セッションを削除しますか？',
      deleteDesc: title => `「${title}」を完全に削除します。この操作は元に戻せません。`,
      deleting: '削除中…',
      deleted: 'セッションを削除しました',
      untitledChat: id => `セッション ${id}`,
      ageNow: 'たった今',
      ageDay: '日',
      ageHour: '時間',
      ageMin: '分'
    },
    dateDivider: {
      today: '今日の早い時間',
      yesterday: '昨日',
      thisWeek: '今週',
      lastWeek: '先週',
      thisMonth: '今月'
    },
    statusDivider: {
      working: '実行中',
      done: '完了'
    }
  },

  composer: {
    imageAttachmentLimit: limit =>
      `1 件のメッセージに添付できる画像は ${limit} 枚までです。余分な画像を削除して、もう一度送信してください。`,
    ...portalComposerCopy.ja,
    message: 'メッセージ',
    switchingProfile: profile => `${profile} に切り替え中…`,
    switchingProfileSlow: 'まだ接続中です。今送信したメッセージは接続を待ってからこのエージェントに届きます。',
    switchProfileFailed: profile => `${profile} に切り替えられませんでした`,
    willSendTo: profile => `${profile} に送信します`,
    placeholderStarting: 'Hermes を起動中...',
    placeholderPreparingPlugins: '更新後のプラグインを準備中（数分かかります）…',
    placeholderReconnecting: 'Hermes に再接続中…',
    placeholderFollowUp: 'フォローアップを送信',
    useSuggestion: '提案を使う',
    browseAllSessions: 'すべてのセッションを表示…',
    newSessionPlaceholders: [
      '何を作りますか？',
      'Hermes にタスクを与える',
      '何か考えていることはありますか？',
      '必要なことを説明してください',
      '何に取り組みますか？',
      '何でも聞いてください',
      '目標から始める'
    ],
    followUpPlaceholders: [
      'フォローアップを送信',
      'さらにコンテキストを追加',
      'リクエストを改善',
      '次は何ですか？',
      '続けましょう',
      'さらに進める',
      '調整または続行'
    ],
    startVoice: '音声会話を開始',
    openDirective: '開く',
    queueMessage: 'メッセージをキューに入れる',
    redirect: '現在の実行をリダイレクト',
    stop: '停止',
    send: '送信',
    speaking: '話しています',
    transcribing: '文字起こし中',
    thinking: '考え中',
    muted: 'ミュート',
    listening: '聴いています',
    muteMic: 'マイクをミュート',
    unmuteMic: 'マイクのミュートを解除',
    stopListening: '聴き取りを停止して送信',
    stopShort: '停止',
    endConversation: '音声会話を終了',
    endShort: '終了',
    stopDictation: '口述を停止',
    transcribingDictation: '口述を文字起こし中',
    voiceControls: '音声',
    sessionControls: 'セッション設定',
    voiceEngineGeminiLive: 'Gemini Live（フルデュプレックス、Hermes に委任）',
    voiceEngineLiveNeedsKey: 'GPT-Live: Nous か ChatGPT にサインインするか、OpenAI API キーを追加してください',
    voiceEngineGeminiLiveNeedsKey: 'Gemini Live: Gemini API キーを追加してください',
    voiceEngineNotInNous:
      'GPT-Live は Nous アカウント（有料アクセス）、ChatGPT へのサインイン、または OpenAI キーで動作します。その他のライブ音声はご自身の xAI・Google・ElevenLabs アカウントで動作します。音声認識 + Hermes の音声は Nous で使えます。',
    voiceAccessDescription:
      'ライブ音声はサブスクリプションのサインイン、ご自身の API キー、または（GPT-Live）Nous アカウントで動作します。自動では、まずご自身のサインイン、次に API キー、最後に Nous クレジットを使い、前のものが通話を受けられないときに次へ移ります。',
    voiceAccessUse: engine => `${engine} の接続方法`,
    voiceAccessAuto: 'サブスクリプション優先、次に API キー',
    voiceAccessAutoNous: 'サブスクリプション優先、次に API キー、最後に Nous',
    voiceAccessSubscriptionOnly: 'サブスクリプションのみ',
    voiceAccessApiKeyOnly: vendor => `${vendor} API キーのみ`,
    voiceAccessNousOnly: 'Nous クレジットのみ',
    voiceAccessSignedIn: account => `${account} サインイン: 接続済み`,
    voiceAccessNotSignedIn: account => `${account} サインイン: 未接続`,
    voiceAccessNoSubscription: (engine, vendor) =>
      `${engine} にはサインインの選択肢がありません。${vendor} API キーで動作します。`,
    voiceAccessKeyAdded: vendor => `${vendor} API キー: 追加済み`,
    voiceAccessKeyMissing: vendor => `${vendor} API キー: 未追加`,
    voiceAccessNous: held =>
      held
        ? 'Nous クレジット: 利用可能（有料 Nous アカウント）'
        : 'Nous クレジット: 利用不可（有料 Nous アカウントが必要）',
    voiceAccessNousRefresh: 'Nous クレジット: 通話開始時に Nous のログインが更新されます',
    voiceAccessAddKey: 'API キーを追加',
    voiceAccessNextSubscription: account => `次の通話: ${account} プラン`,
    voiceAccessNextChain: steps => `次の通話: ${steps}（前のものが通話を受けられないときに次を使用）`,
    voiceAccessThen: (before, after) => `${before} → ${after}`,
    voiceAccessStepPlan: account => `${account} プラン`,
    voiceAccessStepApiKey: vendor => `${vendor} API キー`,
    voiceAccessStepNous: 'Nous クレジット',
    voiceAccessNextApiKey: vendor => `次の通話: ${vendor} API キー（分単位で課金）`,
    voiceAccessNextNous: '次の通話: Nous クレジット（秒単位で課金）',
    voiceAccessNextNone: '次の通話: まだ利用できません。',
    voiceAccessNextPinned: '次の通話: この設定では利用できません。サインインするか、上で別の項目を選んでください。',
    voiceAccessVoiceChatGptOnly:
      'この音声は ChatGPT でサインインした場合のみ利用できるため、通話では既定の音声が使われます。',
    voiceAccessVoiceIgnored:
      'この音声は ChatGPT のサインインでは利用できないため、通話では ChatGPT の既定の音声が使われます。',
    voiceEngineGeminiLiveShort: 'Gemini Live',
    voiceEngine: '音声チャットエンジン',
    voiceEngineChained: '音声認識 + Hermes 音声',
    voiceEngineChainedShort: '音声認識',
    voiceEngineChangeFailed: '音声チャットエンジンを変更できませんでした',
    voiceEngineLive: 'GPT-Live（フルデュプレックス、Hermes に委任）',
    voiceEngineLiveShort: 'GPT-Live',
    voiceEngineAuto: '自動（キーがある最適なライブ音声）',
    voiceEngineAutoPicked: name => `自動 — ${name}`,
    voiceEngineGrokLive: 'Grok Voice（フルデュプレックス、Hermes に委任）',
    voiceEngineGrokLiveNeedsKey: 'Grok Voice: サインインするか xAI API キーを追加してください',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime（フルデュプレックス、Hermes に委任）',
    voiceEngineElevenLabsLiveNeedsKey: 'ElevenLabs Realtime: ElevenLabs API キーを追加してください',
    voiceEngineElevenLabsLiveShort: 'ElevenLabs',
    voiceEngineGrokLiveShort: 'Grok Voice',
    voiceEngineSignIn: account => `${account} でサインイン`,
    voiceDictation: '音声口述',
    speakReplies: '返信を読み上げる',
    stopSpeakingReplies: '返信の読み上げを停止',
    wakeWordListening: phrase => `ウェイクワード:「${phrase}」— 待機中`,
    wakeWord: phrase => `ウェイクワード「${phrase}」`,
    wakeWordOff: phrase => `ウェイクワード:「${phrase}」— オフ`,
    wakeWordPausedVoice: phrase => `ウェイクワード:「${phrase}」— 音声チャット中は一時停止`,
    lookupLoading: '検索中…',
    lookupNoMatches: '一致なし。',
    lookupTry: '試す',
    lookupOr: 'または',
    commonCommands: '一般的なコマンド',
    hotkeys: 'ホットキー',
    helpFooter: 'フルパネルを開く · Backspace で閉じる',
    commandDescs: {
      '/help': 'デスクトップのスラッシュコマンドを表示',
      '/clear': '新しいセッションを開始',
      '/resume': '以前のセッションを再開',
      '/details': 'トランスクリプトの詳細レベルを制御',
      '/copy': '選択または最後のアシスタントメッセージをコピー',
      '/quit': 'hermes を終了',
      '/start': '返信せずにプラットフォームの開始要求を確認',
      '/new': '新しいデスクトップチャットを開始',
      '/topic': 'Telegram の個人チャットのトピックを有効化または確認',
      '/save': '現在の会話を JSON に保存',
      '/retry': '最後のユーザーメッセージを再試行',
      '/prompt': '$EDITOR で次のプロンプトを Markdown で作成して送信',
      '/undo': 'ユーザーのターンを指定回数戻して再入力（既定は 1）',
      '/title': '現在のセッション名を変更',
      '/handoff': 'このセッションをメッセージプラットフォームへ引き継ぐ',
      '/branch': '最新メッセージから新しいチャットを分岐',
      '/worktree': '分離した Git ワークツリーを表示、一覧、作成、整理',
      '/compress': '会話コンテキストを圧縮',
      '/rollback': 'チェックポイントを一覧または復元',
      '/export': 'プロファイルの設定、スキル、テーマを共有用アーカイブに書き出す',
      '/import': '共有アーカイブを新しいプロファイルとして読み込む',
      '/stop': '進行中のターンとバックグラウンドプロセスを停止',
      '/pause': '新しい処理を全体で一時停止（緊急停止）；/pause off で再開',
      '/bg': '別のバックグラウンドセッションでプロンプトを実行',
      '/btw': '進行中の会話を中断せずに関連する質問をする',
      '/agents': 'アクティブなセッションとタスクを表示',
      '/journey': 'メモリグラフを開く',
      '/queue': '次のターンのプロンプトを追加、一覧、編集、削除、移動、全消去',
      '/steer': '現在の実行を誘導',
      '/goal': 'このセッションの継続目標を管理',
      '/refine': 'この会話を見直し、学びをメモリやスキルに保存',
      '/review': '独立したサブエージェントに作業のレビューを依頼',
      '/loop': 'このセッションで一定間隔でプロンプトを繰り返す',
      '/plan': '実行せずに .hermes/plans/ に Markdown の実装計画を作成',
      '/moa': 'Mixture of Agents のプリセットで実行し、元のモデルに戻す',
      '/status': '現在のセッション状態を表示',
      '/context': 'コンテキスト使用量、内訳、圧縮統計、処理速度を表示',
      '/whoami': 'スラッシュコマンドのアクセス権を表示',
      '/profile': 'アクティブな Hermes プロファイルを切り替え',
      '/personality': 'このセッションの人格を切り替え',
      '/timestamps': 'メッセージと /history の時刻表示を切り替え',
      '/diff': '作業ディレクトリの Git 変更を表示',
      '/yolo': 'YOLO を切り替え — 危険なコマンドを自動承認',
      '/approvals': '危険なコマンドの承認モードを表示または設定',
      '/reasoning': '推論の強度と表示を管理',
      '/skin': 'デスクトップテーマを切り替え',
      '/wake': 'デスクトップのウェイクワード検出を制御 [on|off|status]',
      '/tools': 'エージェントが使えるツールを切り替え',
      '/memory': '保留中のメモリ書き込みを確認し、承認を切り替え',
      '/bundles': 'スキルバンドルを一覧表示',
      '/pet': 'petdex マスコットを切り替え',
      '/hatch': '新しいペットを生成',
      '/learn': 'ディレクトリ、URL、会話、メモから再利用可能なスキルを学ぶ',
      '/init': 'リポジトリを調べて AGENTS.md の指示を作成または更新',
      '/suggestions': '提案された自動化を確認',
      '/blueprint': 'ブループリントから自動化を設定',
      '/browser': 'エージェントのブラウザーを管理 [connect|disconnect|status]',
      '/palette': 'コマンドパレットを開く',
      '/usage': 'このセッションのトークン使用量を表示',
      '/platform': '問題のあるゲートウェイプラットフォームを一時停止、再開、一覧表示',
      '/version': 'Hermes Agent のバージョンを表示',
      '/debug':
        'デバッグレポート（バージョン、設定キー名、エラー件数。ログ本文なし）: まずプライバシー通知を表示し、/debug upload でリンクを共有',
      '/model': 'このセッションのモデルを切り替え'
    },
    hotkeyDescs: {
      'composer.mention': 'ファイル、フォルダー、URL、Git を参照',
      'composer.slash': 'スラッシュコマンドパレット',
      'composer.help': 'クイックヘルプ（削除で閉じる）',
      'composer.sendNewline': '送信 · 改行は Shift+Enter',
      'composer.sendQueued': '次のキュー済みターンを送信',
      'keybinds.openPanel': 'すべてのキーボードショートカット',
      'composer.cancel': 'ポップオーバーを閉じる · 実行をキャンセル',
      'composer.history': 'ポップオーバー / 履歴を切り替え'
    },
    attachUrlTitle: 'URL を添付',
    attachUrlDesc: 'Hermes がページを取得し、このターンのコンテキストとして含めます。',
    urlPlaceholder: 'https://example.com/post',
    urlHintPre: '完全な URL を入力してください。例: ',
    attach: '添付',
    queued: count => `${count} 件キュー済み`,
    queuedPaused: count => `${count} 件キュー済み — 一時停止中`,
    queuedOffline: count => `${count} 件キュー済み — 再接続待ち`,
    queueUnconfirmedNote: 'すでに実行された可能性があります。再送信する前にチャットを確認してください。',
    queueNotSentNote: '送信できませんでした。もう一度送信してください。',
    queuedAutomatic: count => `自動 ${count} 件`,
    queueAutomaticNote: '自動追加（あなたの送信ではありません）',
    attachmentOnly: '添付のみのターン',
    emptyTurn: '空のターン',
    attachments: count => `${count} 件の添付`,
    editingInComposer: 'コンポーザーで編集中',
    editingQueuedInComposer: 'コンポーザーでキュー済みターンを編集中',
    restoredDraftNotice: '未送信のメッセージを復元しました',
    restoredDraftUndo: '元に戻す',
    queueEdit: '編集',
    queueExpand: '展開',
    queueCollapse: '折りたたむ',
    queueSendNext: '次に送信',
    queueSteer: 'ステア — 現在のターンを今すぐ修正',
    queueSend: '送信',
    queueDelete: '削除',
    queueLostNote: '再起動中にターンが失われました',
    workerChecking: '前回の実行状況を確認中',
    workerPaused: 'チャットを一時停止しました。前回の処理がまだ続いている可能性があります。',
    workerStillPaused: '一時停止中です。前回の処理がまだ続いている可能性があります。',
    workerCheckAgain: '再確認',
    workerInspect: '進捗を確認',
    workerLeavePaused: '一時停止のままにする',
    workerCheckFailed: '前回の実行状況を確認できませんでした。チャットは一時停止のままです。',
    workerNoProgress: '保存された進捗はまだありません。',
    workerReadFailed: '保存された進捗を読み取れませんでした。',
    restoreImageDraft: '画像の下書きを復元',
    queueCancelFailed: 'キュー内のターンを削除できませんでした',
    steerAnsweredTitle: '修正はエージェントに届きました',
    steerAnsweredBody:
      '接続が切れましたが、Hermes によるとエージェントは修正を受け取り、ターン終了前にその後で応答しました。再送はしていません。応答を見て反映されたか確認してください。',
    steerUnansweredTitle: '修正を送信しましたが応答がありません',
    steerUnansweredBody:
      '修正は送信されましたが、エージェントが応答する前にターンが終了しました。再送はしていません。繰り返す前に反映されたか確認してください。',
    steerUnknownTitle: '修正を確認できませんでした',
    steerUnknownBody:
      'Hermes が修正を確認する前に接続が切れたため、配信を確認できません。再送はしていません。繰り返す前にチャットを確認してください。',
    steerRanSeparatelyTitle: '個別のメッセージとして送信しました',
    steerRanSeparatelyBody:
      'Hermes が修正を実行中のターンに反映する前に接続が切れたため、キューはそれを個別のターンとして実行しました。配信済みのため再送はしません。応答はチャットにあります。',
    steerRanSeparatelyFailedTitle: '個別のメッセージとして送信しましたが失敗しました',
    steerRanSeparatelyFailedBody:
      'Hermes が修正を実行中のターンに反映する前に接続が切れたため、キューはそれを個別のターンとして実行しましたが、そのターンはエラーで終了しました。配信済みのため再送はしません。チャットでエラーを確認してください。',
    queueLostDiscard: '破棄',
    queueLostDiscardTip:
      'ターン中にゲートウェイが再起動したため完了できません。破棄すると後続のキュー済みターンが実行されます。',
    queueResume: '再開',
    queueResumeTip: '停止により一時停止中 — キュー済みターンの送信を再開します',
    queueStuckTitle: 'キュー内のメッセージを送信できません',
    queueStuckBody:
      'キューに入れたターンの送信が繰り返し失敗しました。まだキューに残っています。もう一度送信してください。',
    queueUnsavedTitle: 'キュー内のメッセージを保存できません',
    queueUnsavedBody:
      'キューに入れたメッセージをこのデバイスに保存できませんでした。メッセージは送信されますが、送信されるまで Hermes を開いたままにしてください。閉じるとメッセージは失われます。',
    queueDroppedTitle: 'キューのエントリを破棄しました',
    queueDroppedBody:
      'このバックグラウンドのエントリは、セッションを繰り返し再開できなかったため破棄されました。キューの他のエントリには影響しません。',
    terminalSelectionMissingTitle: 'ターミナル選択を利用できません',
    terminalSelectionMissingBody:
      '送信前にターミナル行を再選択（Ctrl/Cmd+L）してください — チップに元のテキストがありません。',
    queuedTerminalSelectionExpiredBody:
      'キュー内のターミナル選択はもう利用できません。行を再選択（Ctrl/Cmd+L）して、もう一度キューに入れてください。',
    previewUnavailable: 'プレビューは利用できません',
    previewLabel: label => `${label} のプレビュー`,
    couldNotPreview: label => `${label} をプレビューできませんでした`,
    removeAttachment: label => `${label} を削除`,
    dictating: '口述中',
    preparingAudio: '音声を準備中',
    tapToHearReply: 'タップして応答を聞く',
    speakingResponse: '応答を読み上げ中',
    readingAloud: '読み上げ中',
    themeSuggestions: 'デスクトップテーマの候補',
    noMatchingThemes: '一致するテーマがありません。',
    themeTryPre: '試してみる: ',
    themeTryPost: '。',
    attachLabel: '添付',
    files: 'ファイル…',
    folder: 'フォルダー…',
    images: '画像…',
    pasteImage: '画像を貼り付け',
    url: 'URL…',
    promptSnippets: 'プロンプトスニペット…',
    tipPre: 'ヒント: ',
    tipPost: ' と入力してファイルをインラインで参照。',
    snippetsTitle: 'プロンプトスニペット',
    snippetsDesc: 'スターターのプロンプトをコンポーザーに挿入します。',
    dropFiles: 'ファイルをドロップして添付',
    dropSession: 'ドロップしてこのチャットをリンク',
    snippets: {
      codeReview: {
        label: 'コードレビュー',
        description: '回帰、エッジケースの欠落、テストの欠如を確認します。',
        text: 'バグ、回帰、テストの欠如を確認してください。'
      },
      implementationPlan: {
        label: '実装計画',
        description: 'コードに手をつける前にアプローチを概説して、差分を集中させます。',
        text: 'コードを変更する前に簡潔な実装計画を立ててください。'
      },
      explainThis: {
        label: 'これを説明する',
        description: '選択したコードがどのように機能するかを説明し、主要なファイルにリンクします。',
        text: 'これがどのように機能するか説明し、主要なファイルを教えてください。'
      }
    }
  },

  statusStack: {
    rosterDelayed: seconds => `サブエージェントの更新が遅れています · ${seconds}秒`,
    hideStack: 'ステータススタックを隠す',
    showStack: 'ステータススタックを表示',
    agents: 'エージェント',
    background: count => `バックグラウンド ${count} 件`,
    backgroundTask: 'バックグラウンドタスク',
    subagent: 'サブエージェント',
    goalActive: '目標進行中',
    goalBlocked: '目標がブロックされています',
    goalNeedsYou: '目標はあなたの対応待ちです',
    goalDone: '目標達成',
    goalPaused: '目標一時停止中',
    goalWaiting: '目標待機中',
    subagents: count => `サブエージェント ${count} 件`,
    todos: (done, total) => `タスク ${done}/${total}`,
    previousTodos: (done, total) => `以前のタスク ${done}/${total}`,
    running: '実行中',
    tasksRunning: count => `${count} 件のタスクを実行中`,
    stop: '停止',
    dismiss: '閉じる',
    exit: code => `終了コード ${code}`,
    control: {
      goalActiveTurns: (turn, maxTurns) => `ターン ${turn}/${maxTurns}`,
      goalDoneTurns: turns => `${turns} ターン`,
      goalTurn: turn => `ターン ${turn}`,
      goalActions: 'ゴールのアクション',
      copyGoal: 'ゴールをコピー',
      editGoal: 'ゴールを編集',
      stopGoal: 'ゴールを停止',
      viewDetails: '詳細を表示',
      addCriterion: '基準を追加',
      addCriterionDialogTitle: '基準の追加',
      addCriterionPlaceholder: '基準を入力...',
      criterionLabel: '基準',
      pauseGoal: 'ゴールを一時停止',
      resumeGoal: 'ゴールを再開',
      continueGoal: turns => `さらに ${turns} ターン続ける`,
      resumeNow: '今すぐ再開',
      clearGoal: 'ゴールをクリア',
      clearGoalConfirmTitle: 'ゴールをクリアしますか？',
      clearGoalConfirmBody: 'アクティブなゴールをクリアしてもよろしいですか？この操作は取り消せません。',
      copyCriterion: index => `基準 ${index} をコピー`,
      removeCriterion: index => `基準 ${index} を削除`,
      removeCriterionConfirmTitle: index => `基準 ${index} を削除しますか？`,
      removeCriterionConfirmBody: index => `基準 ${index} を削除してもよろしいですか？`,
      clearCriteria: 'すべての基準をクリア',
      clearCriteriaConfirmTitle: 'すべての基準をクリアしますか？',
      clearCriteriaConfirmBody: 'このゴールからすべての基準を削除してもよろしいですか？',
      criteriaHeader: count => `基準 · ${count}`,
      noCriteria: '基準なし',
      goalDetailsTitle: 'ゴールの詳細',
      objectiveLabel: '目標',
      goalChangedReopen: '開いた後にこの目標が変更されました。キャンセルして開き直し、現在の目標を編集してください。',
      contractOutcome: '成果',
      contractVerification: '検証',
      contractConstraints: '制約',
      contractBoundaries: '境界',
      contractStopWhen: '終了条件',
      waitBarrierTitle: '待機条件',
      waitUntil: target => `${target} まで待機`,
      waitSession: target => `セッション ${target} を待機中`,
      waitPid: pid => `プロセス ${pid} を待機中`,
      qualityGatesTitle: '品質ゲート',
      gateCommand: 'コマンド',
      gateAttempts: (attempts, max) => `試行 ${attempts}/${max}`,
      gateTimeout: seconds => `タイムアウト ${seconds}秒`,
      gateLastExit: code => (code === null ? '保留中' : `終了コード: ${code}`),
      loopActive: 'ループ実行中',
      loopPaused: 'ループ一時停止',
      loopDeferred: 'ループ保留中',
      loopFinished: 'ループ終了',
      loopRuns: runs => `${runs} 回実行`,
      loopRunCount: (current, total) => `実行 ${current}/${total}`,
      loopNext: time => `次回 ${time}`,
      loopEverySeconds: seconds => `${seconds}秒ごと`,
      loopEveryMinutes: minutes => `${minutes}分ごと`,
      loopEveryHours: hours => `${hours}時間ごと`,
      loopSelfPaced: 'セルフペース',
      loopActions: 'ループのアクション',
      pauseLoop: 'ループを一時停止',
      resumeLoop: 'ループを再開',
      stopLoop: 'ループを停止',
      stopLoopConfirmTitle: 'ループを停止しますか？',
      stopLoopConfirmBody: 'このループを停止してもよろしいですか？',
      dismissLoop: 'ループを閉じる',
      dismissGoal: 'ゴールを閉じる',
      goalIdleHours: hours => `${hours}時間アイドル`,
      goalIdleDays: days => `${days}日間アイドル`,
      loopPromptLabel: 'プロンプト',
      loopCadenceLabel: 'ペース',
      loopUntilLabel: '終了条件',
      loopDeferredNotice: '現在アクティブなゴールがセッションを制御しています。',
      loopAwaitingResponse: '応答待ち',
      heartbeatActive: 'ハートビート実行中',
      heartbeatPaused: 'ハートビート一時停止',
      heartbeatEveryMinutes: minutes => `${minutes}分ごと`,
      heartbeatEveryHours: hours => `${hours}時間ごと`,
      heartbeatEverySeconds: seconds => `${seconds}秒ごと`,
      heartbeatNext: time => `次回 ${time}`,
      dueWaitingForIdle: '期限到来 — アイドル待ち',
      heartbeatActions: 'ハートビートのアクション',
      pauseHeartbeat: 'ハートビートを一時停止',
      resumeHeartbeat: 'ハートビートを再開',
      clearHeartbeat: 'ハートビートをクリア',
      clearHeartbeatConfirmTitle: 'ハートビートをクリアしますか？',
      clearHeartbeatConfirmBody: 'このハートビートをクリアしてもよろしいですか？',
      heartbeatFiredCount: count => `${count} 回発火`,
      actionFailed: msg => `アクションに失敗しました: ${msg}`,
      actionSucceeded: 'アクションが完了しました',
      copySuccess: '基準をクリップボードにコピーしました',
      copyFailure: '基準のコピーに失敗しました',
      continuationFailed: 'ゴールの継続送信に失敗しました',
      continuationQueued: 'ゴールを再開しました — 継続は現在のターン終了後に送信されます',
      continuationBusy:
        'ゴールを再開しました — セッションが実行中です。続行するには、まず現在の応答を停止してください（Stop ボタンまたは Esc）',
      controlUnavailable: msg => `セッション制御を利用できません: ${msg}`,
      mustUsePlatform: platform => `これは ${platform} のチャットです。この操作は ${platform} で行ってください。`,
      cannotControl: 'ここからこのチャットを操作することはできません。',
      dismissError: 'エラーを閉じる',
      add: '追加'
    },
    coding: {
      title: 'ワークツリー',
      noBranch: 'ブランチなし',
      detached: 'デタッチ',
      clean: 'クリーン',
      changed: count => `${count} 件変更`,
      ahead: count => `${count} 先行`,
      behind: count => `${count} 遅延`,
      review: 'レビュー',
      close: '閉じる',
      openChanges: '変更を開く',
      openFile: 'ファイルを開く',
      stage: 'ステージ',
      unstage: 'ステージ解除',
      stageAll: 'すべてステージ',
      viewAsTree: 'ツリー表示',
      viewAsList: 'リスト表示',
      revert: '取り消し',
      revertAll: 'すべて取り消し',
      revertConfirm: 'このファイルの変更を破棄してコミット済みの状態に戻しますか？この操作は元に戻せません。',
      revertFolderConfirm: 'このフォルダーは全体が新規です。中身ごとすべて削除しますか？この操作は元に戻せません。',
      revertAllConfirm: 'すべての変更を破棄してコミット済みの状態に戻しますか？この操作は元に戻せません。',
      revertAllCount: (count: number, newFolders: number) =>
        `破棄される変更: ${count} 件${newFolders > 0 ? `（新しいフォルダー ${newFolders} 件とその中身すべてを含む）` : ''}。`,
      listTruncated: (shown: number, total: number) =>
        `${total} 件中 ${shown} 件の変更を表示しています。一括操作とコミットは、表示されていない変更にも及びます。`,
      staged: 'ステージ済み',
      noChanges: '変更なし',
      notRepo: 'Git リポジトリではありません',
      noDiff: '表示する差分がありません',
      noDiffBecause: {
        failed: '変更を読み込めませんでした。',
        outside: 'このファイルは、ここで表示できるフォルダーの外にあります。',
        refused: 'このファイルは保護されているため、ここでは表示できません。'
      },
      scopeUncommitted: '未コミット',
      scopeBranch: 'ブランチ',
      scopeLastTurn: '前のターン',
      pinnedTo: title => `${title} に固定`,
      pinnedToOtherChat: '別のチャットに固定',
      readOnlyScope: '読み取り専用ビュー — ステージ・復元・コミットは「未コミット」のみ対象です',
      ...jaReviewContext,
      commit: 'コミット',
      commitAndPush: 'コミットしてプッシュ',
      commitPlaceholder: shortcut => `メッセージ（${shortcut} でコミット）`,
      generateCommitMessage: 'コミットメッセージを生成',
      stopGenerating: '生成を停止',
      createPr: 'PR を作成',
      openPr: 'PR を開く',
      ghMissing: 'PR を開くには GitHub CLI (gh) をインストールしてサインインしてください',
      agentShip: 'Hermes にコミットと PR を任せる',
      agentShipUnavailable: 'この変更を持つチャットが画面にありません。',
      agentShipPrompt:
        '現在の変更を確認し、分かりやすい Conventional Commits 形式でコミットし、ブランチをプッシュして、プルリクエストを作成してください。',
      newBranch: '新しいブランチ',
      branchOffFrom: base => `${base} から新しいブランチ`,
      switchTo: branch => `${branch} に切り替え`,
      switchFailed: branch => `${branch} に切り替えできませんでした`,
      branchInFolder: (branch, folder) => `${folder} でチェックアウト中の ${branch}`,
      sessionBranches: count => `${count} 個のブランチ`,
      sessionBranchesTitle: 'このチャットが作業中のブランチ',
      mainLane: 'このチャット',
      worktrees: 'ワークツリー'
    }
  },

  updates: {
    discontinuedTitle: 'このHermesビルドはサポートされていません',
    discontinuedBody:
      'このHermesビルドはサポートが終了し、動作しなくなる可能性があります。アンインストールしてください。データはディスクに残ります。',
    channels: { stable: '安定版', canary: '先行版' },
    bundleSwapPending: '再起動して更新を完了',
    bundleSwapPendingDesc:
      '更新されたアプリはすでにインストール済みです。Hermes を再起動するだけで新しいビルドが読み込まれます。チャットや設定はそのまま保持されます。',
    bundleSwapPendingAction: 'Hermes を再起動',
    stages: {
      idle: '準備中…',
      prepare: '準備中…',
      fetch: 'ダウンロード中…',
      pull: 'もうすぐ完了…',
      pydeps: '仕上げ中…',
      update: 'Hermes を更新中…',
      rebuild: 'デスクトップアプリを再ビルド中…',
      restart: 'Hermes を再起動中…',
      done: '更新が完了しました',
      manual: 'ターミナルから更新',
      guiSkew: 'デスクトップアプリを更新してください',
      error: '更新が一時停止中'
    },
    checking: '更新を確認中…',
    checkFailedTitle: '更新を確認できませんでした',
    tryAgain: '再試行',
    notAvailableTitle: '更新は利用できません',
    unsupportedMessage: 'このバージョンの Hermes はアプリ内から自分を更新できません。',
    connectionRetry: '接続を確認してもう一度試してください。',
    gitUnusable: 'このコンピューターで Git を実行できなかったため、更新を確認できませんでした。',
    latestBody: '最新バージョンを実行しています。',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsClient: 'このデバイス',
    versionDetailsBackend: '接続中のバックエンド',
    latestBodyBackend: 'バックエンドは最新バージョンを実行しています。',
    latestBodyBackendTrack: track => `バックエンドは最新バージョンを実行しています（${track}）。`,
    latestBodyBackendAhead: track => `バックエンドは最新リリースより先行しています（${track}）。`,
    allSetTitle: '準備完了',
    availableTitle: '新しい更新が利用可能',
    availableBody: '新しいバージョンの Hermes をインストールする準備ができています。',
    availableTitleBackend: 'バックエンドの更新があります',
    availableBodyBackend: '接続中の Hermes バックエンドの新しいバージョンをインストールできます。',
    availableBodyNoChangelog:
      '新しいバージョンを利用できます。このインストール形式ではリリースノートは表示できません。',
    updateNow: '今すぐ更新',
    restartToUpdate: '再起動して更新',
    updateStagedReady: '更新の準備が完了しました — 再起動して適用',
    updatePreparingBackground: 'バックグラウンドで更新を準備中…',
    maybeLater: '後で',
    moreChanges: count => `さらに ${count} 件の変更が含まれています。`,
    copyFullLog: '完全な変更ログをコピー',
    manualTitle: 'ターミナルから更新',
    manualUnavailableTitle: 'ここからは更新できません',
    manualBody:
      'Hermes をコマンドラインからインストールしたため、更新もそこで実行されます。これをターミナルに貼り付けてください:',
    manualBodyBackend:
      'Hermes バックエンドはこのアプリの外部で管理されています。ホストするサーバーで次のコマンドを実行してください:',
    manualPickedUp: 'Hermes は次回起動時に新しいバージョンを読み込みます。',
    manualPickedUpBackend: 'バックエンドは更新完了後に新しいバージョンを読み込みます。',
    guiSkewTitle: 'デスクトップアプリを更新してください',
    guiSkewBody:
      'バックエンドは更新されましたが、このデスクトップアプリのパッケージは変更されていません。一致させるために Hermes デスクトップアプリ（AppImage / .deb / .rpm）を更新または再インストールしてください。',
    copy: 'コピー',
    copied: 'コピーしました',
    done: '完了',
    applyingBody:
      'Hermes アップデーターが独自のウィンドウで引き継ぎ、完了後に自動的に Hermes を再度開きます。更新中はご自分で Hermes を開き直さないでください。',
    applyingBodyBackend: 'リモートバックエンドが更新を適用して再起動します。復帰すると Hermes が自動的に再接続します。',
    applyingClose: 'このウィンドウは更新中に閉じ、その後 Hermes が自動的に再度開きます。',
    errorTitle: '更新が完了しませんでした',
    errorBody: 'ご安心ください。何も失われていません。今すぐ再試行できます。',
    blockerTitle: 'Hermes を更新するためにローカルプレビューを閉じますか？',
    blockerBody:
      '更新する前に、これらのローカルプレビューを停止する必要があります。ファイルが変更または削除されることはありません。',
    foreignBlockerTitle: '他のプロセスを閉じて Hermes を更新',
    foreignBlockerBody:
      'Hermes はこれらのプロセスを安全に自動終了できません。各プロセスを所有するアプリ、ターミナル、またはサービスを閉じてから、もう一度更新してください。',
    mixedBlockerBody:
      'Hermes は以下のローカルプレビューを閉じることができます。更新を続けるには、他のプロセスを手動で閉じる必要があります。',
    closePreviewsAndUpdate: 'プレビューを閉じて更新',
    closePreviewsAndCheckAgain: 'プレビューを閉じて再確認',
    localPreview: 'ローカルプレビュー',
    portLabel: port => `ポート ${port}`,
    pidLabel: pid => `PID ${pid}`,
    technicalDetails: '技術的な詳細',
    notNow: '今は後で',
    clientAlsoBehindTitle: 'デスクトップアプリが古くなっています',
    clientAlsoBehindMessage:
      'バックエンドは最新ですが、このデスクトップアプリはまだ古いバージョンです。最新の修正を反映するには更新してください。',
    clientAlsoBehindAction: 'デスクトップアプリを更新',
    everythingDispatched: '更新を開始しました',
    everythingSkipped: 'スキップ',
    everythingRowFailed: '更新に失敗しました',
    everythingFanoutFailedTitle: '他のインスタンスを更新できませんでした',
    changeLogNew: '新機能',
    changeLogFixed: '修正',
    changeLogFaster: '高速化',
    changeLogImproved: '改善',
    changeLogOther: 'その他の改善',
    changeLogFallbackLabel: '今回の更新',
    changeLogFallbackItem: '改善と修正',
    wait: jaUpdateWait,
    applyStatus: {
      preparing: 'バックエンドを更新しています…',
      pulling: 'バックエンドを更新中…',
      restarting: 'バックエンドが更新を読み込むため再起動しています…',
      notAvailable: 'このバックエンドでは更新を利用できません。',
      failed: 'バックエンドの更新に失敗しました。',
      noReturn:
        'バックエンドがオンラインに戻りませんでした。更新が完了していない可能性があります。バックエンドホストを確認してください。'
    },
    // Restored About-card strings (moved from `settings.about.*` to `updates.*`).
    version: value => `バージョン ${value}`,
    versionUnavailable: 'バージョンを取得できません',
    checkNow: '今すぐ確認',
    seeWhatsNew: '新機能を見る',
    releaseNotes: 'リリースノート',
    onLatest: '最新バージョンです。',
    installing: '更新をインストール中です。',
    cantReach: '更新サーバーに接続できませんでした。',
    tapCheck: '更新を探すには「今すぐ確認」を押してください。',
    updateReady: count => `新しい更新の準備ができました (${count} 件の変更を含みます)。`,
    updateReadyUnknown: '新しい更新の準備ができました。',
    lastChecked: age => `前回確認: ${age}`,
    never: '未確認',
    justNow: 'たった今',
    minAgo: count => `${count} 分前`,
    hoursAgo: count => `${count} 時間前`,
    daysAgo: count => `${count} 日前`,
    justNowSuffix: ' · たった今',
    bundleOutOfSync: 'アプリのビルドが古くなっています',
    bundleOutOfSyncDesc:
      'Hermes ランタイムは更新されましたが、デスクトップアプリ自体は古いビルドのままです。アプリを更新するまで、新しいインターフェース機能(Bot Mode など)は表示されません。下の更新を実行してアプリを再ビルドしてください。それでもこの警告が消えない場合は、最新のデスクトップインストーラーから再インストールしてください。',
    bundleOutOfSyncAction: 'インストーラーを入手',
    checkingShort: '確認中…'
  },

  install: {
    stageStates: {
      pending: '待機中',
      running: 'インストール中',
      succeeded: '完了',
      skipped: 'スキップ',
      failed: '失敗'
    },
    oneTimeTitle: 'Hermes には一度限りのインストールが必要です',
    unsupportedDesc: platform =>
      `${platform} では自動の初回インストールはまだ利用できません。ターミナルを開いて以下のコマンドを実行し、このアプリを再起動してください。以降の起動ではこの手順はスキップされます。`,
    installCommand: 'インストールコマンド',
    copyCommand: 'コマンドをコピー',
    viewDocs: 'インストールドキュメントを見る',
    installTo: 'インストール先',
    retryAfterRun: '実行しました — 再試行',
    chooseCloudAgents: '接続するエージェントを選んでください。最初に選んだエージェントが開きます。',
    runLocally: 'Hermes をローカルで実行',
    fullDesktopDownload: 'デスクトップアプリの完全版のダウンロードページを開きます。',
    remoteAccessOff: 'リモートエージェントからこのコンピューターへのアクセスは初期設定ではオフです。',
    changeCloudAccount: '別のアカウントまたはチームを使う',
    setupChoiceTitle: 'Hermes Desktop をセットアップ',
    setupChoiceDesc:
      'すでに実行している Hermes ゲートウェイに接続するか、このコンピューターに Hermes をローカルインストールします。',
    connectExistingTitle: '既存の Hermes に接続',
    connectExistingShort: '既存環境に接続',
    connectExistingDesc:
      'セッショントークンまたはブラウザーサインインでリモートバックエンドを使用します。ローカルインストールは開始されません。',
    installLocalTitle: 'Hermes をローカルにインストール',
    installLocalDesc: 'Hermes をダウンロードし、Python 環境を作成して、このコンピューターでバックエンドを実行します。',
    localStartUnavailable:
      'ローカルインストールを開始できません。Hermes Desktop を再起動して、もう一度お試しください。',
    remoteSetupTitle: '既存の Hermes に接続',
    remoteSetupDesc:
      'ゲートウェイ URL を入力してください。Hermes Desktop がトークンとブラウザーサインインのどちらが必要かを検出します。',
    remoteUrlTitle: 'ゲートウェイ URL',
    remoteUrlDesc: 'Hermes ゲートウェイのベース URL を使用します。リモートの場合は https:// を含めてください。',
    remoteUrlPlaceholder: 'https://gateway.example.com/hermes',
    probing: 'ゲートウェイ認証方式を検出中...',
    probeError: 'その Hermes ゲートウェイに到達できませんでした。',
    identityProvider: 'ID プロバイダー',
    authTitle: '認証',
    authNeedsOauth: provider => `このゲートウェイをテストする前に ${provider} でサインインしてください。`,
    authSignedIn: 'ブラウザーサインインが完了しました。',
    connected: '接続済み',
    signIn: 'サインイン',
    signInWith: provider => `${provider} でサインイン`,
    enterUrlFirst: '先にゲートウェイ URL を入力してください。',
    signInIncomplete: '認証が完了する前にサインインウィンドウが閉じられました。',
    tokenTitle: 'セッショントークン',
    tokenDesc: 'リモートゲートウェイの .env ファイルからセッショントークンを貼り付けます。',
    pasteSessionToken: 'セッショントークンを貼り付け',
    incompleteSignInTest: 'OAuth で保護されたこのゲートウェイをテストする前にサインインしてください。',
    incompleteTokenTest: 'このゲートウェイをテストする前にセッショントークンを入力してください。',
    testConnection: '接続をテスト',
    testSucceeded: (baseUrl, version) => `${baseUrl}${version ? ` (${version})` : ''} に接続しました。`,
    applyRemote: '適用して再接続',
    backToSetup: '戻る',
    failedTitle: 'インストールに失敗しました',
    settingUpTitle: 'Hermes Agent を設定中',
    finishingTitle: '仕上げ中',
    failedDesc:
      'インストール手順のいずれかが失敗しました。Windows では、別の Hermes CLI またはデスクトップインスタンスが実行中の場合に発生することがあります。実行中の Hermes インスタンスをすべて停止してから再試行してください。詳細は以下またはデスクトップログで確認できます。',
    activeDesc:
      'これは一回限りのセットアップです。Hermes インストーラーが依存関係をダウンロードしてマシンを設定しています。以降の起動ではこの手順はスキップされます。',
    progress: (completed, total) => `${total} ステップ中 ${completed} 完了`,
    currentStage: stage => ` — 現在: ${stage}`,
    fetchingManifest: 'インストーラーマニフェストを取得中...',
    error: 'エラー',
    hideOutput: 'インストーラーの出力を非表示',
    showOutput: 'インストーラーの出力を表示',
    lines: count => `${count} 行`,
    noOutput: 'まだ出力がありません。',
    cancelling: 'キャンセル中...',
    cancelInstall: 'インストールをキャンセル',
    transcriptSaved: 'フルトランスクリプトを保存しました:',
    copiedOutput: 'コピーしました！',
    copyOutput: '出力をコピー',
    reloadRetry: '再読み込みして再試行'
  },

  onboarding: jaOnboarding,

  modelPicker: {
    title: 'モデルを切り替え',
    current: '現在:',
    unknown: '(不明)',
    search: 'プロバイダーとモデルをフィルター...',
    noModels: 'モデルが見つかりません。',
    addProvider: 'プロバイダーを追加',
    loadFailed: 'モデルを読み込めませんでした',
    downloading: 'ダウンロード中',
    localDownloadsHeading: 'ローカル',
    noAuthenticatedProviders: '認証済みプロバイダーがありません。',
    pro: 'Pro',
    proNeedsSubscription: 'Pro モデルには有料の Nous サブスクリプションが必要です。',
    free: '無料',
    freeTier: '無料プラン',
    priceTitle: '100 万トークンあたりの入力/出力価格',
    wasPrice: '旧価格',
    customModel: 'カスタムモデル',
    addCustomModelAction: 'カスタムモデルを追加…',
    customModelPlaceholder: 'モデル ID を入力（例: openai/gpt-5）',
    customModelUse: (model, provider) => `「${model}」を ${provider} のカスタムモデルとして使う`,
    today: '今日',
    week: '今週',
    month: '今月',
    topTier: '大型モデル（月間）',
    included: '以下のモデルはすべて含まれます',
    pausedRenewal: '一時停止: 未払い',
    pausedOther: '一時停止',
    includedUsedUp: '含まれる利用量を使い切りました',
    limitReached: name => `${name}の上限に達しました`,
    limitNames: { day: '1日', month: '月間', top_tier: '大型モデルの月間', week: '週間' },
    limitThenCredits: '有料モデルはクレジットを使用中（従量課金）',
    limitThenCreditsLarge: '大型モデルはクレジットを使用中（従量課金）',
    limitThenWait: 'それまでは無料モデルのみ',
    limitThenWaitLarge: 'それまで大型モデルは一時停止',
    percentUsed: percent => `${percent} 使用済み`,
    resetsIn: duration => `${duration}後にリセット`,
    usageFree: '無料',
    usageBasis: model => `1× = ${model} の料金`,
    usageMultiplierTip: (multiplier, model) =>
      `1 リクエストあたり ${model} の約 ${multiplier}× のプラン使用量を消費します。`,
    usageLessTip: model => `1 リクエストあたりのプラン使用量は ${model} より少なくなります。`,
    sectionRecommended: 'おすすめ',
    sectionOther: 'その他のモデル'
  },

  modelVisibility: {
    title: 'モデル',
    search: 'モデルを検索',
    noAuthenticatedProviders: '認証済みプロバイダーがありません。',
    addProvider: 'プロバイダーを追加…',
    addCustomModel: 'カスタムモデルを追加',
    removeCustomModel: 'カスタムモデルを削除',
    resetToDefaults: 'デフォルトに戻す',
    resetConfirm: 'モデルの表示設定をデフォルトに戻しますか？',
    resetDescription:
      '表示・非表示の選択が消去され、各プロバイダーのデフォルトの一覧に戻ります。追加したカスタムモデルは残り、表示されます。',
    resetAction: 'リセット'
  },

  shell: {
    windowControls: 'ウィンドウコントロール',
    paneControls: 'ペインコントロール',
    appControls: 'アプリコントロール',
    modelMenu: jaModelMenu,
    modelOptions: {
      noOptions: 'このモデルにはオプションがありません',
      options: 'オプション',
      thinking: '思考',
      fast: '高速',
      ultrafast: 'Ultrafast',
      useStandardSpeed: '標準速度を使用',
      effort: '努力度',
      minimal: '最小',
      low: '低',
      medium: '中',
      high: '高',
      xhigh: '特高',
      max: '最大',
      ultra: 'ウルトラ',
      persistent: '持続',
      sendsOnRoute: (level: string) => `このルートでは ${level} を送信`,
      updateFailed: 'モデルオプションの更新に失敗しました',
      fastFailed: '高速モードの更新に失敗しました',
      daybreak: 'Daybreak',
      daybreakFailed: 'Daybreak の更新に失敗しました',
      extendedContext: (size: string) => `${size} コンテキスト`
    },
    gatewayMenu: {
      connectionLabel: '接続',
      inferenceLabel: '推論',
      gateway: 'ゲートウェイ',
      connected: '接続済み',
      connecting: '接続中',
      offline: 'オフライン',
      inferenceReady: '推論準備完了',
      inferenceNotReady: '推論準備未完了',
      checkingInference: '推論を確認中',
      disconnected: '切断済み',
      reconnectGateway: 'ゲートウェイに再接続',
      openSystem: 'システムパネルを開く',
      connection: label => `接続: ${label}`,
      recentActivity: '最近のアクティビティ',
      viewAllLogs: 'すべてのログを見る →',
      messagingPlatforms: 'メッセージングプラットフォーム',
      machineStatus: (machine, status) => `${machine} の状態: ${status}`,

      address: 'アドレス',
      cloudMachine: 'Hermes Cloud マシン',
      deviceActions: device => `${device} のデバイス詳細と操作`,
      expandAgentsFor: device => `${device} のエージェントを展開`,
      collapseAgentsFor: device => `${device} のエージェントを折りたたむ`,
      openInSettings: '設定で開く',
      ordering: '並び順',
      troubleshootConnection: '接続のトラブルシューティング',
      viewActivity: 'アクティビティを表示',
      reconnectDevice: 'このデバイスに再接続',
      checkAgain: '再確認',
      switchToMachine: 'このゲートウェイに切り替える',
      machineSettings: 'ゲートウェイ',
      restartTitle: 'ゲートウェイを再起動しますか？',
      restartBody: 'このゲートウェイで実行中の応答は停止します。数秒で復帰し、自動で再接続します。'
    },
    approvalMode: {
      perProfile: 'プロファイルごと',
      perProfileDescription:
        '承認モードはプロファイルごとに設定されます。変更するには、対象のボットまたはプロファイルを開いてください。',
      title: '承認モード',
      ariaLabel: mode => `承認モード: ${mode}`,
      manual: '手動',
      manualDescription: '承認が必要な操作の前に確認します',
      smart: 'スマート',
      smartDescription: '必要な場合にのみ確認します',
      off: 'オフ',
      offDescription: '承認プロンプトなしで実行します',
      unread: '不明',
      unreadDescription: 'このエージェントは現在接続されていないため、承認モードをまだ読み取れません。',
      managedDescription:
        '管理者、または Hermes をインストールしたパッケージマネージャーが設定しているため、ここでは変更できません。',
      notSaved: '新しいモードをこのエージェントの設定に保存できませんでした。',
      yoloDescription:
        'このチャットは YOLO がオンのため、承認を求めずに実行されます。オフにするにはチャットで /yolo と入力してください。下のモードはこのエージェントの他のチャットに適用されます。',
      unchangedTitle: '承認モードは変更されていません',
      unchangedMessage: mode => `承認モードは${mode}のままです。要求した変更は反映されませんでした。`,
      updateFailed: mode => `承認モードは${mode}のままです`
    },
    statusbar: {
      unknown: '不明',
      moreProjects: 'その他のプロジェクト',
      restart: '再起動',
      update: '更新',
      updateInProgress: '更新中',
      commitsBehind: (count, branch) => `${branch} より ${count} コミット遅れています`,
      desktopVersion: version => `Hermes Desktop v${version}`,
      backendVersion: version => `バックエンド v${version}`,
      clientLabel: version => `クライアント v${version}`,
      connectionSsh: host => `SSH: ${host}`,
      connectionRemote: host => `リモート: ${host}`,
      connectionCloud: host => `クラウド: ${host}`,
      connectionCloudTooltip: host => `Hermes Cloud · ${host}`,
      connectionSshTooltip: host => `SSH · ${host}`,
      connectionRemoteTooltip: host => `Remote · ${host}`,
      backendLabel: version => `バックエンド v${version}`,
      commit: sha => `コミット ${sha}`,
      branch: branch => `ブランチ ${branch}`,
      closeCommandCenter: 'コマンドセンターを閉じる',
      openCommandCenter: 'コマンドセンターを開く',
      showTerminal: 'ターミナルを表示',
      promptCache: jaPromptCache,
      hideTerminal: 'ターミナルを非表示',
      gateway: 'ゲートウェイ',
      backend: 'バックエンド',
      messagingStopped: 'メッセージング停止',
      messagingDegraded: name => `${name} 停止`,
      gatewayReady: '準備完了',
      gatewayNeedsSetup: '設定が必要',
      gatewayUnavailable: '推論を利用できません',
      gatewayChecking: '確認中',
      gatewayConnecting: '接続中',
      gatewayOffline: 'オフライン',
      gatewayRestarting: '再起動中…',
      gatewayTitle: 'ゲートウェイ',
      agents: 'エージェント',
      closeAgents: 'エージェントを閉じる',
      openAgents: 'エージェントを開く',
      subagents: count => `${count} サブエージェント`,
      failed: count => `${count} 失敗`,
      running: count => `${count} 実行中`,
      cron: 'Cron',
      openCron: 'Cron ジョブを開く',
      starmap: 'メモリグラフ',
      openStarmap: 'メモリグラフを開く',
      turnRunning: '実行中',
      contextUsage: 'コンテキスト使用状況',
      compressions: count => `圧縮回数: ${count}`,
      systemResources: {
        title: 'システムリソース',
        loading: 'リソース…',
        gpuUtilization: 'GPU 使用率',
        gpuMemory: 'GPU メモリ',
        ram: 'RAM',
        unifiedNote: 'ユニファイドメモリ——GPU とシステムがこのプールを共有します。',
        toggle: 'システムリソース'
      },
      contextUsagePanel: {
        allowance: {
          failed: when => `使用量を更新できませんでした（次回の試行 ${when}）`,
          freshChat:
            'このプランのすべてのチャットで共有されます。新しいチャットで空くのはコンテキストで、利用枠ではありません。',
          lastRead: ago => `最終取得 ${ago}（ライブではありません）。`,
          resetsIn: when => `${when}後にリセット`,
          throttled: when => `使用量の取得が制限されています（次回の試行 ${when}）`,
          title: 'プランの利用枠',
          unavailable: '現在、利用状況を取得できません',
          used: percent => `${percent} 使用`
        },
        categories: {
          conversation: '会話',
          mcp: 'MCP',
          memory: 'メモリ',
          rules: 'ルール',
          skills: 'スキル',
          subagent_definitions: 'サブエージェント定義',
          system_prompt: 'システムプロンプト',
          tool_definitions: 'ツール定義'
        },
        compact: {
          action: '会話を圧縮',
          busyHint: '先に実行中の応答を終了するか停止してください',
          confirm: '圧縮',
          hint: '古いコンテキストを要約して空きを作ります。同じ会話を続けられます。',
          question: 'この会話を要約に圧縮しますか？',
          questionNamed: title => `「${title}」を要約に圧縮しますか？`,
          working: '圧縮中…'
        },
        empty: 'コンテキストデータはまだありません',
        loading: '内訳を読み込み中…',
        percentFull: percent => `${percent}% 使用中`,
        title: 'コンテキスト使用状況',
        tokenSummary: (used, max) => `${used} / ${max} Tokens`
      },
      focusedSince: 'フォーカスしてから',
      focusedSinceTitle: 'このチャットをフォーカスしてからの時間。ターンの実行時間ではありません',
      yoloOn: 'YOLO オン — 危険なコマンドを自動承認中。Shift+クリックで全体に切り替え。',
      yoloOff: 'YOLO オフ。Shift+クリックで全体に切り替え。',
      modelNone: 'なし',
      noModel: 'モデルなし',
      switchModel: 'モデルを切り替え',
      openModelPicker: 'モデルピッカーを開く',
      modelPinned: '手動で固定中 — 新しいチャットは設定のデフォルトではなくこのモデルを使用します',
      modelTitle: (provider, model) => `モデル · ${provider}: ${model}`,
      providerModelTitle: (provider, model) => `${provider} · ${model}`
    }
  },

  rightSidebar: {
    terminalDropUnquotable: (shell, paths) => `これらの名前は ${shell} に安全に入力できません: ${paths}`,
    terminalReadOnly: '読み取り専用の出力',
    terminalReadOnlyHelp:
      'プロンプトに応答するには、バックグラウンドのコマンドを停止し、新しいターミナルで実行してください。新しいターミナルは別のシェルを開き、このプロセスには接続しません。',
    terminalOpenInteractive: '新しいターミナルを開く',
    aria: '右サイドバー',
    panelsAria: '右サイドバーパネル',
    files: 'ファイルシステム',
    terminal: 'ターミナル',
    noFolderSelected: 'フォルダーが選択されていません',
    changeCwdTitle: '作業ディレクトリを変更',
    remotePickerTitle: 'リモートフォルダーを選択',
    remotePickerDescription: '接続中のバックエンド上のフォルダーを参照します。',
    remotePickerSelect: 'フォルダーを選択',
    remotePickerNewFolder: '新しいフォルダー',
    remotePickerFolderName: 'フォルダー名',
    remotePickerCreateFolder: 'フォルダーを作成',
    remotePickerInvalidFolderName: 'スラッシュを含まない 1 つのフォルダー名を入力してください。',
    remotePickerCreateFolderFailed: error => `フォルダーを作成できませんでした (${error})。`,
    folderTip: cwd => cwd,
    openFolder: 'フォルダーを開く',
    refreshTree: 'ツリーを更新',
    collapseAll: 'すべてのフォルダーを折りたたむ',
    showIgnored: 'gitignore されたファイルを表示',
    hideIgnored: 'gitignore されたファイルを非表示',
    previewUnavailable: 'プレビューは利用できません',
    couldNotPreview: path => `${path} をプレビューできませんでした`,
    noProjectTitle: 'プロジェクトなし',
    noProjectBody: 'プロジェクトを開くと、ファイルの閲覧と変更の確認ができます。',
    noProjectOpen: 'プロジェクト未選択',
    noDiffs: '差分なし',
    unreadableTitle: '読み取り不可',
    unreadableBody: error => `このフォルダーを読み取れませんでした (${error})。`,
    emptyTitle: '空',
    emptyBody: 'このフォルダーは空です。',
    treeErrorTitle: 'ツリーエラー',
    treeErrorBody: 'ファイルツリーがこのフォルダーのレンダリング中にエラーが発生しました。',
    tryAgain: '再試行',
    loadingTree: 'ファイルツリーを読み込み中',
    loadingFiles: 'ファイルを読み込み中',
    terminalHide: 'ターミナルを非表示',
    terminalsAria: 'ターミナル',
    terminalNew: '新しいターミナル',
    terminalCloseOthers: '他を閉じる',
    terminalCloseAll: 'すべて閉じる',
    terminalNewOn: '新しいターミナルを開く場所…',
    terminalGatewayRemoved: '削除されたゲートウェイ',
    terminalGatewayRemovedBody:
      'このターミナルが動作していたゲートウェイは削除されたため、再度開けません。このタブを閉じてください。',
    terminalGatewayNoShellBody:
      'このゲートウェイにはシェルアクセスがないため、このターミナルは再度開けません。このタブを閉じてください。',
    terminalGatewayTooOldBody:
      'このゲートウェイの Hermes はリモートターミナルに対応していない古いバージョンです。そちらの Hermes を更新してから、新しいターミナルを開いてください。',
    terminalGatewayUnsupportedSurfaceBody:
      '接続先の Hermes はターミナルのないダッシュボードとして動作しています。そのコンピューターで `hermes gateway migrate --backends --apply` を実行してから、新しいターミナルを開いてください。',
    terminalGatewayNoTerminalBody:
      'このアドレスはターミナルを開かず、理由も返しませんでした。ターミナルを提供していないか、Hermes が古すぎる可能性があります。アドレスを確認し、そちらの Hermes を更新してください。',
    terminalGatewayUnresolvedBody:
      'Desktop が保存済みのゲートウェイを読み込めなかったため、このターミナルはまだ開けません。読み込まれると開きます。',
    terminalPasteRefused:
      'ブラウザーが貼り付けをブロックしました。Shift+Insert を押すか、ブラウザーの設定で貼り付けを許可してからもう一度お試しください。',
    terminalDisconnectedBody:
      'ターミナルが切断されました。Enter キーで新しいシェルを開始します。スクロールバックは保持されます。',
    terminalExitedBody: (code: null | number, signal: null | string) =>
      `シェルが終了しました (${code ? `終了コード ${code}` : `シグナル ${signal}`})。Enter キーで新しいシェルを開始します。スクロールバックは保持されます。`,
    addToChat: 'チャットに追加'
  },

  preview: {
    tab: 'プレビュー',
    pin: 'ワークスペースにピン留め',
    unpin: 'ワークスペースからピン留めを外す',
    closePane: 'プレビューペインを閉じる',
    loading: 'プレビューを読み込み中',
    unavailable: 'プレビューは利用できません',
    missingTitle: 'ファイルは存在しません',
    missingBody: label =>
      `${label} は削除・移動されたか、一時的な場所が消去されました。このタブは次回の起動時には復元されません。`,
    opening: '開いています...',
    hide: '非表示',
    openPreview: 'プレビューを開く',
    openInBrowser: 'ブラウザで開く',
    openInExternal: '外部で開く',
    popIn: 'ポップイン',
    popOut: 'ポップアウト',
    linkHint: '⌘/Ctrl+クリックでプレビューペイン',
    sourceLineTitle: 'クリックして選択 · Shift クリックで拡張 · コンポーザーにドラッグ',
    source: 'ソース',
    renderedPreview: 'プレビュー',
    diff: '差分',
    unknownSize: 'サイズ不明',
    binaryTitle: 'これはバイナリファイルのようです',
    binaryBody: label => `${label} をプレビューすると読み取り不能なテキストが表示される場合があります。`,
    largeTitle: 'このファイルは大きいです',
    largeBody: (label, size) =>
      `${label} は ${size} です。大きなファイルの読み込みには少し時間がかかる場合があります。`,
    previewAnyway: 'とにかくプレビュー',
    truncated: 'サイズ上限でプレビューを省略しています。',
    notUtf8: 'このファイルは UTF-8 ではないため、一部の文字を表示できません。ここでは読み取り専用です。',
    noInlineTitle: 'インラインプレビューなし',
    noInlineBody: mimeType => `${mimeType || 'このファイルタイプ'} はコンテキストとして添付できます。`,
    edit: '編集',
    editing: '編集中',
    unsavedChanges: '未保存の変更',
    saveFailed: message => `保存できませんでした：${message}`,
    saveScopeChanged: 'この下書きを保存するには、元の接続とプロファイルに戻ってください。',
    diskChangedTitle: 'ファイルがディスク上で変更されました',
    diskChangedBody:
      'このファイルは開いてから変更されています。あなたの版で上書きするか、編集を破棄して再読み込みしますか？',
    diskChangedKeepBoth:
      '編集中に、Hermes または別のプログラムがこのファイルを変更しました。変更箇所が重なっていないため、両方を残せます。',
    keepBoth: '両方を残す',
    overwrite: '上書き',
    discardReload: '破棄して再読み込み',
    console: {
      deselect: 'エントリーの選択を解除',
      select: 'エントリーを選択',
      copyFailed: 'コンソール出力をコピーできませんでした',
      copyEntry: 'このエントリーをコピー',
      sendEntry: 'このエントリーをチャットに送信',
      messages: count => `${count} 件のコンソールメッセージ`,
      resize: 'プレビューコンソールのサイズ変更',
      title: 'プレビューコンソール',
      selected: count => `${count} 件選択`,
      sendToChat: 'チャットに送信',
      copySelected: '選択をクリップボードにコピー',
      copyAll: 'すべてをクリップボードにコピー',
      copy: 'コピー',
      clear: 'クリア',
      empty: 'コンソールメッセージはまだありません。',
      promptHeader: 'プレビューコンソール:',
      sentTitle: 'チャットに送信しました',
      sentMessage: count => `${count} 件のログエントリーがコンポーザーに追加されました`
    },
    web: jaPreviewWeb,
    reportExport: jaReportExport,
    versionHistory: jaVersionHistory
  },

  interfaceMode: {
    title: 'インターフェースモード',
    hint: '表示される内容が変わるだけで、Hermes にできることは変わりません。',
    sessionNote:
      'シンプルモードで設定されています。ここでの変更はこのセッション中のみ有効です。自分の設定にするには詳細モードに切り替えてください。',
    simple: {
      label: 'シンプル',
      description:
        'Hermes と話すための表示。サイドバーとチャットのみ。ターミナル、ファイル、差分のペインは表示しません。'
    },
    advanced: {
      label: '詳細',
      description: '開発者向け。ターミナル、ファイル、差分、ステータスバー、レイアウトを設定したとおりに。'
    },
    actions: {
      switchToAdvanced: '詳細モードに切り替え',
      switchToSimple: 'シンプルモードに切り替え',
      currentlySimple: '現在はシンプルモード',
      currentlyAdvanced: '現在は詳細モード'
    }
  },

  zones: {
    showTabStrip: 'タブを表示',
    hideTabStrip: 'タブを隠す',
    showStripTab: title => `${title} を表示`,
    hideStripTab: title => `${title} を隠す`,
    lastTabKeptTitle: '最後のタブは残ります',
    resizePanes: 'ペインのサイズを変更',
    closePane: 'タブを残してペインを閉じる',
    lastTabKeptBody:
      'このゾーンには少なくとも 1 つの表示タブが必要です。先に別のタブを表示するか、サイドバー全体を折りたたんでください。',
    toggleStripTab: title => `${title} タブを切り替え`,
    minimize: '最小化',
    restore: '復元',
    reload: '再読み込み',
    closeOthers: '他を閉じる',
    closeToRight: '右側を閉じる',
    closeAll: 'すべて閉じる',
    newSessionTab: '新しいセッションタブ',
    newTab: '新しいタブ',
    pluginDisabled: pluginId => `プラグイン「${pluginId}」を無効化しました`,
    pluginDisabledBody: 'スキルとツール → プラグイン で再有効化するとペインが戻ります。',
    missingPane: paneId => `ペインが見つかりません: ${paneId}`,
    editTitle: 'レイアウト',
    editHint: 'レイアウトを選ぶか、ペインをゾーン間へドラッグ。',
    reset: 'リセット',
    templates: 'テンプレート',
    custom: 'カスタム',
    newGridLayout: '新しいグリッドレイアウト',
    saveCurrentAs: '現在の配置をテンプレートとして保存',
    nameLayoutPlaceholder: 'レイアウト名を入力…',
    deletePreset: name => `${name} を削除`,
    zoneEditorTitle: 'ゾーンエディター',
    editorHintPre: 'クリックで分割 · ',
    editorHintPost: ' で線の向きを反転 · ゾーンをまたいでドラッグで結合 · 共有辺をドラッグでリサイズ',
    templateColumns: '列',
    templateRows: '行',
    templateGrid: 'グリッド',
    templatePriority: '優先',
    zoneTag: index => `ゾーン ${index}`,
    mergeZones: count => `${count} 個のゾーンを結合`,
    customZoneName: count => `カスタム ${count} ゾーン`,
    layoutNamePlaceholder: fallback => `レイアウト名（${fallback}）`,
    saveApply: '保存して適用',
    notExpressible: 'この配置は互いに噛み合っています（風車型）— 入れ子の分割では表現できません',
    zoneCount: count => `${count} ゾーン`,
    tabCount: count => `${count} 個のタブ`,
    tabActions: title => `${title} の操作`
  },

  contextMenu: {
    link: {
      openInApp: 'アプリ内ブラウザーで開く',
      openExternal: '外部ブラウザーで開く',
      copyUrl: 'URL をコピー',
      copyResolvedUrl: '解決後の URL をコピー'
    },
    image: {
      copyImage: '画像をコピー',
      copyImageAddress: '画像アドレスをコピー',
      saveImageAs: '画像を名前を付けて保存…'
    },
    edit: {
      cut: '切り取り',
      paste: '貼り付け',
      selectAll: 'すべて選択',
      addToDictionary: '辞書に追加'
    },
    page: {
      copyPageUrl: 'ページの URL をコピー',
      print: 'PDF に印刷…',
      saveAs: 'ページを保存…',
      inspectElement: '要素を調査'
    }
  },

  assistant: {
    mcpSetup: {
      signInGatewayOld:
        'もう一方のマシンの Hermes が古いため、ここからサインインを完了できません。更新してからもう一度お試しください。',
      signInNoAddress:
        'Hermes を実行しているマシンに公開ウェブアドレスがないため、サインインページからこのブラウザに戻れません。そのマシンで webapp.public_url を設定するか、Hermes Desktop からサインインしてください。',
      signInDeclined: 'ブラウザでサインインが拒否されました。',
      signInTimedOut: 'サインインが時間内に完了しませんでした。',
      launchCommand: target => `実行: ${target}`,
      launchRemote: target => `接続先: ${target}`,
      updateTitle: 'MCP サーバーを更新',
      updated: server => `${server} を更新しました`,
      disableTitle: 'MCP サーバーを無効化',
      removeTitle: 'MCP サーバーを削除',
      updateAction: '更新',
      disableAction: '無効化',
      removeAction: '削除',
      disabled: server => `${server} を無効化しました`,
      removed: server => `${server} を削除しました`,
      launchPrevious: target => `変更前: ${target}`,
      launchEnv: keys => `環境変数: ${keys}`,
      launchCwd: dir => `作業ディレクトリ: ${dir}`
    },
    catalogInstall: {
      preparing: 'インストールを準備中…',
      install: 'インストール',
      advanced: '詳細設定',
      skip: 'スキップ',
      installing: 'インストール中…',
      installed: 'インストール済み',
      notInstalled: '未インストール',
      failed: '失敗',
      showNames: '名前を表示',
      hideNames: '名前を隠す',
      skill: name => `スキル ${name}`,
      kind: { plugin: 'プラグイン', skill: 'スキル' },
      tier: { official: '公式', verified: '認証済み', community: 'コミュニティ' },
      targetProfile: profile => `${profile} プロファイルにインストールします`,
      sendFailed: '回答を送信できませんでした。もう一度お試しください。',
      commitLabel: 'コミット',
      subdirLabel: 'フォルダー',
      securityHeading: 'セキュリティ',
      scan: { passed: 'スキャン合格', warnings: 'スキャンで警告あり', failed: 'スキャン不合格' },
      requirementsLabel: '必要条件',
      credentialsHeading: '認証情報'
    },
    thread: {
      loadingSession: 'セッションを読み込み中',
      showEarlier: '以前のメッセージを表示',
      showNewer: '新しいメッセージを表示',
      loadingResponse: 'Hermes が応答を読み込み中',
      waitingForModel: model => `${model} を待機中`,
      waitingForResponse: '応答を待機中',
      waitingForNetwork: host =>
        `ネットワークを待機中: ${host} に接続できません。復旧すると自動で続行します。終了するには停止を押してください。`,
      waitingSlowModel: model => `${model} を待機中 · 通常より時間がかかっています`,
      waitingSlowResponse: '通常より時間がかかっています',
      stillThinking: '思考を継続中',
      reviewingToolOutput: 'ツールの出力を確認中',
      continuingWithModel: model => `${model} で継続中`,
      finishingUp: '仕上げ中',
      resumeWhenBackgroundDone: count =>
        count === 1
          ? 'バックグラウンドタスクの完了後に再開します'
          : `${count} 件のバックグラウンドタスクの完了後に再開します`,
      thinking: '考え中',
      thought: '思考済み',
      thoughtBriefly: '少し思考',
      thoughtFor: duration => `${duration} 思考`,
      worked: '作業しました',
      workedFor: duration => `${duration} 作業`,
      turnDuration: duration => `このターンの所要時間: ${duration}`,
      reviewGroup: count => `自己改善レビュー ${count} 件`,
      today: time => `今日 ${time}`,
      yesterday: time => `昨日 ${time}`,
      copy: 'コピー',
      refresh: '更新',
      moreActions: 'その他のアクション',
      branchNewChat: '新しいチャットでブランチ',
      react: 'リアクション',
      reply: '返信',
      replyingTo: author => `${author}への返信`,
      replyTargetUser: 'あなた',
      replyTargetAgent: 'Hermes',
      cancelReply: '返信をキャンセル',
      dismissError: 'エラーを閉じる',
      errorGenericProvider: 'AI サービス',
      ...jaErrorCard,
      errorCodes: {
        ...jaErrorCodes,
        provider_policy_blocked: {
          title: (provider, model) => `${provider} の設定で ${model || 'このモデル'} がブロックされています`,
          body: provider =>
            `${provider} のプライバシー設定により、このモデルのエンドポイントがすべて除外されています。${provider} で設定を変更するか、別のモデルを選んでください。`
        },
        content_policy_blocked: {
          title: provider => `${provider} がこのメッセージを拒否しました`,
          body: provider => `${provider} の安全フィルターにより拒否されました。メッセージを編集して再送してください。`
        },
        format_error: {
          title: provider => `${provider} がこのリクエストを拒否しました`,
          body: provider =>
            `${provider} はこの会話の構成を受け付けませんでした。プロバイダーを切り替えるか、繰り返し発生する場合は新しいチャットを開始してください。`
        },
        invalid_response: {
          title: '返信を読み取れませんでした',
          body: provider => `${provider} から空または壊れた返信が返されました。少ししてから再試行してください。`
        },
        empty_response: {
          title: '返信を取得できませんでした',
          body: provider => `${provider} はこのメッセージに何も返しませんでした。少ししてから再試行してください。`
        },
        rate_limit: {
          title: provider => `${provider} は現在混み合っています`,
          body: provider => `${provider} のレート制限に達しました。少し待ってから再試行してください。`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model || 'このモデル'} は現在混み合っています`,
          body: (provider, model) =>
            `${model || 'このモデル'} は ${provider} の提供元でレート制限されています（お使いのアカウントの制限ではありません）。少ししてから再試行してください。`
        },
        overloaded: {
          title: provider => `${provider} は現在混み合っています`,
          body: provider =>
            `${provider} は過負荷のため、このリクエストを処理できませんでした。少ししてから再試行してください。`
        },
        server_error: {
          title: provider => `${provider} で問題が発生しています`,
          body: provider => `${provider} がサーバーエラーを返しました。少ししてから再試行してください。`
        },
        timeout: {
          title: provider => `${provider} に接続できません`,
          body: provider => `Hermes は ${provider} に接続できませんでした。接続を確認してから再試行してください。`
        },
        ssl_cert_verification: {
          title: provider => `${provider} との接続を検証できません`,
          body: provider =>
            `プロキシまたは古い証明書ストアが ${provider} への安全な接続をブロックしました。修正方法はセットアップガイドを参照してください。`
        },
        usage_window: {
          title: '含まれる利用量を使い切りました',
          body: 'プランに含まれる利用量はリセットまで使い切りました。続けるには /billing topup でクレジットを追加してください。'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: provider => `${provider} が API キーを拒否しました`,
          body: () => '保存されたキーが無効か、取り消されています。キーを更新してから、メッセージを再送してください。'
        },
        oauth: {
          title: provider => `${provider} に再度サインイン`
        }
      },
      errorDetails: 'エラーの詳細を表示',
      errorHideDetails: 'エラーの詳細を隠す',
      errorDetailsCopy: '詳細をコピー',
      errorCopyRaw: 'エラーをコピー',
      errorContinue: '続行',
      errorOpenProviderSettings: provider => `${provider} の設定を開く`,
      errorOpenSetupGuide: 'セットアップガイドを開く',
      errorSetupGuideLink: 'セットアップガイド',
      errorOpenModelSettings: 'モデル設定を開く',
      errorStartNewChatLink: '新しいチャットを開始',
      errorChooseModelLink: '別のモデルを選ぶ',
      errorRetryAtResetShort: time => `${time} に再試行`,
      errorRateLimitResetBody: (provider, time) => `${provider} のレート制限に達しました。${time} にリセットされます。`,
      errorRateLimitQuotaTitle: provider => `${provider} の利用上限に達しました`,
      errorRateLimitQuotaResetBody: provider =>
        `${provider} の利用上限がリセットされました。再試行すると再送信します。`,
      errorResolvedNote: title => `${title} · 解決済み：その後の返信は届きました。`,
      errorRetry: '再試行',
      errorSwitchToModel: (model, note) => (note ? `${model} に切り替え（${note}）` : `${model} に切り替え`),
      errorSwitchModelFailed: 'モデルを切り替えられませんでした',
      errorUseCredits: 'クレジットで続行を有効にする',
      errorUseCreditsFailed: 'クレジットで続行を有効にできませんでした',
      errorAddCredits: 'クレジットを追加',
      errorOpenBillingSettings: '請求設定を開く',
      errorRetryScheduled: (time, wait) => `${time} に再試行 — 残り ${wait}`,
      errorRetryScheduledCancel: 'キャンセル',
      errorStartNewSession: '新しいセッションを開始',
      errorSwitchProvider: 'プロバイダーを切り替え',
      errorProviderMissing: {
        title: 'AI プロバイダーがまだ接続されていません',
        body: 'プロバイダーを接続してから、メッセージを再送してください。',
        action: 'プロバイダーを接続'
      },
      errorConnectProvider: '別のプロバイダーを使う',
      errorSignInAgain: provider => `${provider} に再度サインイン`,
      errorOauthExpired: provider =>
        `${provider} のサインインが期限切れか取り消されました。続けるには再度サインインしてください。`,
      errorOpenLogs: 'ログを開く',
      errorOpenLogsFailed: 'ログフォルダを開けませんでした',
      errorOpenDesktopLogs: 'デスクトップのログを開く',
      errorSendDiagnostics: '診断情報を送信',
      filesChanged: count => `${count} 件のファイルを変更`,
      reviewChanges: 'レビュー',
      readAloudFailed: '読み上げに失敗しました',
      saidAloud: '音声で伝えた内容',
      youSaid: 'あなたの発言:',
      preparingAudio: '音声を準備中...',
      stopReading: '読み上げを停止',
      readAloud: '読み上げ',
      copyFullResponse: '回答全体をコピー',
      readAloudFullResponseHint: 'Shiftを押しながらクリック: 回答全体を読み上げ',
      contentRefusedNotice: 'このメッセージはモデルの安全フィルターによって拒否されました。別の内容でお試しください。',
      failedTurnRetry: {
        before: 'リクエストは処理されませんでした。まだ実行したい場合は、',
        action: 'もう一度送信',
        after: 'してください。'
      },
      editMessage: 'メッセージを編集',
      pinPrompts: 'プロンプトを固定',
      unpinPrompts: 'プロンプトの固定を解除',
      stop: '停止',
      restorePrevious: '前のチェックポイントに戻す',
      restoreCheckpoint: 'チェックポイントを復元',
      restoreFromHere: 'チェックポイントを復元 — このプロンプトから再実行',
      restoreTitle: 'このチェックポイントに復元しますか？',
      restoreBody: 'このプロンプト以降のメッセージは会話から削除され、ここからプロンプトが再実行されます。',
      restoreConfirm: '復元して再実行',
      restoreNext: '次のチェックポイントに戻す',
      goForward: '進む',
      sendEdited: '編集済みメッセージを送信',
      attachingFile: '添付中…'
    },
    approval: jaApproval,
    clarify: jaClarify,
    themePicker: jaThemePicker,
    tool: {
      copyCode: 'コードをコピー',
      renderingImage: '画像をレンダリング中',
      copyOutput: '出力をコピー',
      copyCommand: 'コマンドをコピー',
      copyContent: 'コンテンツをコピー',
      copyUrl: 'URL をコピー',
      copyResults: '結果をコピー',
      copyQuery: 'クエリをコピー',
      copyFile: 'ファイルをコピー',
      copyPath: 'パスをコピー',
      failedCalls: (count: number) => `失敗したツール呼び出し: ${count}`,
      notRecordedCalls: (count: number) => `記録されていない追加のツール呼び出し: ${count}`,
      drafting: {
        browser: 'ブラウザ操作を準備中…',
        command: 'コマンドを作成中…',
        delegate: 'タスクを準備中…',
        edit: '編集を準備中…',
        lookup: 'ファイルの参照を準備中…',
        other: 'ツール呼び出しを準備中…',
        page: 'ページを開く準備中…',
        search: '検索を準備中…'
      },
      skillActivity: {
        loading: 'スキルを読み込み中',
        loaded: 'スキルを読み込みました',
        loadFailed: 'スキルの読み込みに失敗しました',
        readingResource: 'スキルのリソースを読み込み中',
        readResource: 'スキルのリソースを読み込みました',
        resourceFailed: 'スキルのリソースの読み込みに失敗しました',
        listing: 'スキル一覧を取得中',
        listed: 'スキル一覧を取得しました',
        listFailed: 'スキル一覧の取得に失敗しました',
        unavailable: 'スキルの結果を取得できません'
      },
      outputAlt: 'ツール出力',
      rawResponse: '生の応答',
      copyActivity: 'アクティビティをコピー',
      recoveredOne: '1 つの失敗したステップの後に回復しました',
      recoveredMany: count => `${count} つの失敗したステップの後に回復しました`,
      failedOne: '1 つのステップが失敗しました',
      failedMany: count => `${count} つのステップが失敗しました`,
      statusRunning: '実行中',
      delegateDone: (done, total) => `${total} 件中 ${done} 件完了`,
      delegateRunning: count => `${count} 件実行中`,
      delegateWaiting: count => `${count} 件待機中`,
      delegateCancelled: count => `${count} 件キャンセル`,
      statusError: 'エラー',
      statusRecovered: '回復しました',
      statusDone: '完了',
      resultUnavailable: '結果を取得できません',
      resultInterrupted: '中断されました',
      connectorOutcome: {
        unknown: '結果不明',
        unknownDetail:
          '応答が返ってこなかったため、アプリではすでに実行されている可能性があります。アプリ内の内容を変更する操作なら、再試行する前にアプリで確認してください。'
      },
      memoryWriteNoted: 'メモリへの書き込みを記録',
      previewSummary: size => `プレビューを表示中（合計 ${size}）`,
      previewSummaryUnknown: 'プレビューを表示中',
      showAllOutput: 'すべて表示',
      loadingFullOutput: '読み込み中…',
      loadFullOutputFailed: '完全な出力を読み込めませんでした',
      retryLoadFullOutput: '再試行',
      inputLabel: '入力',
      outputLabel: '出力',
      noOutput: '出力なし。',
      copyInput: '入力をコピー',
      inputTruncated: (shown, total) => `…（${total}文字中${shown}文字を表示 — 全文は「入力をコピー」を使用）`,
      usingIntegration: service => `${service} を使用中`,
      usedIntegration: service => `${service} を使用`,
      usedIntegrationsTwo: (first, second) => `${first} と ${second} を使用`,
      usedIntegrationsMore: (first, second, extra) => `${first}、${second}、他 ${extra} 件を使用`,
      nativeTitles: {
        delegate_task: { done: 'タスクを委任', pending: 'タスクを委任中' },
        desktop_project: { done: 'ワークスペースを更新', pending: 'ワークスペースを更新中' },
        kanban_attach: { done: 'タスクにファイルを添付', pending: 'タスクにファイルを添付中' },
        kanban_attach_url: { done: 'タスクにリンクを添付', pending: 'タスクにリンクを添付中' },
        kanban_attachments: { done: 'タスクの添付ファイルを確認', pending: 'タスクの添付ファイルを確認中' },
        kanban_block: { done: 'タスクをブロック', pending: 'タスクをブロック中' },
        kanban_comment: { done: 'タスクにコメント', pending: 'タスクにコメント中' },
        kanban_complete: { done: 'タスクを完了', pending: 'タスクを完了中' },
        kanban_create: { done: 'タスクを作成', pending: 'タスクを作成中' },
        kanban_heartbeat: { done: 'タスクの進捗を更新', pending: 'タスクの進捗を更新中' },
        kanban_link: { done: 'タスクを関連付け', pending: 'タスクを関連付け中' },
        kanban_list: { done: 'タスクを確認', pending: 'タスクを確認中' },
        kanban_request_changes: { done: 'タスクの変更を依頼', pending: 'タスクの変更を依頼中' },
        kanban_request_review: { done: 'タスクのレビューを依頼', pending: 'タスクのレビューを依頼中' },
        kanban_schedule: { done: 'タスクをスケジュール', pending: 'タスクをスケジュール中' },
        kanban_show: { done: 'タスクを表示', pending: 'タスクを表示中' },
        kanban_unblock: { done: 'タスクのブロックを解除', pending: 'タスクのブロックを解除中' },
        manage_connections: { done: '接続を確認', pending: '接続を確認中' },
        session_search: { done: '過去のチャットを検索', pending: '過去のチャットを検索中' },
        skill_manage: { done: 'スキルを更新', pending: 'スキルを更新中' },
        skill_view: { done: 'スキルを読み込み', pending: 'スキルを読み込み中' },
        skills_list: { done: 'スキル一覧を確認', pending: 'スキル一覧を確認中' },
        text_to_speech: { done: '音声を生成', pending: '音声を生成中' }
      },
      actions: {
        read: '読み取り完了',
        reading: '読み取り中',
        opened: 'オープン済み',
        opening: 'オープン中',
        failedToOpen: 'オープン失敗',
        searched: '検索完了',
        searching: '検索中',
        ran: '実行完了',
        running: '実行中',
        ranCode: 'コード実行完了',
        runningCode: 'スクリプト作成中',
        blocked: 'ブロック済み'
      },
      prefixes: {
        browser: 'ブラウザー',
        web: 'Web'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `「${value}」を${action}`,
        actionTarget: (action, target) => `${target} を${action}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `${prefix} ${action}を実行中`,
        runningTool: action => `${action}を実行中`
      },
      cronRow: {
        savedNotScheduled: '保存済みですが、スケジュール登録に失敗しました',
        running: 'ジョブを設定中',
        leftOut: name => `「${name}」は対象外`,
        leftOutUnnamed: 'ジョブは対象外',
        proposed: name => `「${name}」を提案`,
        proposedUnnamed: 'ジョブを提案',
        done: {
          create: name => `「${name}」を設定しました`,
          update: name => `「${name}」を更新しました`,
          remove: name => `「${name}」を削除しました`,
          pause: name => `「${name}」を一時停止しました`,
          resume: name => `「${name}」を再開しました`
        },
        unnamed: {
          create: 'ジョブを設定しました',
          update: 'ジョブを更新しました',
          remove: 'ジョブを削除しました',
          pause: 'ジョブを一時停止しました',
          resume: 'ジョブを再開しました'
        }
      },
      titles: {
        browser_click: {
          done: 'ページ要素をクリックしました',
          pending: 'ページ要素をクリック中',
          pendingAction: 'クリック中'
        },
        browser_fill: { done: 'フォーム欄に入力しました', pending: 'フォーム欄に入力中', pendingAction: '入力中' },
        browser_navigate: { done: 'ページを開きました', pending: 'ページをオープン中', pendingAction: 'オープン中' },
        browser_snapshot: {
          done: 'ページスナップショットを取得しました',
          pending: 'ページスナップショットを取得中',
          pendingAction: '取得中'
        },
        browser_take_screenshot: {
          done: 'スクリーンショットを取得しました',
          pending: 'スクリーンショットを取得中',
          pendingAction: '取得中'
        },
        browser_type: { done: 'ページに入力しました', pending: 'ページに入力中', pendingAction: '入力中' },
        clarify: { done: '質問しました', pending: '質問中', pendingAction: '質問中' },
        cronjob: { done: 'Cron ジョブ', pending: 'Cron ジョブをスケジュール中', pendingAction: 'スケジュール中' },
        edit_file: { done: 'ファイルを編集しました', pending: 'ファイルを編集中', pendingAction: '編集中' },
        execute_code: { done: 'コードを実行しました', pending: 'スクリプト作成中', pendingAction: 'スクリプト作成中' },
        image_generate: {
          done: '画像を生成しました',
          failed: '画像を生成できませんでした',
          pending: '画像を生成中',
          pendingAction: '生成中'
        },
        list_files: {
          done: 'ファイルを一覧表示しました',
          pending: 'ファイルを一覧表示中',
          pendingAction: '一覧表示中'
        },
        memory: {
          done: 'メモリに保存しました',
          pending: 'メモリに保存中',
          pendingAction: '保存中'
        },
        patch: {
          done: 'ファイルにパッチを適用しました',
          pending: 'ファイルにパッチ適用中',
          pendingAction: 'パッチ適用中'
        },
        read_file: { done: 'ファイルを読み取りました', pending: 'ファイルを読み取り中', pendingAction: '読み取り中' },
        search_files: { done: 'ファイルを検索しました', pending: 'ファイルを検索中', pendingAction: '検索中' },
        session_search_recall: {
          done: 'セッション履歴を検索しました',
          pending: 'セッション履歴を検索中',
          pendingAction: '検索中'
        },
        terminal: { done: 'コマンドを実行しました', pending: 'コマンドを実行中', pendingAction: '実行中' },
        todo: { done: 'Todo を更新しました', pending: 'Todo を更新中', pendingAction: '更新中' },
        vision_analyze: { done: '画像を分析しました', pending: '画像を分析中', pendingAction: '分析中' },
        web_extract: {
          done: 'Web ページを読み取りました',
          pending: 'Web ページを読み取り中',
          pendingAction: '読み取り中'
        },
        web_search: { done: 'Web を検索しました', pending: 'Web を検索中', pendingAction: '検索中' },
        write_file: { done: 'ファイルを編集しました', pending: 'ファイルを編集中', pendingAction: '編集中' }
      }
    }
  },

  prompts: {
    gatewayDisconnected: 'Hermes ゲートウェイが接続されていません',
    sudoSendFailed: 'sudo パスワードを送信できませんでした',
    sudoRequestClosed: 'コマンドはパスワードの待機を終了しました。もう一度実行してください。',
    secretSendFailed: 'シークレットを送信できませんでした',
    sudoTitle: '管理者パスワード',
    sudoDesc:
      'sudo パスワードを入力する前にコマンドを確認してください。Hermes はパスワードをメモリ上に保持し、モデルではなく sudo に渡します。このコマンドと、このセッション内で以降に実行される sudo コマンドに使われます。コマンドの出力は通常どおりモデルに送られます。',
    sudoCommandUnavailable:
      'エージェントからコマンドが提供されていません。会話で確認できない場合はキャンセルしてください。',
    sudoInstallDesc:
      'Bot Screen のパッケージ（TigerVNC + Xfce）をゲートウェイホストにインストールするため、sudo パスワードが必要です。そのホストにのみ送信されます。',
    sudoPlaceholder: 'sudo パスワード',
    secretTitle: 'シークレットが必要です',
    secretDesc: 'Hermes は続行するための認証情報が必要です。',
    secretPlaceholder: 'シークレット値',
    vaultUnlockSendFailed: 'マスターパスワードを送信できませんでした',
    vaultUnlockTitle: name => `${name} のロックを解除`,
    vaultUnlockDesc: name =>
      `エージェントが ${name} に保存されたログインでサイトにサインインしようとしています。このセッションでロック解除するにはマスターパスワードを入力してください。パスワードはこのマシン上の ${name} に直接渡され、保存されることもエージェントに表示されることもありません。`,
    vaultUnlockPlaceholder: 'マスターパスワード',
    vaultUnlockKeepLocked: 'ロックしたまま',
    vaultUnlockConfirm: 'ロック解除',
    vaultSaveSendFailed: 'ログイン情報を保存できませんでした',
    vaultSaveTitle: site => `${site} のログイン情報を保存しますか？`,
    vaultSaveDesc: origin =>
      `Hermes は ${origin} のサインインページに到達しましたが、保存されたログイン情報がありません。ここで一度入力すると、このマシン上で暗号化して保存され、ページに直接入力されます。モデルはパスワードを一切見ません。`,
    vaultSaveIdentifierLabel: 'メールアドレスまたはユーザー名',
    vaultSaveIdentifierPlaceholder: 'you@example.com',
    vaultSavePasswordPlaceholder: 'パスワード',
    vaultSaveFootnote: '保存したログイン情報は「設定 → パスワードとログイン」で管理できます。',
    vaultSaveDecline: '保存しない',
    vaultSaveConfirm: '保存してサインイン',
    vaultCodeSendFailed: 'コードを送信できませんでした',
    vaultCodeTitle: site => `${site} の確認コード`,
    vaultCodeDesc: site =>
      `${site} がワンタイムコード（SMS、メール、または認証アプリ）を求めています。ここに入力すると Hermes がページに入力します。モデルはコードを一切見ません。`,
    vaultCodeLabel: 'コード',
    vaultCodeFootnote:
      'ヒント：「設定 → パスワードとログイン」でこのログインに認証キーを保存すると、Hermes がコードを自動入力します。',
    vaultCodeSkip: 'スキップ',
    vaultCodeConfirm: 'コードを入力'
  },

  desktop: {
    audioReadFailed: '録音した音声を読み取れませんでした',
    sessionOpenFailed: 'このセッションを開けませんでした',
    sessionUnavailable: 'セッションが利用できません',
    sessionOwnerConflictTitle: 'このチャットを開けませんでした',
    sessionOwnerConflictBody:
      '同じ ID の別のチャットがすでに開いています。先にそれを閉じるか、このチャットを新しいウィンドウで開いてください。',
    createSessionFailed: '新しいセッションを作成できませんでした',
    promptFailed: 'プロンプトに失敗しました',
    providerCredentialRequired: '最初のメッセージを送信する前にプロバイダー認証情報を追加してください。',
    emptySlashCommand: '空のスラッシュコマンド',
    slashCommandIgnoredTitle: '添付ファイルは未送信です',
    slashCommandIgnoredBody: 'このコマンドでは添付ファイルは送信されませんでした。入力欄に残っています。',
    desktopCommands: 'デスクトップコマンド',
    skillCommandsAvailable: count => `${count} 件のスキルコマンドが利用可能です。`,
    warningLine: message => `警告: ${message}`,
    yoloArmed: 'このチャットでは YOLO が有効になっています',
    yoloOff: 'YOLO オフ',
    yoloSystem: active => `このセッションの YOLO ${active ? 'オン' : 'オフ'}`,
    yoloTitle: 'YOLO',
    yoloToggleFailed: 'YOLO を切り替えられませんでした',
    profileStatus: current =>
      `プロファイル: ${current}。/profile <name> または「新しいセッション」ピッカーを使って別のプロファイルでチャットを始めてください。`,
    unknownProfile: '不明なプロファイル',
    noProfileNamed: (target, available) => `"${target}" という名前のプロファイルはありません。利用可能: ${available}`,
    newChatsProfile: name => `新しいチャットはプロファイル ${name} を使用します。`,
    setProfileFailed: 'プロファイルの設定に失敗しました',
    sttDisabled: '音声認識は設定で無効になっています。',
    sttCheckFailed: 'このエージェントで音声認識が有効か確認できませんでした。もう一度お試しください。',
    stopFailed: '停止に失敗しました',
    stopRetry: '再試行',
    stopHoldNotStored:
      '停止しましたが、キューの一時停止を保存できませんでした。Hermes を再起動すると、キュー内のメッセージが実行されます。',
    regenerateFailed: '再生成に失敗しました',
    editFailed: '編集に失敗しました',
    editTurnUnavailable: 'このターンはサーバー履歴にありません（圧縮で削除された可能性があります）。',
    rewindTargetUnknown:
      '保存済みのチャットにこのメッセージが見つからなかったため、何も変更していません。少し待ってからもう一度お試しください。',
    resumeFailed: '再開に失敗しました',
    readOnlyTranscriptTitle: '読み取り専用で開きました',
    readOnlyTranscriptBody:
      'この古いチャットを所有するバックエンドがまだ接続されていないため、読み取り専用のトランスクリプトとして開きました。履歴は無事です。バックエンドが所有を認識するまで送信は無効です。',
    readOnlyTranscriptSendBlocked: 'このチャットは読み取り専用トランスクリプトとして開いています。送信は無効です。',
    machineUnreachable: machine => (machine ? `${machine} に接続できません` : 'マシンに接続できません'),
    chatUpdatesPaused: '更新と送信を一時停止中',
    chatReconnecting: 'このチャットを再接続中…',
    sessionReconnectFailed: 'このセッションに再接続できませんでした',
    resumeStrandedTitle: 'このセッションを読み込めませんでした',
    resumeStrandedBody:
      'このセッションへの接続に失敗し、自動再試行も停止しました。ゲートウェイが実行中か確認してから、もう一度お試しください。',
    poolSlotTimeoutBody:
      'すべてのローカルプロファイルバックエンドスロットが使用中です。「設定」→「詳細設定」で「Warm Bot Backends」を増やすか、アイドル状態のバックエンドが解放された後に再試行してください。',
    poolSlotTimeoutOpenSettings: '詳細設定を開く',
    resumeRetry: '再試行',
    nothingToBranch: 'ブランチするものがありません',
    branchNeedsChat: 'ブランチする前にチャットを開始または再開してください。',
    sessionBusy: 'セッションが使用中',
    branchStopCurrent: 'このチャットをブランチする前に現在のターンを停止してください。',
    branchNoText: 'このメッセージにはブランチするテキストがありません。',
    branchHistoryMissing: 'このターンはチャットの保存済み履歴にもうないため、ブランチできません。',
    branchHistoryTooLarge:
      'このチャットは大きすぎて全体を読み込めないため、以前の履歴のターンからはブランチできません。より新しいターンからブランチしてください。',
    branchHistoryUnreadable:
      'チャットの保存済み履歴を読み込めなかったため、このターンはブランチされませんでした。もう一度お試しください。',
    branchTitle: n => `下書き: ブランチ #${n}`,
    branchFailed: 'ブランチに失敗しました',
    deleteFailed: '削除に失敗しました',
    archived: 'アーカイブしました',
    archiveFailed: 'アーカイブに失敗しました',
    restored: '復元しました',
    unarchiveFailed: 'アーカイブ解除に失敗しました',
    cwdChangeFailed: '作業ディレクトリの変更に失敗しました',
    cwdStagedTitle: '作業ディレクトリがステージングされました',
    cwdStagedMessage:
      'このアクティブなセッションへの cwd の変更を適用するにはデスクトップバックエンドを再起動してください。',
    modelSwitchConfirmBody: 'このモデル切り替えには確認が必要です。',
    modelSwitchConfirmLabel: 'それでも切り替える',
    modelSwitchConfirmTitle: (model: string) => `${model} に切り替えますか？`,
    modelSwitchConfirmTitleFallback: 'モデルを切り替えますか？',
    modelSwitchFailed: 'モデルの切り替えに失敗しました',
    modelSwitchKeepLabel: '現在のモデルを維持',
    modelSwitchStaleNotice: '選択が変更されたため、モデルの切り替えは適用されませんでした。',
    hydrationSyncing: (profile: string) => `${profile} を同期中\u2026`,
    sessionExported: 'セッションをエクスポートしました',
    sessionExportFailed: 'セッションをエクスポートできませんでした',
    imageSaved: '画像を保存しました',
    downloadStarted: 'ダウンロードを開始しました',
    restartToUseSaveImage: '画像を保存するには Hermes Desktop を再起動してください。',
    restartToSaveImages: '画像を保存するには Hermes Desktop を再起動してください',
    imageDownloadFailed: '画像のダウンロードに失敗しました',
    openImage: '画像を開く',
    downloadImage: '画像をダウンロード',
    savingImage: '画像を保存中',
    previousImage: '前の画像',
    nextImage: '次の画像',
    zoomIn: '拡大',
    zoomOut: '縮小',
    resetZoom: 'ズームをリセット',
    imagePreviewFailed: '画像のプレビューに失敗しました',
    imageAttach: '画像を添付',
    imageWriteFailed: '画像のディスクへの書き込みに失敗しました。',
    imageAttachFailed: '画像の添付に失敗しました',
    attachFailed: '添付に失敗しました',
    pastedContent: '貼り付けた内容',
    pasteAttachFailed: '貼り付けたテキストを添付できませんでした',
    attachImages: '画像を添付',
    clipboard: 'クリップボード',
    noClipboardImage: 'クリップボードに画像が見つかりません',
    clipboardFileElsewhere:
      'コピーしたファイルはこのコンピューターに保存されていないため（リモートデスクトップ経由でコピーされた可能性があります）、ここに貼り付けられません。先にこのコンピューターのフォルダーに貼り付けてから、そこから添付してください。',
    clipboardPasteFailed: 'クリップボードからの貼り付けに失敗しました',
    dropFiles: 'ファイルをドロップ',
    dropFilesMore: (count: number) => `ほか ${count} 件`,
    handoff: {
      pickPlatform: '送信先を選択',
      success: platform => `${platform} に引き継ぎました。いつでもここで再開できます。`,
      systemNote: platform => `↻ ${platform} に引き継ぎました — いつでもここで再開できます。`,
      failed: error => `引き継ぎに失敗しました: ${error}`,
      timedOut: 'ゲートウェイの待機がタイムアウトしました。`hermes gateway` は起動していますか？'
    }
  },

  tips: {
    close: 'このヒントを今後表示しない',
    items: {
      'new-session': {
        title: '新しく始める',
        text: '新しいチャットは、専用のコンテキスト・ターミナル・作業ディレクトリを持ちます。'
      },
      skills: {
        title: '一度教えれば覚えます',
        text: 'スキルは手順書のフォルダで、必要な場面で Hermes が自分で読み込みます。'
      },
      messaging: {
        title: 'デスクを離れても Hermes',
        text: 'Telegram、Discord、Slack などに接続。同じエージェント、同じ記憶のままです。'
      },
      artifacts: {
        title: 'Hermes が作ったものすべて',
        text: '全セッションの画像・ファイル・リンクを一箇所にまとめています。'
      },
      cron: {
        title: '自動で動く仕事',
        text: 'プロンプトを毎時・毎晩、または cron 式で実行できます。'
      },
      'command-palette': {
        title: 'すべてはこの一箇所から',
        text: 'セッション、設定、スキル、コマンドはすべてパレットから呼び出せます。'
      },
      profiles: {
        title: 'プロファイルは独立しています',
        text: 'それぞれが独自のキー・メモリ・セッションを持つ、別の Hermes です。'
      },
      'composer-mentions': {
        title: 'ファイルとコマンド',
        text: '@ でファイルを会話に取り込み、/ でコマンドを実行できます。'
      },
      'local-runtime-update': {
        title: 'ローカルエンジンの更新があります',
        text: 'ローカルモデルを実行するエンジンを更新します。実行中のローカルリクエストが中断される場合があります。',
        action: '今すぐ更新'
      },
      'right-pane': {
        title: '作業用ペイン',
        text: 'ファイル、ターミナル、レビュー、アプリ内ブラウザはサイドペインにまとまっています。'
      }
    }
  },

  errors: {
    genericFailure: '問題が発生しました',
    boundaryTitle: 'インターフェイスで問題が発生しました',
    boundaryDesc: 'ビューで予期しないエラーが発生しました。チャットと設定は安全です。',
    reloadWindow: 'ウィンドウを再読み込み',
    openLogs: 'ログを開く'
  },

  ui: {
    search: {
      clear: '検索をクリア'
    },
    logs: {
      bottom: 'ログの末尾',
      search: 'ログを検索…',
      top: 'ログの先頭'
    },
    pagination: {
      label: 'ページング',
      previous: '前へ',
      previousAria: '前のページへ',
      next: '次へ',
      nextAria: '次のページへ'
    },
    sidebar: {
      title: 'サイドバー',
      description: 'モバイルサイドバーを表示します。',
      toggle: open => `サイドバーを${open ? '表示' : '非表示'}`
    }
  },
  pageDescriptions: {
    inbox: 'エージェントから届いた結果を新しい順に表示します。',
    library: 'エージェントが作成または保存した画像・ファイル・リンクを、ひとつの場所にまとめます。',
    agent: 'このエージェントにできること、知っていること、そして自律的に動くタイミング。',
    providers: 'このエージェントが利用する AI サービスです。アカウントでサインインするか、キーを追加してください。',
    toolsKeys: 'ウェブ検索や音声など、外部ツールをエージェントが使うためのキーです。',
    mainModel: '新しいチャットが使うモデルと、その思考の深さ。',
    behavior: 'エージェントの話し方と、チャットでの表示内容。',
    projectsDiscovery: 'このコンピューター上でエージェントが作業する場所と、Hermes がプロジェクトを探すフォルダー。'
  },
  freeTier: {
    offer: {
      heading: 'Hermes を使い続ける',
      body: '現在は無料枠をご利用中です。Hermes を使い続けると、いずれ上限に達します。無料の Nous アカウントでサインインすると、より多くの利用枠が使えます。',
      signIn: 'サインイン',
      notNow: '今はしない'
    }
  }
} satisfies TranslationOverrides

export const ja = defineLocale(jaOverrides)

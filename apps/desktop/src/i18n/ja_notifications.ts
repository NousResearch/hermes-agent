// Notification settings copy used when the desktop locale loads.
export const jaNotifications = {
  title: '通知',
  intro: 'アプリ内トーストとは別の、ネイティブのデスクトップ通知です。設定は端末ごとに保存されます。',
  enableAll: '通知を有効にする',
  enableAllDesc: 'オフで以下の通知をすべて無効にします。',
  webPushPolicy: {
    title: '回答が完了したとき',
    inherit: '既定値を使用（オフ）',
    inheritOn: '既定値を使用（オン）',
    on: 'オン',
    off: 'オフ',
    failed: 'この会話の通知設定を保存できませんでした。'
  },
  webPushProfileDefault: {
    label: '回答完了通知の既定値（{profile}）',
    description: '端末間で共有され、このプロフィールの既定値を使用する会話に適用されます。',
    failed: 'プロフィールの既定値を保存できませんでした。',
    unavailable: 'プロフィールの既定値を取得できませんでした。'
  },
  webPushPreview: {
    label: 'メッセージのプレビューを表示',
    description: 'この端末のロック画面に会話のタイトルと最終回答の一部を表示します。オフにすると一般的な通知を表示します。'
  },
  focusedHint: '完了通知は Hermes がバックグラウンドにあるときのみ表示されます。',
  kinds: {
    approval: {
      label: '承認が必要',
      description: 'コマンドが承認または拒否を待っています。'
    },
    input: {
      label: '入力が必要',
      description: 'Hermes が質問したか、パスワードやシークレットを必要としています。'
    },
    turnDone: {
      label: '応答完了',
      description: 'Hermes がバックグラウンドのときにターンが完了しました。'
    },
    turnError: {
      label: 'ターン失敗',
      description: 'バックグラウンドのターンエラー。'
    },
    backgroundDone: {
      label: 'バックグラウンドタスク完了',
      description: 'バックグラウンドのターミナルコマンドが完了しました。'
    },
    inbox: {
      label: 'スケジュール済みジョブの結果',
      description: 'スケジュール済みジョブが完了し、結果が受信トレイに届きました。'
    },
    credits: {
      label: 'クレジット通知',
      description: 'クレジットの利用が停止または復旧しました。'
    },
    plugin: {
      label: 'プラグイン通知',
      description: 'Hermes がバックグラウンドの間に、デスクトッププラグインが通知を送信しました。'
    }
  },
  browserPermission: {
    title: 'ブラウザー通知',
    allow: '許可',
    requestFailed: 'ブラウザーが通知の許可を要求できませんでした。このサイトの通知設定を確認してください。',
    states: {
      default:
        'タブがバックグラウンドにある間、このブラウザーで通知を表示します。許可するまではタブのタイトルだけが点滅します。',
      granted: '許可済み。このタブがバックグラウンドにある間に通知が表示され、タブのタイトルも点滅します。',
      denied: 'このブラウザーのサイト設定でブロックされています。タブのタイトルは引き続き点滅します。',
      insecure: 'HTTPS(Tailscale serve など)が必要です。通常の HTTP ではタブのタイトルだけが点滅します。',
      unsupported: 'このブラウザーは通知を表示できません。タブのタイトルは引き続き点滅します。'
    }
  },
  phonePresence: {
    title: 'スマートフォン通知でのこのコンピューター',
    description: 'このウィンドウがあなたの在席について Hermes に伝える内容です。どう扱うかはスマートフォン通知プラグインが決めます。',
    unsupported: 'このバックエンドでは、スマートフォン通知はアクティビティの影響を受けません。',
    disconnected: '接続されていません。',
    watchingComputer: (time: string) => `このウィンドウで会話を開いている間、このコンピューターを最後に使った時刻が Hermes に伝えられます。最後の入力は${time}前です。`,
    watchingWindow: (time: string) => `このウィンドウで会話を開いている間、このウィンドウを最後に使った時刻が Hermes に伝えられます。最後の入力は${time}前です。`,
    watchingWindowNoInput: 'このウィンドウで会話を開いている間、このウィンドウを最後に使った時刻が Hermes に伝えられます。まだ入力はありません。'
  },
  test: 'テスト通知を送信',
  testTitle: 'Hermes',
  testBody: '通知は正常に動作しています。',
  testSent: 'テストを送信しました。表示されない場合は、OS の通知許可と集中モード／おやすみモードを確認してください。',
  testUnsupported: 'このシステムはネイティブ通知に対応していません。',
  testFailed: 'テスト通知を送信できませんでした。Hermes を再読み込みして、もう一度お試しください。',
  muteSoundsTitle: 'インターフェース音をミュート',
  muteSoundsDesc:
    '完了・ウェイクワード・思考中の自動通知音、触覚フィードバック、OS 通知の音を無効にします。サウンドのプレビューと音声による応答は引き続き再生されます。',
  completionSoundTitle: '完了サウンド',
  completionSoundDesc: 'エージェントのターン終了時に再生されます。プリセットを選んでここで試聴できます。',
  completionSoundPreview: '試聴',
  completionSoundVolumeTitle: '完了サウンドの音量',
  completionSoundVolumeDesc: 'ターン終了時に再生される完了サウンドの音量を調整します。'
}

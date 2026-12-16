import type { MeetCopy } from './types_meet'

export const jaMeet = {
  menuItem: '会議メモ…',
  title: '会議メモ',
  description:
    '同じ部屋での会話のための、ボットなしのメモです。開始するまで何も録音・インストール・送信されず、メモが自動で送信されることはありません。',
  modesHeading: 'メモの取り方',
  modes: {
    typedNotes: '手入力のメモ',
    localMic: 'マイク録音（このデバイスのメモリ内に保持）',
    localCall: 'オンライン通話の音声',
    cloudTranscription: 'クラウド文字起こし',
    joiningBot: '会議ボット'
  },
  destination: {
    thisDevice: 'このデバイス内に留まります',
    externalService: '外部サービスに送信されます',
    meetingParticipants: '参加者として会議に表示されます'
  },
  permission: {
    microphone: 'マイク',
    systemAudio: 'システム音声',
    meetingAdmission: '会議への参加許可',
    externalAccount: '外部アカウント'
  },
  permissionsNone: '権限は不要です',
  providerLabel: (name: string) => `${name} を使用`,
  reason: {
    noLocalRecorder: 'オフ: Hermes にはまだデバイス上の会議レコーダーがありません',
    noCallCapturePlugin: 'オフ: 通話音声を取り込むプラグインがインストールされていません',
    callCaptureInPlugin: (name: string) => `${name} から開始してください`,
    cloudOffByDefault: 'オフ: ここからクラウド文字起こしを開始することはありません',
    botOffByDefault: 'オフ: ここからボットが会議に参加することはありません'
  },
  settingHeading: '参加者はどこにいますか？',
  settingInRoom: '全員がこの部屋にいます',
  settingRemote: 'リモート参加者がいます',
  settingUnsure: 'わからない',
  consentLabel: 'その場の全員がメモを取ることに同意しました',
  recordingConsentLabel: '参加者全員が録音とメモの作成に同意しています',
  refusal: {
    notInRoom: 'ここで開始できるのは対面のメモだけです。リモートや不明な状況では何も開始しません。',
    noConsent: '開始する前に全員の同意を確認してください。',
    modeUnavailable: 'このメモの取り方は利用できません。',
    ownerChanged: '確認後にプロファイルが変わりました。もう一度確認してください。',
    providerChanged: '確認後に文字起こしプロバイダーが変わりました。もう一度確認してください。',
    audioNotReady: '録音する前に音声チェックを完了してください。'
  },
  testMic: 'マイクをテスト',
  micWorksRecordingOff: (reason: string) => `マイクは動作しています。録音はオフのままです — ${reason}`,
  start: 'メモを開始',
  notesHeading: 'メモ',
  notesPlaceholder: 'ここにメモを入力します。このデバイス内に留まります。',
  notesUnsent: 'どこにも送信されません。準備ができたらコピーしてください。',
  copyNotes: 'メモをコピー',
  discardNotes: 'メモを破棄',
  ownerLocked: (owner: string) => `このメモはプロファイル ${owner} のものです。表示するには切り替えてください。`,
  routeMismatch: (agent: string) =>
    `このチャットはプロファイル ${agent} のもので、このウィンドウのアクティブなプロファイルではありません。ここでは会議メモは使えません。アクティブなプロファイルのチャットから開くか、先に ${agent} に切り替えてください。`,
  startRecording: '録音とメモを開始',
  recording: {
    heading: 'マイク録音',
    destination: '保存先: このデバイスのメモリのみ。文字起こし、アップロード、モデルへの送信は行いません。',
    state: {
      starting: '開始中…',
      recording: '録音中',
      paused: '一時停止中',
      stopped: '停止',
      failed: '失敗'
    },
    pause: '一時停止',
    resume: '再開',
    stop: '停止',
    discard: '録音を破棄',
    playback: '録音を再生',
    receipt: (duration: string, size: string) => `マイク音声を ${duration} 録音しました（${size}）。このデバイスのメモリ内にあります。文字起こしなし。保留中のアップロード: 0。`,
    stopCause: {
      user: 'ユーザーが停止しました。',
      hidden: 'ウィンドウが非表示になったため停止しました。',
      sleep: 'コンピューターがスリープまたはロックされたため停止しました。',
      ownerChanged: 'エージェントまたはゲートウェイが変わったため停止しました。',
      disconnected: 'ゲートウェイが切断されたため停止しました。',
      deviceEnded: 'マイクが切断されたため停止しました。',
      limit: 'メモリ内のサイズまたは長さの上限で停止しました。',
      silence: '長い無音のため停止しました。',
      failed: '録音に失敗しました。何も保持されていません。'
    },
    dismissWarning: '会議メモを閉じるとこの録音は破棄されます。何も保存されません。',
    discardedNotice: '会議メモを閉じたため録音を破棄しました。何も保存・送信されていません。',
    ownerLocked: (profile: string) => `この録音を確認するには、元の接続でプロファイル ${profile} に戻ってください。`,
    quiet: {
      toggle: 'マイクが静かなままなら警告してから録音を停止する',
      stopAfterLabel: '停止までの時間',
      minutes: minutes => `${minutes} 分`,
      explain: 'オンにしない限りオフです。Hermes が確認するのは、この録音でこのマイクに届く音の大きさだけです。他の人が話しているかどうかは判断できません。停止の 1 分前に警告が表示され、一時停止中は無音タイマーも止まります。',
      active: minutes => `無音停止オン: このマイクが ${minutes - 1} 分静かなら警告し、${minutes} 分で停止します。`,
      warning: stopIn => `このマイクはしばらく静かです。録音を続けない場合、${stopIn} 後に停止します。`,
      keepRecording: '録音を続ける',
      unavailable: 'この録音では無音停止はオフです: マイクの音量を測定できませんでした。',
      stopped: minutes => `開始前の設定どおり、このマイクが ${minutes} 分静かだったため停止しました。`
    }
  },
  reminder: {
    optIn: '通話の開始時に知らせる',
    optInDetail: 'このエージェントの会議・カレンダープラグインが通話の開始を報告すると、会議メモを開くか確認します。録音や通話への参加は行いません。',
    titled: (title: string) => `${title} が始まります`,
    untitled: '通話が始まります',
    detail: (source: string) => `${source} からの通知。会議メモを開きますか？`,
    openNotes: 'メモを開く',
    decline: '後で',
    unsupported: 'このゲートウェイは通話リマインダーを配信できません。利用するにはゲートウェイの Hermes を更新してください。',
    failed: '通話リマインダーをオンにできませんでした。ゲートウェイの再接続時に Hermes が再試行します。'
  }
} satisfies MeetCopy

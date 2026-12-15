import type { MeetCopy } from './types_meet'

export const jaMeet = {
  menuItem: '会議メモ…',
  title: '会議メモ',
  description:
    '同じ部屋での会話のための、ボットなしのメモです。開始するまで何も録音・インストール・送信されず、メモが自動で送信されることはありません。',
  modesHeading: 'メモの取り方',
  modes: {
    typedNotes: '手入力のメモ',
    localMic: 'マイク（このデバイスで文字起こし）',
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
    localTranscriptionUnverified: 'オフ: 文字起こしがこのデバイス内で行われることを確認できません',
    noLocalRecorder: 'オフ: Hermes にはまだデバイス上の会議レコーダーがありません',
    transcriptionOnGateway: 'オフ: 文字起こしはこのデバイスではなく Hermes ゲートウェイで実行されます',
    transcriptionHosted: 'オフ: 文字起こしにホスト型プロバイダーを使用します',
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
  ownerLocked: (owner: string) => `このメモはプロファイル ${owner} のものです。表示するには切り替えてください。`
} satisfies MeetCopy

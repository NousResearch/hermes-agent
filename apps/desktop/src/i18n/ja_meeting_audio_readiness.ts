import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const jaMeetingAudioReadiness: TranslationOverride<Translations['meetingAudioReadiness']> = {
  title: '会議の音声チェック',
  modeOnline: 'オンライン通話',
  modeInPerson: '対面のメモ',
  micLabel: 'あなたのマイク',
  systemLabel: '他の参加者（システム音声）',
  micIdle: 'まだテストしていません',
  micRequesting: 'マイクの許可を待っています…',
  micMeasuring: '数秒間聞き取ります。何か話してください',
  micHeard: 'マイクが音を拾っています',
  micSilent: '音が検出されませんでした。入力デバイスやミュートスイッチを確認してください。',
  micDenied: 'マイクの許可が拒否されました',
  micNoDevice: 'マイクが見つかりません',
  micInUse: '別のアプリがマイクを使用中です',
  micUnsupported: 'ここではマイクにアクセスできません',
  micPermissionTimeout: '許可の確認に応答がありませんでした。準備ができたら再度テストしてください。',
  micInterrupted: 'テストは完了前に停止しました',
  micError: 'マイクのテストに失敗しました',
  systemUnknown: '相手側の音声を確認できるキャプチャ経路がありません',
  systemUnavailable: '相手側の音声は利用できません',
  systemDenied: 'システム音声の許可が拒否されました',
  systemVerified: 'キャプチャ経路が相手側の音声を確認しました',
  overallReady: 'キャプチャの準備ができました',
  overallChecking: '確認中…',
  overallNeedsMicCheck: 'キャプチャの前にマイクをテストしてください',
  overallMicUnavailable: 'マイクを利用できません',
  overallRemoteAudioUnavailable:
    '準備ができていません：あなたの側だけが記録されます。利用可能な経路では他の参加者の声を聞けません。',
  overallNeedsConfirmation: '続行するにはマイクのみのキャプチャを確認してください',
  testMic: 'マイクをテスト',
  retestMic: 'もう一度テスト',
  cancelTest: 'テストを停止',
  dismiss: '閉じる',
  confirmMicOnly: '自分のマイクだけでキャプチャする（全員が同じ部屋にいます）',
  privacyNote: 'テストは数秒間音量を測るだけです。録音、保存、アップロードは一切行いません。',
  levelLabel: 'マイクの音量'
}

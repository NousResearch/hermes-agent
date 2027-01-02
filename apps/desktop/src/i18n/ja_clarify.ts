import type { ClarifyCopy } from './types_clarify'

export const jaClarify: Partial<ClarifyCopy> = {
  notReady: '明確化リクエストはまだ準備できていません',
  gatewayDisconnected: 'Hermes ゲートウェイが接続されていません',
  sendFailed: '明確化応答を送信できませんでした',
  alreadyClosed: 'この質問はすでに締め切られていたため、回答が使われていない可能性があります。まだ必要な場合は、メッセージとして送信してください。',
  loadingQuestion: '質問を読み込み中…',
  other: 'その他（回答を入力）',
  placeholder: '回答を入力…',
  skip: 'スキップ',
  skipped: 'スキップ済み',
  noAnswer: '回答なし',
  confirmAndContinueLabel: '確定して続行',
  singleSelectHint: '1つ選ぶ',
  multiSelectHint: '該当するものをすべて選択',
  recommended: '（推奨）',
  oneQuestion: '1問',
  questionProgress: (answered, total) => `${total}問中${answered}問回答済み`,
  notDelivered:
    'この質問はアプリに届かなかったため、ここでは回答できません。停止を押してターンを終了し、チャットで返信してください。'
}

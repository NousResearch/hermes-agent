import type { WebhooksCopy } from './types_webhooks'

/** Only the routine destination is translated here; the rest of the page still falls back to English. */
export const jaWebhooks: Pick<WebhooksCopy, 'routine'> = {
  routine: {
    destination: 'イベント受信時の動作',
    destinationAgent: '新しいエージェント実行を開始',
    destinationRoutine: '既存の定期ジョブを実行',
    routine: '定期ジョブ',
    routinePlaceholder: '定期ジョブを選択',
    noRoutines: 'このプロファイルにはまだ定期ジョブがありません。',
    routineRequired: '実行する定期ジョブを選択してください',
    routineHint: 'ジョブ自身の指示、スキル、配信先が適用されます。イベントごとにスケジュールとは別に1回実行されます。',
    eventContext: 'イベントのコンテキスト',
    eventContextPlaceholder: 'この実行でジョブの指示に追加されます（任意）',
    runsRoutine: '実行する定期ジョブ',
    missingRoutine: (id: string) => `見つからない定期ジョブ（${id}）`,
    incomingTitle: '受信Webhook',
    incomingPaused: '一時停止中：これらのWebhookからのイベントは実行されず、抑止されます。',
    allEvents: 'すべてのイベント',
    routeOff: 'オフ',
    listFailed: '一覧を読み込めませんでした。',
    routineUnsupported: 'この機能を使うには、このマシンの Hermes を更新してください。',
    bindingRefused: (name: string) =>
      `このマシンの Hermes は ${name} をその対象なしで保存したため、オフにしました。Hermes を更新してもう一度お試しください。`,
    incomingFailed: '受信 Webhook を読み込めませんでした。'
  }
}

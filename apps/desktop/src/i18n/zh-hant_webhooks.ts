import type { WebhooksCopy } from './types_webhooks'

/** Only the routine destination is translated here; the rest of the page still falls back to English. */
export const zhHantWebhooks: Pick<WebhooksCopy, 'routine'> = {
  routine: {
    destination: '收到事件時',
    destinationAgent: '啟動新的智慧體執行',
    destinationRoutine: '執行現有排程工作',
    routine: '排程工作',
    routinePlaceholder: '選擇排程工作',
    noRoutines: '此設定檔還沒有排程工作。',
    routineRequired: '請選擇要執行的排程工作',
    routineHint: '套用工作自身的指示、技能與傳送設定。每個事件執行一次，與其排程並行。',
    eventContext: '事件內容',
    eventContextPlaceholder: '本次執行時附加到工作的指示（選填）',
    runsRoutine: '執行排程工作',
    missingRoutine: (id: string) => `找不到排程工作（${id}）`,
    incomingTitle: '傳入 Webhook',
    incomingPaused: '已暫停：來自這些 Webhook 的事件會被抑制，不會執行。',
    allEvents: '所有事件',
    routeOff: '關閉',
    listFailed: '無法載入清單。',
    routineUnsupported: '請更新此機器上的 Hermes 以使用此功能。',
    bindingRefused: (name: string) =>
      `此機器上的 Hermes 儲存 ${name} 時未包含該目標，因此已將其關閉。請更新 Hermes 後重試。`,
    incomingFailed: '無法載入傳入的 Webhook。'
  }
}

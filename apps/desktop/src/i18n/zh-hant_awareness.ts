import type { AwarenessCopy } from './types_awareness'

export const zhHantAwareness: AwarenessCopy = {
  watch: {
    title: '讓 Hermes 留意這裡',
    body: 'Hermes 會在這裡讀取新郵件、行程和訊息，告訴你哪些需要你處理。它從不傳送任何內容。',
    learnMore: '留意功能如何運作',
    switchLabel: (name: string) => `讓 Hermes 留意 ${name}`,
    turnedOn: (name: string) => `Hermes 正在留意 ${name}`,
    turnedOff: (name: string) => `Hermes 已停止留意 ${name}`,
    failed: '無法變更留意設定',
    broken: (error: string) => `Hermes 無法檢查此帳號：${error}`,
    lastChecked: (when: string) => `上次檢查 ${when}`,
    notCheckedYet: '尚未檢查',
    paused: '已暫停'
  },
  panel: {
    title: '感知',
    subtitle: '過去 24 小時內留意你的帳號所做的事。',
    empty: 'Hermes 沒有留意任何帳號。開啟一個已連線的應用程式並開啟「讓 Hermes 留意這裡」。',
    loadFailed: '無法載入狀態。',
    retry: '重試',
    wakes: '今日喚醒',
    wakesValue: (used: number, cap: number) => `${used} / ${cap}`,
    triage: '分揀呼叫',
    cost: '費用',
    waiting: '等待摘要',
    quietHours: '勿擾時段',
    quietFrom: '從',
    quietTo: '到',
    quietNow: '目前為勿擾',
    dailyCap: '每日喚醒次數',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帳號',
    saved: '已儲存',
    saveFailed: '無法儲存'
  }
}

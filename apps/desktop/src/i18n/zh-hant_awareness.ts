import type { AwarenessCopy } from './types_awareness'

export const zhHantAwareness: AwarenessCopy = {
  watch: {
    title: '讓 Hermes 留意這裡',
    body: 'Hermes 會在這裡讀取新郵件、行程和訊息，告訴你哪些需要你關注。它從不傳送任何內容。',
    learnMore: '留意功能如何運作',
    switchLabel: (name: string) => `讓 Hermes 留意 ${name}`,
    failed: '無法變更留意設定',
    statusOff: '關閉',
    statusWatching: (detail: string) => `留意中 · ${detail}`,
    lastChecked: (when: string) => `上次檢查 ${when}`,
    couldntCheck: (when: string) => `無法檢查（${when}）`,
    lastWorked: (when: string) => `上次成功 ${when}`,
    notCheckedYet: '尚未檢查',
    paused: '已暫停',
    broken: (name: string) => `Hermes 無法檢查 ${name}。它會再試一次；如果一直這樣，請重新連線。`,
    details: '詳細資料',
    inUseForWatching: '正在用於留意'
  },
  panel: {
    title: '感知',
    subtitle: 'Hermes 在它留意的帳號中注意到的內容。',
    empty: 'Hermes 沒有留意任何帳號。開啟一個已連線的應用程式並開啟「讓 Hermes 留意這裡」。',
    loadFailed: '無法載入。',
    retry: '重試',
    today: '今天',
    settings: '設定',
    steppedIn: 'Hermes 提醒你的次數',
    steppedInValue: (used: number, cap: number) => `今天 ${used} / ${cap}`,
    itemsSorted: '已分揀項目',
    costToday: '今日費用',
    costUnderCent: '不到 $0.01',
    savedForDigest: '留到摘要中',
    items: (count: number) => `${count} 項`,
    quietHours: '勿擾時段',
    quietFrom: '從',
    quietTo: '到',
    quietHint: '只有重要寄件者時 Hermes 才會提醒',
    quietNow: '目前為勿擾',
    dailyCap: '每天最多',
    dailyCapHint: '超出部分 Hermes 會留到摘要中',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帳號',
    saved: '已儲存',
    saveFailed: '無法儲存'
  }
}

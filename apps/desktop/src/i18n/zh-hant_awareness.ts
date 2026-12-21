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
    inUseForWatching: '正在用於留意',
    checkedEvery: (minutes: number) => `每 ${minutes} 分鐘`,
    checkedFewTimesADay: '每天幾次，在你通常活躍的時候',
    inactive: '未執行：其留意工作已關閉或不存在',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes 儲存了一個留意項「${label}」，但它沒有指向這裡任何一個具體的 ${app} 帳戶，所以不會讀取任何帳戶。請先停止它，再為你想要的帳戶開啟留意。`,
    stopThisWatch: '停止此留意',
    lastNeededYou: (reason: string) => `最近需要你處理的：${reason}`,
    lastForDigest: (reason: string) => `最近存入摘要的：${reason}`,
    nameFirst: (app: string) =>
      `請先替這個帳戶命名（在其選單中選擇「重新命名」），這樣 Hermes 才能把它和你的其他 ${app} 帳戶區分開。`,
    pushArrived: (when: string) => `已收到推送更新 ${when}`,
    noLongerConnected: '已不再連線',
    staleSignIn: (name: string) =>
      `Hermes 之前在關注一個已不再連線的 ${name} 登入，因此無法檢查。請為重新連線的帳號開啟關注，以繼續關注。`,
    stopOld: '停止關注舊登入',
    stoppingUnconfirmed: '已停止。Nous Portal 尚未確認；Hermes 會繼續請求，並忽略之後仍傳來的內容。',
    stoppingVendorCleanup: (app: string) =>
      `已停止。Nous Portal 已結束關注；${app} 那邊的清理仍在進行，每小時重試一次。Hermes 會忽略之後仍傳來的內容。`
  },
  panel: {
    title: '感知',
    subtitle: 'Hermes 在它留意的帳號中注意到的內容。',
    empty: 'Hermes 沒有留意任何帳號。開啟一個已連線的應用程式並開啟「讓 Hermes 留意這裡」。',
    loadFailed: '無法載入。',
    retry: '重試',
    today: '今天',
    settings: 'Hermes 何時提醒你',
    steppedIn: (n: number) => `Hermes 今天提醒了你 ${n} 次`,
    dailyLimitReached: (n: number) => `已達每日上限：Hermes 又把 ${n} 則留到了摘要中`,
    itemsSorted: '已分揀項目',
    costToday: '今日費用',
    costUnderCent: '不到 $0.01',
    savedForDigest: '留到摘要中',
    items: (count: number) => `${count} 項`,
    quietHours: '勿擾時段',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to}（${source}）`,
    quietSource: { activity: '根據你平時活躍的時間', config: '依你的設定', default: '一般的夜間時段' },
    quietHint: '只有重要寄件者時 Hermes 才會提醒',
    quietNow: '目前為勿擾',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帳號',
    sortedBy: (model: string) => `由 ${model} 分類`,
    importantPeople: 'Hermes 認為這些人很重要',
    importantPeopleEmpty: '還沒有。Hermes 會從你寫信和回覆的對象中學習。',
    reasons: {
      acted: (_sent: number) => '你很快處理了 Hermes 關於他們的提醒',
      always: (_sent: number) => '你請 Hermes 一律讓他們通過',
      emailed: (_sent: number) => '你寄過郵件給他們',
      emailed_often: (sent: number) => `90 天內你寄過 ${sent} 封郵件給他們`,
      never: (_sent: number) => '你請 Hermes 不要因他們打擾你',
      one_on_ones: (_sent: number) => '你和他們有一對一會議',
      recurring: (_sent: number) => '你們有共同的例行會議',
      reply_hour: (_sent: number) => '你通常一小時內回覆',
      reply_hours: (_sent: number) => '你通常幾小時內回覆',
      slack: (_sent: number) => '你會回覆他們的 Slack 訊息',
      starred: (_sent: number) => '你會為他們的郵件加上星號'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first}，${second}` : first),
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: '在你一天通常開始後不久',
      config: '依你的設定',
      default: '在 Hermes 了解你一天何時開始之前'
    }
  }
}

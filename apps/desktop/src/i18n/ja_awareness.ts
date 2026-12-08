import type { AwarenessCopy } from './types_awareness'

export const jaAwareness: AwarenessCopy = {
  watch: {
    title: 'Hermes に見守らせる',
    body: 'Hermes はここで新着メール・予定・メッセージを読み、あなたの対応が必要なものを知らせます。送信は一切しません。',
    learnMore: '見守りのしくみ',
    switchLabel: (name: string) => `Hermes に ${name} を見守らせる`,
    failed: '見守りを変更できませんでした',
    statusOff: 'オフ',
    statusWatching: (detail: string) => `見守り中 · ${detail}`,
    lastChecked: (when: string) => `最終確認 ${when}`,
    couldntCheck: (when: string) => `確認できませんでした（${when}）`,
    lastWorked: (when: string) => `最後に成功 ${when}`,
    notCheckedYet: 'まだ確認していません',
    paused: '一時停止中',
    broken: (name: string) =>
      `Hermes は ${name} を確認できませんでした。もう一度試します。続くようなら再接続してください。`,
    details: '詳細',
    inUseForWatching: '見守りに使用中'
  },
  panel: {
    title: 'アウェアネス',
    subtitle: '見守り中のアカウントで Hermes が気づいたこと。',
    empty:
      'Hermes はどのアカウントも見守っていません。接続済みのアプリを開き「Hermes に見守らせる」をオンにしてください。',
    loadFailed: '読み込めませんでした。',
    retry: '再試行',
    today: '今日',
    settings: '設定',
    steppedIn: 'Hermes が知らせた回数',
    steppedInValue: (used: number, cap: number) => `今日 ${used} / ${cap}`,
    itemsSorted: '仕分けた項目',
    costToday: '今日の費用',
    costUnderCent: '0.01 ドル未満',
    savedForDigest: 'ダイジェスト用に保存',
    items: (count: number) => `${count} 件`,
    quietHours: 'おやすみ時間',
    quietFrom: '開始',
    quietTo: '終了',
    quietHint: '重要な送信者のときだけ知らせます',
    quietNow: '現在おやすみ時間',
    dailyCap: '1 日の上限',
    dailyCapHint: 'これを超えた分はダイジェストに回します',
    digestAt: '毎日のダイジェスト',
    nextDigest: (when: string) => `次回 ${when}`,
    accounts: '見守り中のアカウント',
    saved: '保存しました',
    saveFailed: '保存できませんでした'
  }
}

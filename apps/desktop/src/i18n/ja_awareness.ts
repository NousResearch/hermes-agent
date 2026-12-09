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
    settings: 'Hermes が知らせるタイミング',
    steppedIn: 'Hermes が知らせた回数',
    steppedInValue: (used: number, cap: number) => `今日 ${used} / ${cap}`,
    itemsSorted: '仕分けた項目',
    costToday: '今日の費用',
    costUnderCent: '0.01 ドル未満',
    savedForDigest: 'ダイジェスト用に保存',
    items: (count: number) => `${count} 件`,
    quietHours: 'おやすみ時間',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to}（${source}）`,
    quietSource: { activity: '普段アクティブな時間から判断', config: '設定どおり', default: '一般的な夜間の時間帯' },
    quietHint: '重要な送信者のときだけ知らせます',
    quietNow: '現在おやすみ時間',
    dailyCap: '1 日の上限',
    digestAt: '毎日のダイジェスト',
    nextDigest: (when: string) => `次回 ${when}`,
    accounts: '見守り中のアカウント',
    sortedBy: (model: string) => `${model} で分類`,
    importantPeople: 'Hermes が重要とみなしている人',
    importantPeopleEmpty: 'まだいません。あなたがメールを送ったり返信したりする相手から学習します。',
    reasons: {
      acted: (_sent: number) => 'この人についての通知にすぐ対応した',
      always: (_sent: number) => '常に通知するよう Hermes に頼んだ',
      emailed: (_sent: number) => 'メールを送ったことがある',
      emailed_often: (sent: number) => `90 日間に ${sent} 回メールを送った`,
      never: (_sent: number) => 'この人のことで邪魔しないよう Hermes に頼んだ',
      one_on_ones: (_sent: number) => '1on1 をしている',
      recurring: (_sent: number) => '定例ミーティングが一緒',
      reply_hour: (_sent: number) => '1 時間以内に返信している',
      reply_hours: (_sent: number) => '数時間以内に返信している',
      slack: (_sent: number) => 'Slack のメッセージに返信している',
      starred: (_sent: number) => 'メールにスターを付けている'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first}、${second}` : first),
    wakeCap: (n: number) => `1 日 ${n} 回まで`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: '普段の一日の始まりの少し後',
      config: '設定どおり',
      default: '一日の始まりを学習するまでの既定値'
    }
  }
}

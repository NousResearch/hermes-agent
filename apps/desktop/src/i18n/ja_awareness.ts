import type { AwarenessCopy } from './types_awareness'

export const jaAwareness: AwarenessCopy = {
  watch: {
    title: 'Hermes に見守らせる',
    body: 'Hermes はここで新着メール・予定・メッセージを読み、対応が必要なものを知らせます。送信は一切しません。',
    learnMore: '見守りのしくみ',
    switchLabel: (name: string) => `Hermes に ${name} を見守らせる`,
    turnedOn: (name: string) => `Hermes は ${name} を見守っています`,
    turnedOff: (name: string) => `Hermes は ${name} の見守りを停止しました`,
    failed: '見守りを変更できませんでした',
    broken: (error: string) => `このアカウントを確認できませんでした: ${error}`,
    lastChecked: (when: string) => `最終確認 ${when}`,
    notCheckedYet: 'まだ確認していません',
    paused: '一時停止中'
  },
  panel: {
    title: 'アウェアネス',
    subtitle: '過去 24 時間にアカウントの見守りが行ったこと。',
    empty:
      'Hermes はどのアカウントも見守っていません。接続済みのアプリを開き「Hermes に見守らせる」をオンにしてください。',
    loadFailed: '状態を読み込めませんでした。',
    retry: '再試行',
    wakes: '今日の起動',
    wakesValue: (used: number, cap: number) => `${used} / ${cap}`,
    triage: '仕分けの呼び出し',
    cost: '費用',
    waiting: 'ダイジェスト待ち',
    quietHours: 'おやすみ時間',
    quietFrom: '開始',
    quietTo: '終了',
    quietNow: '現在おやすみ時間',
    dailyCap: '1 日の起動回数',
    digestAt: '毎日のダイジェスト',
    nextDigest: (when: string) => `次回 ${when}`,
    accounts: '見守り中のアカウント',
    saved: '保存しました',
    saveFailed: '保存できませんでした'
  }
}

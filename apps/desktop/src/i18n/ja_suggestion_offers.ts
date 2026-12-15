import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const jaSuggestionOffers: SuggestionOffersCopy = {
  title: '提案',
  stepLine: '1 回だけのステップ。自分で送信する下書きを開きます。',
  jobLine: (schedule: string) => `自動化 · ${schedule}`,
  forGoal: (goal: string) => `目標: ${goal}`,
  openDraft: '下書きを開く',
  schedule: 'スケジュール',
  dismiss: '閉じる',
  showAll: (count: number) => `すべて表示（${count}）`,
  showFewer: '表示を減らす',
  draftReady: '下に下書きとして開きました。送信するまで何も実行されません。取り消すには消去してください。',
  scheduled: (title: string) => `「${title}」を設定しました。スケジュールどおりに実行されます。`,
  dismissFailed: 'この提案を閉じられませんでした。もう一度お試しください。',
  acceptFailed: 'この提案を開けませんでした。もう一度お試しください。'
}

import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const jaSuggestionOffers: SuggestionOffersCopy = {
  title: '提案',
  stepLine: '1 回だけのステップ。自分で送信する下書きを開きます。',
  jobLine: (schedule: string) => `スケジュールで繰り返し: ${schedule}`,
  forGoal: (goal: string) => `目標: ${goal}`,
  openDraft: '下書きを開く',
  schedule: 'スケジュール',
  dismiss: '閉じる',
  showAll: (count: number) => `すべて表示（${count}）`,
  showFewer: '表示を減らす',
  draftReady:
    '下書きをメッセージ欄に入れました。編集して送信するか、消去して取り消してください。何も実行されていません。',
  scheduled: (title: string) => `「${title}」を設定しました。スケジュールどおりに実行されます。`,
  dismissFailed: 'この提案を閉じられませんでした。もう一度お試しください。',
  acceptFailed: 'この提案を開けませんでした。もう一度お試しください。'
}

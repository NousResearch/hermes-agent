import { jaRecallSources } from './ja_recall_sources'
import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'

type ThreadCopy = Translations['assistant']['thread']

// Error-card copy outside the per-code entries (lib/error-surface-copy.ts): the layer fallbacks used when a
// failure code has no own entry, and the data_policy_denied free-model card with its action labels.
// Partial like the rest of this locale: an untranslated layer falls back to English.
export const jaErrorCard: Pick<ThreadCopy, keyof DataPolicyErrorCopy | 'recallSources'> & {
  [K in 'errorLayerBodies' | 'errorLayers']: Partial<ThreadCopy[K]>
} = {
  recallSources: jaRecallSources,
  errorUpgradePlan: 'プランをアップグレード',
  errorChooseCompressionModel: '圧縮モデルを選ぶ',
  errorDataPolicyFreeModel: {
    title: '無料モデルはこのチャットを読めません',
    body: 'このチャットには接続済みアプリの結果が含まれており、無料モデルはあなたのデータで学習する可能性があります。アップグレードして学習しないモデルを使うか、その結果を含まない新しいチャットを開始してください。'
  },
  errorLayers: {
    auth: '認証エラー',
    billing: 'クレジット不足',
    disk: 'ディスク容量不足',
    endpoint: 'カスタムエンドポイントのエラー',
    gateway: 'メッセージを送信できませんでした',
    generic: 'ターンが失敗しました',
    provider: 'プロバイダーのエラー',
    runtime: 'ローカルランタイムのエラー',
    streaming: 'ストリーミング接続のエラー'
  },
  errorLayerBodies: {
    generic:
      'Hermes の返信中に問題が発生しました。再試行してください。問題が続く場合はエラー詳細をコピーしてください。',
    provider:
      'AI サービスがリクエストを完了できませんでした。少し待って再試行するか、プロバイダーを切り替えてください。',
    endpoint: 'カスタムモデルサーバーに接続できません。サーバーが起動しているか確認し、メッセージを再送してください。',
    streaming: '返信が完了する前に接続が切れました。再試行してもう一度送信してください。'
  }
}

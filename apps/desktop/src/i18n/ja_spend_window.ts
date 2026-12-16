import type { SpendWindowCopy } from './types_spend_window'

export const jaSpendWindow: SpendWindowCopy = {
  custom: 'カスタム',
  from: '開始',
  to: '終了',
  provider: 'プロバイダー',
  source: 'ソース',
  allProviders: 'すべてのプロバイダー',
  allSources: 'すべてのソース',
  export: 'エクスポート',
  exported: '使用期間をエクスポートしました',
  loading: 'リクエストを読み込み中…',
  retry: '再試行',
  empty: 'この期間に記録されたリクエストはありません。',
  invalidRange: '開始より後で、366日以内の終了日時を選んでください。',
  unsupported:
    'この Hermes はまだ個々のリクエストを記録していません。カスタム期間を使うには Hermes を更新してください。',
  kind: '作業',
  requests: 'リクエスト',
  input: '入力',
  cacheRead: 'キャッシュ読み取り',
  cacheWrite: 'キャッシュ書き込み',
  output: '出力',
  observed: '請求額',
  estimated: '推定',
  kinds: { main: 'チャット', child: 'サブエージェント', auxiliary: 'バックグラウンドタスク', total: '合計' },
  observedHint:
    '請求額はプロバイダーが報告した金額、推定は Hermes の価格表による金額です。各リクエストは一度だけ数えます。',
  attributionOff:
    '各リクエストに含まれたツール結果は記録されていません（既定でオフ。記録してもこのコンピューターの外には出ません）。記録するにはターミナルで `hermes config set privacy.local_request_attribution true` を実行し、`hermes insights` で確認してください。',
  unrecorded: (replies, chats) =>
    `この期間の ${chats} 件のチャットにある ${replies} 件の返信には記録されたリクエストがありません（Hermes がリクエストを記録する前の活動）。上の集計には含まれていません。`,
  unpriced: requests => `${requests} 件のリクエストはモデルの価格がありません。`,
  partial: message => `一部のエージェントが応答できませんでした: ${message}`
}

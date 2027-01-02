export const jaModelMenu = {
  pickDeferred: (model: string) => `${model} は次のメッセージから適用されます`,
  search: 'モデルを検索',
  noModels: 'モデルが見つかりません',
  editModels: 'モデルを編集…',
  followDefault: '設定のデフォルトを使用',
  refreshModels: 'モデルを更新',
  refreshModelsUpdated: 'モデル一覧を更新しました。',
  refreshModelsUnchanged: 'モデル一覧に変更はありません。',
  refreshModelsFailed: 'モデル一覧を更新できませんでした。',
  refreshModelsUnreachable: (names: string) => `接続できませんでした: ${names}`,
  refreshModelsFallback: (names: string) => `最新の一覧を取得できません：${names}`,
  catalogStatus: {
    fallback: '最新の一覧を取得できませんでした。内蔵リストの一部のモデルは使えない場合があります。',
    pending: '利用可能なモデルを確認中です。一覧は変わる場合があります。'
  },
  favorites: 'お気に入り',
  addFavorite: 'お気に入りに追加',
  removeFavorite: 'お気に入りから削除',
  favoriteShortcut: '⇧ クリック',
  fast: '高速',
  free: '無料',
  cacheRead: 'キャッシュ読み取り',
  priceTitle: (input: string, output: string, cache: string) =>
    `入力 ${input}/Mtok · 出力 ${output}/Mtok` + (cache ? ` · キャッシュ読み取り ${cache}/Mtok` : ''),
  localSetup: {
    title: 'ローカルで実行 · 無料・プライベート',
    text: (model: string, size: string) => `${model} はこのマシンで動きます · ${size} をダウンロード`,
    action: '設定する'
  },
  limited: '制限中',
  limitedUntil: (time: string) => `${time} まで制限中`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} が利用上限に達しました。${time} にリセットされます。リセット後に使うモデルは今のうちに選べます。`
      : `${provider} が利用上限に達しました。リセット後に使うモデルは今のうちに選べます。`,
  modelResets: (time: string) => `${time} に再開`,
  modelLimitedTip: (time: string) =>
    `このモデルは個別の上限に達しており、${time} に再開します。ここにある他のモデルは引き続き使えます。`,
  allowanceUsed: (percent: string) => `${percent}% 使用済み`,
  allowanceRemaining: (percent: string) => `${percent}% 残り`,
  modelShares: 'モデル別の使用割合',
  usageUnavailable: '現在、使用状況を取得できません',
  usageLastKnown: (percent: number, ago: string) => `残り ${percent}%（${ago}時点）`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `残り ${percent}% · ${time} にリセット` : `残り ${percent}%`,
  poolAccounts: (count: number) => `${count} アカウント`,
  poolLimited: (limited: number, total: number) => `${total} アカウント中 ${limited} 件が制限中`,
  poolAccount: (number: number) => `アカウント ${number}`,
  poolUnknown: '使用量を取得できません',
  sessionExpired: 'セッションの有効期限切れ',
  sessionExpiredDetail: 'セッションの有効期限が切れました。再接続して続行してください。',
  signInExpired: (provider: string) => (provider ? `${provider} のサインインの有効期限が切れました` : 'サインインの有効期限が切れました'),
  poolUnavailable: '再ログインしてください',
  usageTip: (provider: string) => `${provider} は利用上限に近づいています。`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}: 残り ${percent}%、${time} にリセット` : `${label}: 残り ${percent}%`
}

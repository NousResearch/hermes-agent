import type { ImageBriefCopy } from './types_image_brief'

export const jaImageBrief: ImageBriefCopy = {
  menuItem: '画像ブリーフ…',
  title: '画像ブリーフ',
  description: '次に作る画像の下書きです。ここでは何も生成されません。準備ができたらチャットで画像を依頼してください。',
  shapeLabel: '形状',
  shapeNames: { landscape: '横長', square: '正方形', portrait: '縦長' },
  shapeUnset: '未設定',
  textLabel: 'そのまま残すテキスト',
  textPlaceholder: '例：SUMMER SALE',
  textHint: '画像内に一字一句そのまま表示されます。',
  referenceLabel: '参照画像',
  referencePlaceholder: 'パスまたは URL',
  optional: '（任意）',
  starterLabel: 'スターター',
  starterNone: 'なし',
  starterNames: {
    poster: 'ポスター',
    'social-post': 'SNS 投稿',
    infographic: 'インフォグラフィック',
    'product-shot': '製品写真',
    banner: 'バナー'
  },
  backendLabel: '使用中の画像バックエンド',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: '画像バックエンドが設定されていません',
  backendShapes: shapes => `対応形状：${shapes}`,
  providerSize: 'プロバイダーのサイズ',
  converted: (intent, shape, size) =>
    `このバックエンドは「${intent}」の画像を生成できません。代わりに ${shape}（${size}）を使用します。`,
  statusDraft: '下書き（未確認）',
  statusConfirmed: 'このバックエンドで確認済み',
  statusNeedsReconfirm: '確認後にバックエンドが変更されました',
  statusEdited: '確認後に編集されました。次の画像の前にもう一度確認してください',
  changedTarget: (pinned, active) =>
    `確認時の対象：${pinned}。現在のバックエンド：${active}。新しい対象を確認するかブリーフを消去するまで、画像生成は一時停止します。`,
  unsavedHint: '確認する前に変更を保存してください。',
  save: '下書きを保存',
  confirm: '対象を確認',
  confirmChanged: '新しい対象を確認',
  clear: 'ブリーフを消去',
  working: '処理中…',
  loadFailed: 'このバックエンドから画像ブリーフを読み込めませんでした。'
}

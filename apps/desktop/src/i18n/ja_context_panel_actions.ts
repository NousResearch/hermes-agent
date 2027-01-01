import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const jaContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: '会話を圧縮',
    busyHint: '先に実行中の応答を終了するか停止してください',
    confirm: '圧縮',
    hint: '古いコンテキストを要約して空きを作ります。同じ会話を続けられます。',
    question: 'この会話を要約に圧縮しますか？',
    questionNamed: title => `「${title}」を要約に圧縮しますか？`,
    working: '圧縮中…'
  },
  inspect: {
    action: 'システムプロンプトとツールを表示',
    description:
      'この会話の前に Hermes が送信するシステムプロンプトとツール定義です。プロバイダーによっては送信時にプロンプトやツール定義を調整します。',
    failed: 'システムプロンプトとツールを読み込めませんでした',
    filterTools: 'ツールを絞り込む',
    noTools: '一致するツールはありません',
    preamble: '冒頭',
    sourceLive: '実行中のチャットから取得。',
    sourceNone: 'システムプロンプトはまだありません。最初のメッセージを送ると作成されます。',
    sourceStored: 'このチャットに最後に保存された内容です。次のメッセージで再構築されることがあります。',
    systemPrompt: 'システムプロンプト',
    title: 'モデルが受け取る内容',
    tokens: tokens => `約 ${tokens} トークン`,
    tools: count => `ツール定義 (${count})`
  }
}

import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const zhContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: '压缩对话',
    busyHint: '请先完成或停止当前回复',
    confirm: '压缩',
    hint: '总结较早的上下文以腾出空间，继续当前对话。',
    question: '将此对话压缩为摘要？',
    questionNamed: title => `将“${title}”压缩为摘要？`,
    working: '正在压缩…'
  },
  inspect: {
    action: '查看系统提示词和工具',
    description: '在本次对话之前发送的系统提示词和工具定义，与模型收到的完全一致。',
    failed: '无法加载系统提示词和工具',
    filterTools: '筛选工具',
    noTools: '没有匹配的工具',
    preamble: '开头',
    sourceLive: '来自正在运行的对话。',
    sourceNone: '尚无系统提示词，发送第一条消息时生成。',
    sourceStored: '已随此对话保存，下一条消息会发送相同内容。',
    systemPrompt: '系统提示词',
    title: '模型收到的内容',
    tokens: tokens => `约 ${tokens} tokens`,
    tools: count => `工具定义（${count}）`
  }
}

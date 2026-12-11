import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const enContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: 'Compact conversation',
    busyHint: 'Finish or stop the current reply first',
    confirm: 'Compact',
    hint: 'Summarize older context to make room. Continue in this same conversation.',
    question: 'Compress this chat into a summary?',
    questionNamed: title => `Compress “${title}” into a summary?`,
    working: 'Compacting…'
  },
  inspect: {
    action: 'View system prompt and tools',
    description:
      'The system prompt and tool definitions sent ahead of this conversation, exactly as the model gets them.',
    failed: 'Could not load the system prompt and tools',
    filterTools: 'Filter tools',
    noTools: 'No tools match',
    preamble: 'Opening',
    sourceLive: 'Read from the chat as it runs now.',
    sourceNone: 'No system prompt yet. It is built when you send the first message.',
    sourceStored: 'Saved with this chat. The next message sends the same text.',
    systemPrompt: 'System prompt',
    title: 'What the model receives',
    tokens: tokens => `~${tokens} tokens`,
    tools: count => `Tool definitions (${count})`
  }
}

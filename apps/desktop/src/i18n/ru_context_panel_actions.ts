import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const ruContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: 'Сжать диалог',
    busyHint: 'Сначала завершите или остановите текущий ответ',
    confirm: 'Сжать',
    hint: 'Сожмите старый контекст, чтобы освободить место. Разговор продолжится здесь же.',
    question: 'Сжать этот диалог в краткое изложение?',
    questionNamed: title => `Сжать «${title}» в краткое изложение?`,
    working: 'Сжимаю…'
  },
  inspect: {
    action: 'Показать системный промпт и инструменты',
    description:
      'Системный промпт и определения инструментов, которые отправляются перед этим разговором, ровно в том виде, в каком их получает модель.',
    failed: 'Не удалось загрузить системный промпт и инструменты',
    filterTools: 'Фильтр инструментов',
    noTools: 'Подходящих инструментов нет',
    preamble: 'Начало',
    sourceLive: 'Из текущего чата.',
    sourceNone: 'Системного промпта пока нет. Он создаётся при первом сообщении.',
    sourceStored: 'Сохранён с этим чатом. Следующее сообщение отправит тот же текст.',
    systemPrompt: 'Системный промпт',
    title: 'Что получает модель',
    tokens: tokens => `~${tokens} токенов`,
    tools: count => `Определения инструментов (${count})`
  }
}

import type { PersonalitiesTranslations } from './types_personalities'

export const ruPersonalities: PersonalitiesTranslations = {
  custom: 'Своя…',
  edit: 'Изменить',
  delete: 'Удалить',
  createTitle: 'Новая личность',
  editTitle: name => `Изменить ${name}`,
  dialogDescription:
    'Сохраняется у агента, к которому относятся эти настройки. Новые чаты используют её, пока она выбрана.',
  name: 'Имя',
  namePlaceholder: 'например, poet',
  nameHint: 'Одно слово: буквы, цифры, - или _. Переключайтесь на неё в любом чате через /personality.',
  description: 'Описание',
  descriptionPlaceholder: 'Короткая заметка для списков личностей',
  optional: 'необязательно',
  systemPrompt: 'Системный промпт',
  systemPromptPlaceholder: 'Опишите, как Hermes должен говорить и вести себя.',
  errors: {
    nameRequired: 'Введите имя.',
    nameInvalid: 'Используйте одно слово: буквы, цифры, - или _.',
    nameTaken: 'Личность с таким именем уже есть.',
    promptRequired: 'Введите системный промпт.'
  },
  cancel: 'Отмена',
  create: 'Создать',
  save: 'Сохранить',
  deleteTitle: name => `Удалить личность ${name}?`,
  deleteDescription: 'Если она выбрана, новые чаты снова начнутся без личности.',
  deleteUnsupported:
    'Этот агент не может удалять личности отсюда: его Hermes устарел или его конфигурацией управляет пакетный менеджер. Удалите запись там, где хранится его конфигурация.',
  responseStyle: {
    title: 'Стиль ответов',
    scope: p => `Применяется к ${p} · только новые чаты`,
    reset: 'Сбросить',
    resetLabel: 'Сбросить стиль ответов по умолчанию',
    updateRequired: 'Обновите Hermes, чтобы использовать стили ответов. Эта версия сохраняет их, но не применяет к чатам.',
    levels: { less: 'Меньше', default: 'По умолчанию', more: 'Больше' },
    traits: {
      warmth: { label: 'Теплота', hint: 'Насколько дружелюбно и лично звучат ответы' },
      enthusiasm: { label: 'Энтузиазм', hint: 'Сколько энергии и воодушевления в ответах' },
      formatting: { label: 'Форматирование', hint: 'Насколько ответы используют заголовки и списки' },
      emoji: { label: 'Эмодзи', hint: 'Как часто ответы используют эмодзи' }
    }
  }
}

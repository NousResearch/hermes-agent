import type { ImageBriefCopy } from './types_image_brief'

export const ruImageBrief: ImageBriefCopy = {
  menuItem: 'Бриф изображения…',
  title: 'Бриф изображения',
  description:
    'Черновик того, каким должно быть следующее изображение. Здесь ничего не генерируется: попросите изображение в чате, когда будете готовы.',
  shapeLabel: 'Формат',
  shapeNames: { landscape: 'Альбомный', square: 'Квадратный', portrait: 'Портретный' },
  shapeUnset: 'Не задан',
  textLabel: 'Текст без изменений',
  textPlaceholder: 'например, ЛЕТНЯЯ РАСПРОДАЖА',
  textHint: 'Хранится только в этом черновике: упомяните его в чате, если он нужен на изображении.',
  referenceLabel: 'Референс',
  referencePlaceholder: 'Путь или URL',
  optional: '(необязательно)',
  starterLabel: 'Шаблон',
  starterNone: 'Нет',
  starterNames: {
    poster: 'Постер',
    'social-post': 'Пост для соцсетей',
    infographic: 'Инфографика',
    'product-shot': 'Фото товара',
    banner: 'Баннер'
  },
  backendLabel: 'Активный бэкенд изображений',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'Бэкенд изображений не настроен',
  backendShapes: shapes => `Форматы: ${shapes}`,
  providerSize: 'размер провайдера',
  converted: (intent, shape, size) => `Этот бэкенд не умеет формат «${intent}»: будет использован ${shape} (${size}).`,
  statusDraft: 'Черновик, не подтверждён',
  statusConfirmed: 'Подтверждён для этого бэкенда',
  statusNeedsReconfirm: 'Бэкенд изменился после подтверждения',
  statusEdited: 'Изменено после подтверждения: подтвердите снова перед следующим изображением',
  changedTarget: (pinned, active) =>
    `Подтверждено для ${pinned}. Сейчас активен ${active}. Генерация изображений приостановлена, пока вы не подтвердите новую цель или не очистите бриф.`,
  unsavedHint: 'Сохраните изменения перед подтверждением.',
  save: 'Сохранить черновик',
  confirm: 'Подтвердить цель',
  confirmChanged: 'Подтвердить новую цель',
  clear: 'Очистить бриф',
  working: 'Выполняется…',
  loadFailed: 'Не удалось загрузить бриф изображения с этого бэкенда.',
  draftOnly:
    'Текст, референс и шаблон — только заметки черновика: они не отправляются ни модели, ни бэкенду изображений. Подтверждение закрепляет только бэкенд, формат и размер ниже.',
  resolved: (shape, size) => `Будет создано: ${shape} (${size})`,
  resolvedUnset: (shape, size) => `Формат не задан: будет создано ${shape} (${size})`,
  resolvedDefault: 'Будет создано в формате и размере бэкенда по умолчанию',
  staleWarning:
    'Бриф или бэкенд изображений изменился до того, как пришло ваше подтверждение. Ничего не подтверждено: проверьте обновлённые данные и подтвердите снова.'
}

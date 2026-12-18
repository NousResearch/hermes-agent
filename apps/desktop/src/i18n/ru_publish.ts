import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const ruPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: 'Опубликовать',
  tip: 'Опубликовать это приложение для выбранной аудитории',
  title: 'Публикация приложения',
  description:
    'Выберите, кто сможет его открыть. Доступны только аудитории, которые обеспечивает установленный хостинг; иначе это остаётся частным предпросмотром на этом компьютере.',
  loading: 'Проверка установленных хостингов…',
  loadFailed: r => `Не удалось проверить публикацию: ${r}`,
  noHost:
    'Хостинг для публикации не установлен, поэтому ничего не покидает этот компьютер. Это остаётся частным предпросмотром.',
  audienceLegend: 'Кто может открыть',
  audiences: {
    only_me: 'Только я',
    named_people: 'Указанные люди',
    organization: 'Моя организация',
    public: 'Все, у кого есть ссылка'
  },
  enforcedBy: h => `Обеспечивает ${h}`,
  notEnforced: 'Ни один установленный хостинг не обеспечивает эту аудиторию',
  hostLegend: 'Хостинг',
  viewersLabel: 'Кто может открыть',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `Загружает файлов: ${f} (${s}) из ${d} на ${h}.`,
  publish: 'Опубликовать',
  releaseUpdate: 'Выпустить обновление по той же ссылке',
  working: 'Выполняется…',
  checkStatus: 'Проверить статус',
  withdraw: 'Снять с публикации',
  liveBadge: 'Опубликовано',
  draftBadge: 'Есть изменения',
  withdrawnBadge: 'Снято',
  recordLine: (h, r, a) => `${h} · ревизия ${r} · ${a}`,
  viewersLine: v => `Доступно: ${v}`,
  draftNote: r => `Изменено после публикации: по ссылке всё ещё ревизия ${r}.`,
  withdrawnNote: 'Хостинг подтвердил, что больше не отдаёт её. Ваши файлы не изменены.',
  lastError: m => `Последняя попытка не удалась: ${m}`
}

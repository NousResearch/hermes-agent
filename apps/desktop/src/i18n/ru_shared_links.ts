import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const ruSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'Общие ссылки',
  intro:
    'Чаты, которые этот агент опубликовал через плагин публикации. «Отозвать» удаляет публичную копию; «Забыть» лишь убирает запись из списка, а ссылка продолжает работать.',
  emptyTitle: 'Нет общих ссылок',
  emptyDesc: 'Здесь появятся чаты, которыми вы поделились через /share (плагин Session Share).',
  unsupported: 'Эта версия Hermes пока не умеет показывать общие ссылки. Обновите её, чтобы управлять ими здесь.',
  failedLoad: 'Не удалось загрузить общие ссылки',
  selectAll: 'Выбрать все активные ссылки',
  revoke: 'Отозвать',
  retry: 'Повторить',
  retryFailed: 'Повторить неудачные',
  check: 'Проверить',
  checkFailed: 'Не удалось проверить ссылку',
  forget: 'Забыть',
  forgetTitle: 'Забыть эту запись?',
  forgetBody: 'Её забудет только этот список. Ссылка останется публичной для всех, у кого она есть.',
  forgetFailed: 'Не удалось забыть запись',
  revokeFailed: 'Не удалось отозвать ссылки',
  recipientCopies: 'Тот, кто уже открыл ссылку, мог сохранить копию; отзыв её не удалит.',
  statusShared: 'Опубликовано',
  statusRevoked: 'Отозвано',
  verifiedLive: 'Ссылка открывается',
  verifiedGone: 'Ссылка больше не открывается',
  audienceLink: 'Все, у кого есть ссылка',
  revokeConfirmTitle: n => `Отозвать общие ссылки: ${n}?`,
  revokeSelected: n => `Отозвать (${n})`,
  revokedCount: n => `Отозвано ссылок: ${n}.`,
  partialFailure: (failed, total) =>
    `Не удалось отозвать ${failed} из ${total}. Они всё ещё опубликованы; повторите, когда сервис будет доступен.`,
  lastError: message => `Последняя попытка не удалась: ${message}`,
  chats: n => `Чатов: ${n}`,
  select: id => `Выбрать ${id}`
}

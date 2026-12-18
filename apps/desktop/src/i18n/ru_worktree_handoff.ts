import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const ruWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'Перенести работу в основной checkout',
  moveBack: name => `Вернуть работу в ${name}`,
  titleToMain: 'Перенести работу в основной checkout',
  description: (branch, to) =>
    `Переключает ${to} на ${branch} вместе с незакоммиченными изменениями и переносит туда этот чат. Покинутая папка остаётся чистой.`,
  thisCommit: 'этот коммит',
  ahead: count => `Впереди на коммитов: ${count}`,
  changes: count => `Незакоммиченных изменений переносится вместе с веткой: ${count}`,
  noChanges: 'Нет незакоммиченных изменений',
  stagedKept: 'Подготовленные (staged) изменения остаются подготовленными.',
  ignoredStay: 'Игнорируемые файлы (например, .env и результаты сборки) остаются на месте.',
  status: { added: 'новый', deleted: 'удалён', modified: 'изменён', untracked: 'не отслеживается' },
  checking: 'Проверяем оба checkout…',
  checkFailed: 'Не удалось проверить checkout',
  move: 'Перенести работу',
  moving: 'Переносим…',
  blockDestinationDirty: where =>
    `В ${where} есть незакоммиченные изменения. Закоммитьте их или уберите в stash, затем повторите перенос. Ничего не изменено.`,
  blockOverlap: paths => `Изменено в обоих местах: ${paths}`,
  blockOperation: (where, operation) => `В ${where} выполняется ${operation}. Сначала завершите или прервите его.`,
  blockHandoffRunning:
    'Другое окно Hermes ещё переносит работу в этом репозитории. Дождитесь завершения и попробуйте снова. Ничего не изменено.',
  blockLocked: where => `Git занят в ${where} (index.lock). Дождитесь завершения и попробуйте снова.`,
  blockDifferentRepo: 'Эти папки принадлежат разным репозиториям.',
  blockSameCheckout: 'Этот чат уже работает в этом checkout.',
  blockNoCommit: 'В этом checkout ещё нет коммитов.',
  blockBusyChat: 'В одной из этих папок ещё работает чат. Дождитесь его завершения.',
  movedTitle: 'Работа перенесена',
  movedBody: (branch, to) => `${branch} и изменения теперь в ${to}.`,
  unwoundTitle: 'Ничего не перенесено',
  unwoundBody: reason => `Перенос не удался, оба checkout возвращены в прежнее состояние. ${reason}`,
  unwindFailedTitle: 'Перенос остановился на полпути',
  unwindFailedBody: (ref, where) =>
    `Ваша работа сохранена в ${ref}. Чтобы восстановить её в ${where}, выполните: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'Работа возвращена',
  rebindFailedBody: 'Чат не смог сменить папку, поэтому работа возвращена на прежнее место.',
  returnFailedTitle: 'Не удалось вернуть работу',
  returnFailedBody: (where, reason) =>
    `Чат не смог сменить папку, и вернуть работу не удалось. Ваша работа по-прежнему в ${where}. ${reason}`,
  seedToggle: 'Взять незакоммиченные изменения',
  seedHint: 'Копирует отмеченные файлы в новый worktree. Этот checkout не меняется.',
  seedUntrackedHint: 'Новые файлы копируются, только если вы их отметите. Игнорируемые файлы не копируются никогда.',
  seedNone: 'В этом checkout нет незакоммиченных изменений.',
  seedCount: (selected, total) => `Файлов: ${selected} из ${total}`,
  seedConflict: 'Отмеченные изменения не применяются к этой базе без конфликтов, поэтому worktree не создан.'
}

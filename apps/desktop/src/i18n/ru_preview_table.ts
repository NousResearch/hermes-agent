import { RU_PLURAL } from './ru_plural'
import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const ruPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows.toLocaleString('ru')} ${RU_PLURAL(rows, 'строка', 'строки', 'строк')} · ${columns.toLocaleString('ru')} ${RU_PLURAL(columns, 'столбец', 'столбца', 'столбцов')}`,
  range: (first, last, total) =>
    `Строки ${first.toLocaleString('ru')}–${last.toLocaleString('ru')} из ${total.toLocaleString('ru')}`,
  columnsClipped: (shown, total) => `Показано ${shown.toLocaleString('ru')} из ${total.toLocaleString('ru')} столбцов`,
  partialFile: 'Подсчёт охватывает только загруженную часть файла.',
  viewOnly: 'Сортировка меняет только этот вид; файл не изменяется.',
  empty: 'Файл пуст.',
  unterminatedQuote: 'Поле в кавычках не закрыто. Переключитесь на «Исходник», чтобы проверить файл.',
  column: index => `Столбец ${index}`,
  regionLabel: label => `Таблица ${label}`,
  sortBy: name => `Сортировать по «${name}»`,
  missing: 'нет значения',
  emptyText: 'Пустой текст'
}

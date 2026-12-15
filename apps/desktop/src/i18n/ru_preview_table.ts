import type { Translations } from './types'

function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10
  const mod100 = n % 100

  if (mod10 === 1 && mod100 !== 11) {
    return one
  }

  return mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14) ? few : many
}

// The CSV/TSV table view in the file preview (`preview.table`).
export const ruPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows.toLocaleString('ru')} ${plural(rows, 'строка', 'строки', 'строк')} · ${columns.toLocaleString('ru')} ${plural(columns, 'столбец', 'столбца', 'столбцов')}`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `Показано ${shownRows.toLocaleString('ru')} из ${totalRows.toLocaleString('ru')} строк, ${shownColumns} из ${totalColumns} столбцов`
      : `Показано ${shownRows.toLocaleString('ru')} из ${totalRows.toLocaleString('ru')} строк`,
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

import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The words of the Library's file previews, side pane and image comparison (library-copy.ts has
 *  the page's own). */
export interface LibraryPreviewCopy {
  previousFile: string
  nextFile: string
  rendered: string
  source: string
  openFile: string
  noPreview: string
  cannotPlay: string
  truncated: string
  rowsShown: (rows: number) => string
  pane: string
  beside: string
  fullPage: string
  compare: string
  stopComparing: string
  swapImages: string
  compared: (left: string, right: string) => string
}

const en: LibraryPreviewCopy = {
  previousFile: 'Previous file',
  nextFile: 'Next file',
  rendered: 'Preview',
  source: 'Source',
  openFile: 'Open file',
  noPreview: 'This file has no preview here.',
  cannotPlay: 'This file cannot be played here.',
  truncated: 'Only the start of this file is shown.',
  rowsShown: rows => `Showing the first ${rows} rows.`,
  pane: 'Preview',
  beside: 'Show beside the list',
  fullPage: 'Show on the full page',
  compare: 'Compare',
  stopComparing: 'Stop comparing',
  swapImages: 'Swap images',
  compared: (left, right) => `${left} compared with ${right}`
}

const fr: LibraryPreviewCopy = {
  previousFile: 'Fichier précédent',
  nextFile: 'Fichier suivant',
  rendered: 'Aperçu',
  source: 'Source',
  openFile: 'Ouvrir le fichier',
  noPreview: 'Aucun aperçu disponible ici pour ce fichier.',
  cannotPlay: 'Ce fichier ne peut pas être lu ici.',
  truncated: 'Seul le début de ce fichier est affiché.',
  rowsShown: rows => `Affichage des ${rows} premières lignes.`,
  pane: 'Aperçu',
  beside: 'Afficher à côté de la liste',
  fullPage: 'Afficher en pleine page',
  compare: 'Comparer',
  stopComparing: 'Arrêter la comparaison',
  swapImages: 'Permuter les images',
  compared: (left, right) => `${left} comparé à ${right}`
}

const de: LibraryPreviewCopy = {
  previousFile: 'Vorherige Datei',
  nextFile: 'Nächste Datei',
  rendered: 'Vorschau',
  source: 'Quelltext',
  openFile: 'Datei öffnen',
  noPreview: 'Für diese Datei gibt es hier keine Vorschau.',
  cannotPlay: 'Diese Datei kann hier nicht abgespielt werden.',
  truncated: 'Nur der Anfang dieser Datei wird angezeigt.',
  rowsShown: rows => `Die ersten ${rows} Zeilen werden angezeigt.`,
  pane: 'Vorschau',
  beside: 'Neben der Liste anzeigen',
  fullPage: 'Auf der ganzen Seite anzeigen',
  compare: 'Vergleichen',
  stopComparing: 'Vergleich beenden',
  swapImages: 'Bilder tauschen',
  compared: (left, right) => `${left} im Vergleich mit ${right}`
}

const es: LibraryPreviewCopy = {
  previousFile: 'Archivo anterior',
  nextFile: 'Archivo siguiente',
  rendered: 'Vista previa',
  source: 'Código fuente',
  openFile: 'Abrir archivo',
  noPreview: 'Este archivo no tiene vista previa aquí.',
  cannotPlay: 'Este archivo no se puede reproducir aquí.',
  truncated: 'Solo se muestra el principio de este archivo.',
  rowsShown: rows => `Se muestran las primeras ${rows} filas.`,
  pane: 'Vista previa',
  beside: 'Mostrar junto a la lista',
  fullPage: 'Mostrar en la página completa',
  compare: 'Comparar',
  stopComparing: 'Dejar de comparar',
  swapImages: 'Intercambiar imágenes',
  compared: (left, right) => `${left} comparado con ${right}`
}

const ja: LibraryPreviewCopy = {
  previousFile: '前のファイル',
  nextFile: '次のファイル',
  rendered: 'プレビュー',
  source: 'ソース',
  openFile: 'ファイルを開く',
  noPreview: 'このファイルはここではプレビューできません。',
  cannotPlay: 'このファイルはここでは再生できません。',
  truncated: 'このファイルの先頭部分のみ表示しています。',
  rowsShown: rows => `最初の ${rows} 行を表示しています。`,
  pane: 'プレビュー',
  beside: 'リストの横に表示',
  fullPage: 'ページ全体に表示',
  compare: '比較',
  stopComparing: '比較を終了',
  swapImages: '画像を入れ替え',
  compared: (left, right) => `${left} と ${right} の比較`
}

const zh: LibraryPreviewCopy = {
  previousFile: '上一个文件',
  nextFile: '下一个文件',
  rendered: '预览',
  source: '源代码',
  openFile: '打开文件',
  noPreview: '此文件无法在这里预览。',
  cannotPlay: '此文件无法在这里播放。',
  truncated: '仅显示此文件的开头部分。',
  rowsShown: rows => `显示前 ${rows} 行。`,
  pane: '预览',
  beside: '在列表旁显示',
  fullPage: '整页显示',
  compare: '对比',
  stopComparing: '结束对比',
  swapImages: '交换图片',
  compared: (left, right) => `${left} 与 ${right} 对比`
}

const zhHant: LibraryPreviewCopy = {
  previousFile: '上一個檔案',
  nextFile: '下一個檔案',
  rendered: '預覽',
  source: '原始碼',
  openFile: '開啟檔案',
  noPreview: '此檔案無法在這裡預覽。',
  cannotPlay: '此檔案無法在這裡播放。',
  truncated: '僅顯示此檔案的開頭部分。',
  rowsShown: rows => `顯示前 ${rows} 列。`,
  pane: '預覽',
  beside: '在清單旁顯示',
  fullPage: '整頁顯示',
  compare: '比較',
  stopComparing: '結束比較',
  swapImages: '交換圖片',
  compared: (left, right) => `${left} 與 ${right} 比較`
}

const ru: LibraryPreviewCopy = {
  previousFile: 'Предыдущий файл',
  nextFile: 'Следующий файл',
  rendered: 'Просмотр',
  source: 'Исходный текст',
  openFile: 'Открыть файл',
  noPreview: 'Просмотр этого файла здесь недоступен.',
  cannotPlay: 'Этот файл нельзя воспроизвести здесь.',
  truncated: 'Показано только начало файла.',
  rowsShown: rows => `Показаны первые строки: ${rows}.`,
  pane: 'Просмотр',
  beside: 'Показать рядом со списком',
  fullPage: 'Показать на всей странице',
  compare: 'Сравнить',
  stopComparing: 'Завершить сравнение',
  swapImages: 'Поменять изображения местами',
  compared: (left, right) => `${left} в сравнении с ${right}`
}

const ar: LibraryPreviewCopy = {
  previousFile: 'الملف السابق',
  nextFile: 'الملف التالي',
  rendered: 'معاينة',
  source: 'المصدر',
  openFile: 'فتح الملف',
  noPreview: 'لا تتوفر معاينة لهذا الملف هنا.',
  cannotPlay: 'لا يمكن تشغيل هذا الملف هنا.',
  truncated: 'يظهر أول هذا الملف فقط.',
  rowsShown: rows => `تظهر أول ${rows} من الصفوف.`,
  pane: 'معاينة',
  beside: 'عرض بجانب القائمة',
  fullPage: 'عرض على الصفحة كاملة',
  compare: 'مقارنة',
  stopComparing: 'إيقاف المقارنة',
  swapImages: 'تبديل الصورتين',
  compared: (left, right) => `${left} مقارنةً بـ ${right}`
}

const cs: LibraryPreviewCopy = {
  previousFile: 'Předchozí soubor',
  nextFile: 'Další soubor',
  rendered: 'Náhled',
  source: 'Zdroj',
  openFile: 'Otevřít soubor',
  noPreview: 'Náhled tohoto souboru zde není k dispozici.',
  cannotPlay: 'Tento soubor zde nelze přehrát.',
  truncated: 'Zobrazuje se jen začátek souboru.',
  rowsShown: rows =>
    rows === 1
      ? `Zobrazuje se jen ${rows}. řádek.`
      : rows >= 2 && rows <= 4
        ? `Zobrazují se jen první ${rows} řádky.`
        : `Zobrazuje se jen prvních ${rows} řádků.`,
  pane: 'Náhled',
  beside: 'Zobrazit vedle seznamu',
  fullPage: 'Zobrazit na celé stránce',
  compare: 'Porovnat',
  stopComparing: 'Ukončit porovnávání',
  swapImages: 'Prohodit obrázky',
  compared: (left, right) => `Porovnání obrázků: ${left} a ${right}`
}

const COPY: Record<BundledLocale, LibraryPreviewCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const libraryPreviewCopy = redesignCopy('libraryPreview', COPY)

export function useLibraryPreviewCopy(): LibraryPreviewCopy {
  return libraryPreviewCopy(useI18n().locale)
}

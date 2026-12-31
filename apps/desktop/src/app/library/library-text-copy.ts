import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { TextProblemReason } from './library-text-search'

/** The Library's "search inside files" words, beside `library-copy.ts`. */
export interface LibraryTextCopy {
  title: string
  start: (files: number) => string
  hint: string
  stop: string
  again: string
  running: string
  progress: (done: number, total: number) => string
  done: (files: number) => string
  none: (phrase: string, files: number) => string
  stopped: (done: number, total: number) => string
  limited: (files: number) => string
  problems: (files: number) => string
  reasons: Record<TextProblemReason, string>
}

const en: LibraryTextCopy = {
  title: 'Inside files',
  start: n => `Search inside ${n} text ${n === 1 ? 'file' : 'files'}`,
  hint: 'Reads the text files in your Library. Nothing is changed.',
  stop: 'Stop',
  again: 'Search again',
  running: 'Searching inside files…',
  progress: (done, total) => `${done} of ${total}`,
  done: n => `Searched ${n} text ${n === 1 ? 'file' : 'files'}.`,
  none: (phrase, n) => `“${phrase}” isn’t in the ${n} text ${n === 1 ? 'file' : 'files'} searched.`,
  stopped: (done, total) => `Stopped after ${done} of ${total} files.`,
  limited: n => `${n} older ${n === 1 ? 'file was' : 'files were'} left out to keep the search small.`,
  problems: n => `${n} ${n === 1 ? 'file' : 'files'} not fully searched`,
  reasons: {
    network: 'on a network share, not opened',
    partial: 'too large, only the first part was searched',
    unreadable: 'couldn’t be read as text'
  }
}

const fr: LibraryTextCopy = {
  title: 'Dans les fichiers',
  start: n => `Chercher dans ${n} ${n === 1 ? 'fichier texte' : 'fichiers texte'}`,
  hint: 'Lit les fichiers texte de votre bibliothèque. Rien n’est modifié.',
  stop: 'Arrêter',
  again: 'Chercher à nouveau',
  running: 'Recherche dans les fichiers…',
  progress: (done, total) => `${done} sur ${total}`,
  done: n => `Fichiers texte parcourus : ${n}.`,
  none: (phrase, n) => `« ${phrase} » est introuvable. Fichiers texte parcourus : ${n}.`,
  stopped: (done, total) => `Arrêté après ${done} fichiers sur ${total}.`,
  limited: n => `Fichiers plus anciens laissés de côté pour limiter la recherche : ${n}.`,
  problems: n => `Fichiers non parcourus en entier : ${n}`,
  reasons: {
    network: 'sur un partage réseau, non ouvert',
    partial: 'trop volumineux, seul le début a été parcouru',
    unreadable: 'illisible comme texte'
  }
}

const de: LibraryTextCopy = {
  title: 'In Dateien',
  start: n => `In ${n} ${n === 1 ? 'Textdatei' : 'Textdateien'} suchen`,
  hint: 'Liest die Textdateien in deiner Bibliothek. Nichts wird geändert.',
  stop: 'Stopp',
  again: 'Erneut suchen',
  running: 'Dateien werden durchsucht…',
  progress: (done, total) => `${done} von ${total}`,
  done: n => `Durchsuchte Textdateien: ${n}.`,
  none: (phrase, n) => `„${phrase}“ wurde nicht gefunden. Durchsuchte Textdateien: ${n}.`,
  stopped: (done, total) => `Nach ${done} von ${total} Dateien gestoppt.`,
  limited: n => `Ältere Dateien, die ausgelassen wurden, um die Suche klein zu halten: ${n}.`,
  problems: n => `Nicht vollständig durchsuchte Dateien: ${n}`,
  reasons: {
    network: 'auf einer Netzwerkfreigabe, nicht geöffnet',
    partial: 'zu groß, nur der Anfang wurde durchsucht',
    unreadable: 'nicht als Text lesbar'
  }
}

const es: LibraryTextCopy = {
  title: 'Dentro de los archivos',
  start: n => `Buscar dentro de ${n} ${n === 1 ? 'archivo de texto' : 'archivos de texto'}`,
  hint: 'Lee los archivos de texto de tu biblioteca. No se cambia nada.',
  stop: 'Detener',
  again: 'Buscar de nuevo',
  running: 'Buscando dentro de los archivos…',
  progress: (done, total) => `${done} de ${total}`,
  done: n => `Archivos de texto revisados: ${n}.`,
  none: (phrase, n) => `No se encontró «${phrase}». Archivos de texto revisados: ${n}.`,
  stopped: (done, total) => `Detenido tras ${done} de ${total} archivos.`,
  limited: n => `Archivos más antiguos omitidos para limitar la búsqueda: ${n}.`,
  problems: n => `Archivos no revisados por completo: ${n}`,
  reasons: {
    network: 'en un recurso compartido de red, no se abrió',
    partial: 'demasiado grande, solo se revisó el principio',
    unreadable: 'no se pudo leer como texto'
  }
}

const ja: LibraryTextCopy = {
  title: 'ファイルの内容',
  start: n => `${n} 件のテキストファイルの内容を検索`,
  hint: 'ライブラリ内のテキストファイルを読み取ります。変更はしません。',
  stop: '停止',
  again: 'もう一度検索',
  running: 'ファイルの内容を検索中…',
  progress: (done, total) => `${done} / ${total}`,
  done: n => `${n} 件のテキストファイルを検索しました。`,
  none: (phrase, n) => `検索した ${n} 件のテキストファイルに「${phrase}」はありません。`,
  stopped: (done, total) => `${total} 件中 ${done} 件で停止しました。`,
  limited: n => `検索範囲を抑えるため、古いファイル ${n} 件は対象外です。`,
  problems: n => `完全には検索できなかったファイル: ${n} 件`,
  reasons: {
    network: 'ネットワーク共有上のため開いていません',
    partial: '大きすぎるため先頭部分のみ検索しました',
    unreadable: 'テキストとして読み取れませんでした'
  }
}

const zh: LibraryTextCopy = {
  title: '文件内容',
  start: n => `在 ${n} 个文本文件中搜索`,
  hint: '只读取资料库中的文本文件，不做任何更改。',
  stop: '停止',
  again: '重新搜索',
  running: '正在搜索文件内容…',
  progress: (done, total) => `${done} / ${total}`,
  done: n => `已搜索 ${n} 个文本文件。`,
  none: (phrase, n) => `在已搜索的 ${n} 个文本文件中未找到“${phrase}”。`,
  stopped: (done, total) => `已停止，搜索了 ${total} 个文件中的 ${done} 个。`,
  limited: n => `为控制搜索范围，跳过了 ${n} 个较早的文件。`,
  problems: n => `${n} 个文件未完整搜索`,
  reasons: {
    network: '位于网络共享，未打开',
    partial: '文件过大，仅搜索了开头部分',
    unreadable: '无法作为文本读取'
  }
}

const zhHant: LibraryTextCopy = {
  title: '檔案內容',
  start: n => `在 ${n} 個文字檔中搜尋`,
  hint: '只讀取資料庫中的文字檔，不做任何變更。',
  stop: '停止',
  again: '重新搜尋',
  running: '正在搜尋檔案內容…',
  progress: (done, total) => `${done} / ${total}`,
  done: n => `已搜尋 ${n} 個文字檔。`,
  none: (phrase, n) => `在已搜尋的 ${n} 個文字檔中找不到「${phrase}」。`,
  stopped: (done, total) => `已停止，搜尋了 ${total} 個檔案中的 ${done} 個。`,
  limited: n => `為控制搜尋範圍，略過了 ${n} 個較舊的檔案。`,
  problems: n => `${n} 個檔案未完整搜尋`,
  reasons: {
    network: '位於網路共用，未開啟',
    partial: '檔案過大，僅搜尋了開頭部分',
    unreadable: '無法以文字讀取'
  }
}

const ru: LibraryTextCopy = {
  title: 'Внутри файлов',
  start: n => `Искать внутри текстовых файлов (${n})`,
  hint: 'Читает текстовые файлы из библиотеки. Ничего не меняется.',
  stop: 'Остановить',
  again: 'Искать снова',
  running: 'Поиск внутри файлов…',
  progress: (done, total) => `${done} из ${total}`,
  done: n => `Просмотрено текстовых файлов: ${n}.`,
  none: (phrase, n) => `«${phrase}» не найдено. Просмотрено текстовых файлов: ${n}.`,
  stopped: (done, total) => `Остановлено. Просмотрено файлов: ${done} из ${total}.`,
  limited: n => `Более старые файлы пропущены, чтобы ограничить поиск: ${n}.`,
  problems: n => `Просмотрены не полностью: ${n}`,
  reasons: {
    network: 'на сетевом ресурсе, не открывался',
    partial: 'слишком большой, просмотрено только начало',
    unreadable: 'не удалось прочитать как текст'
  }
}

const ar: LibraryTextCopy = {
  title: 'داخل الملفات',
  start: n => `البحث داخل الملفات النصية (${n})`,
  hint: 'يقرأ الملفات النصية في مكتبتك دون تغيير أي شيء.',
  stop: 'إيقاف',
  again: 'البحث مجددًا',
  running: 'جارٍ البحث داخل الملفات…',
  progress: (done, total) => `${done} من ${total}`,
  done: n => `الملفات النصية التي جرى البحث فيها: ${n}.`,
  none: (phrase, n) => `لم يُعثر على «${phrase}». الملفات النصية التي جرى البحث فيها: ${n}.`,
  stopped: (done, total) => `توقف البحث بعد ${done} من ${total} من الملفات.`,
  limited: n => `ملفات أقدم استُبعدت لإبقاء البحث محدودًا: ${n}.`,
  problems: n => `ملفات لم يكتمل البحث فيها: ${n}`,
  reasons: {
    network: 'على مشاركة شبكة، لم يُفتح',
    partial: 'كبير جدًا، جرى البحث في بدايته فقط',
    unreadable: 'تعذرت قراءته كنص'
  }
}

const cs: LibraryTextCopy = {
  title: 'V obsahu souborů',
  start: n =>
    `Prohledat ${n} ${n === 1 ? 'textový soubor' : n >= 2 && n <= 4 ? 'textové soubory' : 'textových souborů'}`,
  hint: 'Prohledají se textové soubory v knihovně. Nic se nezmění.',
  stop: 'Zastavit',
  again: 'Hledat znovu',
  running: 'Hledám v obsahu souborů…',
  progress: (done, total) => `${done} z ${total}`,
  done: n => `Počet prohledaných textových souborů: ${n}.`,
  none: (phrase, n) =>
    `Výraz „${phrase}“ se v ${n} ${n === 1 ? 'prohledaném textovém souboru' : 'prohledaných textových souborech'} nenašel.`,
  stopped: (done, total) => `Hledání zastaveno. Prohledáno ${done} z ${total} ${total === 1 ? 'souboru' : 'souborů'}.`,
  limited: n =>
    `Pro omezení rozsahu hledání jsme vynechali ${n} ${n === 1 ? 'starší soubor' : n >= 2 && n <= 4 ? 'starší soubory' : 'starších souborů'}.`,
  problems: n => `Neúplně prohledané soubory: ${n}`,
  reasons: {
    network: 'soubor je na sdíleném síťovém disku, proto se neotevřel',
    partial: 'soubor je příliš velký, prohledala se jen první část',
    unreadable: 'soubor se nepodařilo přečíst jako text'
  }
}

const COPY: Record<BundledLocale, LibraryTextCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const libraryTextCopy = redesignCopy('libraryText', COPY)

export function useLibraryTextCopy(): LibraryTextCopy {
  return libraryTextCopy(useI18n().locale)
}

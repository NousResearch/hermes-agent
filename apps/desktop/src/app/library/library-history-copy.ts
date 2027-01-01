import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The words under the Library's items about which chats they come from. */
export interface LibraryHistoryCopy {
  covered: (chats: number) => string
  coveredAll: (chats: number) => string
  older: string
  listing: string
  progress: (done: number, total: number) => string
  listFailed: string
  unread: (chats: number) => string
  retry: string
}

const en: LibraryHistoryCopy = {
  covered: chats => `Showing items from ${chats} ${chats === 1 ? 'chat' : 'chats'}`,
  coveredAll: chats => `Showing items from all ${chats} ${chats === 1 ? 'chat' : 'chats'}`,
  older: 'Search older chats',
  listing: 'Finding older chats',
  progress: (done, total) => `Reading older chats: ${done} of ${total}`,
  listFailed: 'Older chats could not be loaded',
  unread: chats => `${chats} ${chats === 1 ? 'chat' : 'chats'} could not be read`,
  retry: 'Try again'
}

const ptBR: LibraryHistoryCopy = {
  covered: chats => `Mostrando itens de ${chats} ${chats === 1 ? 'chat' : 'chats'}`,
  coveredAll: chats => `Mostrando itens de todos os ${chats} ${chats === 1 ? 'chat' : 'chats'}`,
  older: 'Buscar em chats mais antigos',
  listing: 'Procurando chats mais antigos',
  progress: (done, total) => `Lendo chats mais antigos: ${done} de ${total}`,
  listFailed: 'Os chats mais antigos não puderam ser carregados',
  unread: chats => `${chats} ${chats === 1 ? 'chat' : 'chats'} não puderam ser lidos`,
  retry: 'Tentar de novo'
}

const fr: LibraryHistoryCopy = {
  covered: chats => `Éléments de ${chats} ${chats === 1 ? 'discussion' : 'discussions'}`,
  coveredAll: chats => chats === 1 ? 'Éléments de votre seule discussion' : `Éléments de l’ensemble des ${chats} discussions`,
  older: 'Chercher dans les discussions plus anciennes',
  listing: 'Recherche des discussions plus anciennes',
  progress: (done, total) => `Lecture des discussions plus anciennes : ${done} sur ${total}`,
  listFailed: 'Impossible de charger les discussions plus anciennes',
  unread: chats => chats === 1 ? '1 discussion n’a pas pu être lue' : `${chats} discussions n’ont pas pu être lues`,
  retry: 'Réessayer'
}

const de: LibraryHistoryCopy = {
  covered: chats => `Einträge aus ${chats} ${chats === 1 ? 'Chat' : 'Chats'}`,
  coveredAll: chats => chats === 1 ? 'Einträge aus deinem einzigen Chat' : `Einträge aus allen ${chats} Chats`,
  older: 'Ältere Chats durchsuchen',
  listing: 'Ältere Chats werden gesucht',
  progress: (done, total) => `Ältere Chats werden gelesen: ${done} von ${total}`,
  listFailed: 'Ältere Chats konnten nicht geladen werden',
  unread: chats => chats === 1 ? '1 Chat konnte nicht gelesen werden' : `${chats} Chats konnten nicht gelesen werden`,
  retry: 'Erneut versuchen'
}

const es: LibraryHistoryCopy = {
  covered: chats => `Elementos de ${chats} ${chats === 1 ? 'chat' : 'chats'}`,
  coveredAll: chats => chats === 1 ? 'Elementos de tu único chat' : `Elementos de los ${chats} chats`,
  older: 'Buscar en chats anteriores',
  listing: 'Buscando chats anteriores',
  progress: (done, total) => `Leyendo chats anteriores: ${done} de ${total}`,
  listFailed: 'No se pudieron cargar los chats anteriores',
  unread: chats => chats === 1 ? 'No se pudo leer 1 chat' : `No se pudieron leer ${chats} chats`,
  retry: 'Reintentar'
}

const ja: LibraryHistoryCopy = {
  covered: chats => `${chats} 件のチャットの項目を表示中`,
  coveredAll: chats => `全 ${chats} 件のチャットの項目を表示中`,
  older: '以前のチャットも検索',
  listing: '以前のチャットを探しています',
  progress: (done, total) => `以前のチャットを読み込み中: ${done} / ${total}`,
  listFailed: '以前のチャットを読み込めませんでした',
  unread: chats => `${chats} 件のチャットを読み取れませんでした`,
  retry: '再試行'
}

const zh: LibraryHistoryCopy = {
  covered: chats => `显示来自 ${chats} 个对话的内容`,
  coveredAll: chats => `显示来自全部 ${chats} 个对话的内容`,
  older: '搜索更早的对话',
  listing: '正在查找更早的对话',
  progress: (done, total) => `正在读取更早的对话：${done} / ${total}`,
  listFailed: '无法加载更早的对话',
  unread: chats => `${chats} 个对话无法读取`,
  retry: '重试'
}

const zhHant: LibraryHistoryCopy = {
  covered: chats => `顯示來自 ${chats} 個對話的內容`,
  coveredAll: chats => `顯示來自全部 ${chats} 個對話的內容`,
  older: '搜尋更早的對話',
  listing: '正在尋找更早的對話',
  progress: (done, total) => `正在讀取更早的對話：${done} / ${total}`,
  listFailed: '無法載入更早的對話',
  unread: chats => `${chats} 個對話無法讀取`,
  retry: '重試'
}

const ru: LibraryHistoryCopy = {
  covered: chats => `Показано из чатов: ${chats}`,
  coveredAll: chats => `Показано из всех чатов: ${chats}`,
  older: 'Искать в старых чатах',
  listing: 'Поиск старых чатов',
  progress: (done, total) => `Чтение старых чатов: ${done} из ${total}`,
  listFailed: 'Не удалось загрузить старые чаты',
  unread: chats => `Не удалось прочитать чатов: ${chats}`,
  retry: 'Повторить'
}

const ar: LibraryHistoryCopy = {
  covered: chats => `العناصر المعروضة من المحادثات: ${chats}`,
  coveredAll: chats => `العناصر المعروضة من كل المحادثات: ${chats}`,
  older: 'البحث في المحادثات الأقدم',
  listing: 'جارٍ العثور على المحادثات الأقدم',
  progress: (done, total) => `جارٍ قراءة المحادثات الأقدم: ${done} من ${total}`,
  listFailed: 'تعذّر تحميل المحادثات الأقدم',
  unread: chats => `محادثات تعذّرت قراءتها: ${chats}`,
  retry: 'إعادة المحاولة'
}

const COPY: Record<BundledLocale, LibraryHistoryCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, 'pt-br': ptBR }

export const libraryHistoryCopy = redesignCopy('libraryHistory', COPY)

export function useLibraryHistoryCopy(): LibraryHistoryCopy {
  return libraryHistoryCopy(useI18n().locale)
}

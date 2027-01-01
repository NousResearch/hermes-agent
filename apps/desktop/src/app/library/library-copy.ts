import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { ArtifactFilter } from '../artifacts/artifact-utils'

/** The redesigned Library's own words (Figma 1163:17584 "Library — redesign"). Only the redesign
 *  renders them; classic keeps the catalog's `artifacts` strings. The page title is the redesign
 *  overlay's `simplifiedAgents.library`. */
export interface LibraryCopy {
  browse: {
    grouped: string
    list: string
    grid: string
    oldest: string
    anyDate: string
    day: string
    week: string
    month: string
    agents: string
    machines: string
    chats: string
  }
  summary: (items: number, time: null | string) => string
  tabs: Record<ArtifactFilter, string>
  search: Record<ArtifactFilter, string>
  refresh: string
  refreshing: string
  viewAll: string
  columns: { name: string; location: string; path: string; url: string; chat: string; actions: string }
  range: (start: number, end: number, total: number, tab: ArtifactFilter) => string
  pages: string
  page: (page: number) => string
  previousPage: string
  nextPage: string
  position: (index: number, total: number) => string
  previousImage: string
  nextImage: string
  meta: { chat: string; created: string; path: string }
  copyPath: string
  copyUrl: string
  openFile: string
  openLink: string
  itemActions: (name: string) => string
  download: string
  openChat: string
  close: string
  zoomIn: string
  zoomOut: string
  fit: string
  enlarge: string
  imageSource: (type: string, chat: string, when: string) => string
  thumbnails: string
  emptyTitle: string
  emptyDescription: string
  noMatchesTitle: string
  noMatchesDescription: (query: string) => string
  errorTitle: string
  errorDescription: string
  retry: string
  loading: string
  imageUnavailable: string
  /** Attach to draft: a file row's action and what it says. */
  attach: {
    action: string
    attached: (name: string) => string
    otherOwner: (profile: string) => string
    changedTitle: string
    changedBody: (name: string) => string
    confirm: string
    failed: string
    sendChanged: (names: string) => string
  }
}

const en: LibraryCopy = {
  browse: {
    grouped: 'Grouped',
    list: 'List',
    grid: 'Grid',
    oldest: 'Oldest',
    anyDate: 'Any date',
    day: 'Past 24 hours',
    week: 'Past 7 days',
    month: 'Past 30 days',
    agents: 'All agents',
    machines: 'All machines',
    chats: 'All chats'
  },
  summary: (items, time) => `${items} ${items === 1 ? 'item' : 'items'}${time ? ` · Updated ${time}` : ''}`,
  tabs: { all: 'All', image: 'Images', file: 'Files', link: 'Links' },
  search: { all: 'Search library', image: 'Search images', file: 'Search files', link: 'Search links' },
  refresh: 'Refresh',
  refreshing: 'Refreshing',
  viewAll: 'View all',
  columns: { name: 'Name', location: 'Location', path: 'Path', url: 'URL', chat: 'Chat', actions: 'Actions' },
  range: (start, end, total, tab) =>
    `${start}–${end} of ${total} ${{ all: 'items', image: 'images', file: 'files', link: 'links' }[tab]}`,
  pages: 'Pages',
  page: page => `Page ${page}`,
  previousPage: 'Previous page',
  nextPage: 'Next page',
  position: (index, total) => `${index} of ${total}`,
  previousImage: 'Previous image',
  nextImage: 'Next image',
  meta: { chat: 'Chat', created: 'Created', path: 'Path' },
  copyPath: 'Copy path',
  copyUrl: 'Copy URL',
  openFile: 'Open file',
  openLink: 'Open link',
  itemActions: name => `Actions for ${name}`,
  download: 'Download',
  openChat: 'Open chat',
  close: 'Close',
  zoomIn: 'Zoom in',
  zoomOut: 'Zoom out',
  fit: 'Fit',
  enlarge: 'Open full size',
  imageSource: (type, chat, when) => `${type} · From “${chat}” · ${when}`,
  thumbnails: 'Images',
  emptyTitle: 'Nothing here yet',
  emptyDescription: 'Images, files and links from your recent chats show up here.',
  noMatchesTitle: 'No matches',
  noMatchesDescription: query => `Nothing here matches “${query}”.`,
  errorTitle: 'The library could not load',
  errorDescription: 'Your chats could not be checked. What was found before is still here.',
  retry: 'Try again',
  loading: 'Loading the library',
  imageUnavailable: 'Image unavailable',
  attach: {
    action: 'Attach to draft',
    attached: name => `${name} is attached to your draft. Nothing is sent until you send it.`,
    otherOwner: profile => `This file belongs to the ${profile} profile. Switch to it to attach the file.`,
    changedTitle: 'This file has changed',
    changedBody: name =>
      `${name} may have changed since this chat. Attaching uses the file as it is now, not the version listed here.`,
    confirm: 'Attach current version',
    failed: 'Could not attach this file',
    sendChanged: names =>
      `${names} changed after you attached it. Remove it and attach it again to send the current version.`
  }
}

const fr: LibraryCopy = {
  browse: {
    grouped: 'Par type',
    list: 'Liste',
    grid: 'Grille',
    oldest: 'Plus anciens',
    anyDate: 'Toutes les dates',
    day: 'Dernières 24 h',
    week: '7 derniers jours',
    month: '30 derniers jours',
    agents: 'Tous les agents',
    machines: 'Toutes les machines',
    chats: 'Toutes les discussions'
  },
  summary: (items, time) => `${items} ${items === 1 ? 'élément' : 'éléments'}${time ? ` · Mis à jour à ${time}` : ''}`,
  tabs: { all: 'Tout', image: 'Images', file: 'Fichiers', link: 'Liens' },
  search: {
    all: 'Rechercher dans la bibliothèque',
    image: 'Rechercher des images',
    file: 'Rechercher des fichiers',
    link: 'Rechercher des liens'
  },
  refresh: 'Actualiser',
  refreshing: 'Actualisation',
  viewAll: 'Tout voir',
  columns: { name: 'Nom', location: 'Emplacement', path: 'Chemin', url: 'URL', chat: 'Discussion', actions: 'Actions' },
  range: (start, end, total, tab) =>
    `${start}–${end} sur ${total} ${{ all: 'éléments', image: 'images', file: 'fichiers', link: 'liens' }[tab]}`,
  pages: 'Pages',
  page: page => `Page ${page}`,
  previousPage: 'Page précédente',
  nextPage: 'Page suivante',
  position: (index, total) => `${index} sur ${total}`,
  previousImage: 'Image précédente',
  nextImage: 'Image suivante',
  meta: { chat: 'Discussion', created: 'Créé', path: 'Chemin' },
  copyPath: 'Copier le chemin',
  copyUrl: 'Copier l’URL',
  openFile: 'Ouvrir le fichier',
  openLink: 'Ouvrir le lien',
  itemActions: name => `Actions pour ${name}`,
  download: 'Télécharger',
  openChat: 'Ouvrir la discussion',
  close: 'Fermer',
  zoomIn: 'Zoom avant',
  zoomOut: 'Zoom arrière',
  fit: 'Ajuster',
  enlarge: 'Afficher en taille réelle',
  imageSource: (type, chat, when) => `${type} · De « ${chat} » · ${when}`,
  thumbnails: 'Images',
  emptyTitle: 'Rien pour l’instant',
  emptyDescription: 'Les images, fichiers et liens de vos discussions récentes apparaissent ici.',
  noMatchesTitle: 'Aucun résultat',
  noMatchesDescription: query => `Rien ne correspond à « ${query} ».`,
  errorTitle: 'Impossible de charger la bibliothèque',
  errorDescription: 'Vos discussions n’ont pas pu être vérifiées. Ce qui avait été trouvé reste affiché.',
  retry: 'Réessayer',
  loading: 'Chargement de la bibliothèque',
  imageUnavailable: 'Image indisponible',
  attach: {
    action: 'Joindre au brouillon',
    attached: name => `${name} est joint à votre brouillon. Rien n'est envoyé avant que vous l'envoyiez.`,
    otherOwner: profile => `Ce fichier appartient au profil ${profile}. Passez à ce profil pour le joindre.`,
    changedTitle: 'Ce fichier a changé',
    changedBody: name =>
      `${name} a peut-être changé depuis cette conversation. La pièce jointe utilisera le fichier tel qu'il est maintenant, pas la version listée ici.`,
    confirm: 'Joindre la version actuelle',
    failed: 'Impossible de joindre ce fichier',
    sendChanged: names =>
      `${names} a changé après avoir été joint. Retirez-le et joignez-le à nouveau pour envoyer la version actuelle.`
  }
}

const de: LibraryCopy = {
  browse: {
    grouped: 'Gruppiert',
    list: 'Liste',
    grid: 'Raster',
    oldest: 'Älteste',
    anyDate: 'Alle Zeiträume',
    day: 'Letzte 24 Stunden',
    week: 'Letzte 7 Tage',
    month: 'Letzte 30 Tage',
    agents: 'Alle Agenten',
    machines: 'Alle Geräte',
    chats: 'Alle Chats'
  },
  summary: (items, time) => `${items} ${items === 1 ? 'Eintrag' : 'Einträge'}${time ? ` · Aktualisiert ${time}` : ''}`,
  tabs: { all: 'Alle', image: 'Bilder', file: 'Dateien', link: 'Links' },
  search: {
    all: 'Bibliothek durchsuchen',
    image: 'Bilder durchsuchen',
    file: 'Dateien durchsuchen',
    link: 'Links durchsuchen'
  },
  refresh: 'Aktualisieren',
  refreshing: 'Wird aktualisiert',
  viewAll: 'Alle anzeigen',
  columns: { name: 'Name', location: 'Ort', path: 'Pfad', url: 'URL', chat: 'Chat', actions: 'Aktionen' },
  range: (start, end, total, tab) =>
    `${start}–${end} von ${total} ${{ all: 'Einträgen', image: 'Bildern', file: 'Dateien', link: 'Links' }[tab]}`,
  pages: 'Seiten',
  page: page => `Seite ${page}`,
  previousPage: 'Vorherige Seite',
  nextPage: 'Nächste Seite',
  position: (index, total) => `${index} von ${total}`,
  previousImage: 'Vorheriges Bild',
  nextImage: 'Nächstes Bild',
  meta: { chat: 'Chat', created: 'Erstellt', path: 'Pfad' },
  copyPath: 'Pfad kopieren',
  copyUrl: 'URL kopieren',
  openFile: 'Datei öffnen',
  openLink: 'Link öffnen',
  itemActions: name => `Aktionen für ${name}`,
  download: 'Herunterladen',
  openChat: 'Chat öffnen',
  close: 'Schließen',
  zoomIn: 'Vergrößern',
  zoomOut: 'Verkleinern',
  fit: 'Einpassen',
  enlarge: 'In voller Größe öffnen',
  imageSource: (type, chat, when) => `${type} · Aus „${chat}“ · ${when}`,
  thumbnails: 'Bilder',
  emptyTitle: 'Noch nichts hier',
  emptyDescription: 'Bilder, Dateien und Links aus deinen letzten Chats erscheinen hier.',
  noMatchesTitle: 'Keine Treffer',
  noMatchesDescription: query => `Nichts passt zu „${query}“.`,
  errorTitle: 'Die Bibliothek konnte nicht geladen werden',
  errorDescription: 'Deine Chats konnten nicht geprüft werden. Bisher Gefundenes bleibt sichtbar.',
  retry: 'Erneut versuchen',
  loading: 'Bibliothek wird geladen',
  imageUnavailable: 'Bild nicht verfügbar',
  attach: {
    action: 'An Entwurf anhängen',
    attached: name => `${name} ist an Ihren Entwurf angehängt. Nichts wird gesendet, bevor Sie es senden.`,
    otherOwner: profile => `Diese Datei gehört zum Profil ${profile}. Wechseln Sie dorthin, um sie anzuhängen.`,
    changedTitle: 'Diese Datei wurde geändert',
    changedBody: name =>
      `${name} wurde seit diesem Chat möglicherweise geändert. Angehängt wird die Datei in ihrem jetzigen Zustand, nicht die hier gelistete Version.`,
    confirm: 'Aktuelle Version anhängen',
    failed: 'Datei konnte nicht angehängt werden',
    sendChanged: names =>
      `${names} wurde nach dem Anhängen geändert. Entfernen Sie sie und hängen Sie sie erneut an, um die aktuelle Version zu senden.`
  }
}

const es: LibraryCopy = {
  browse: {
    grouped: 'Por tipo',
    list: 'Lista',
    grid: 'Cuadrícula',
    oldest: 'Más antiguos',
    anyDate: 'Cualquier fecha',
    day: 'Últimas 24 horas',
    week: 'Últimos 7 días',
    month: 'Últimos 30 días',
    agents: 'Todos los agentes',
    machines: 'Todos los equipos',
    chats: 'Todos los chats'
  },
  summary: (items, time) => `${items} ${items === 1 ? 'elemento' : 'elementos'}${time ? ` · Actualizado ${time}` : ''}`,
  tabs: { all: 'Todo', image: 'Imágenes', file: 'Archivos', link: 'Enlaces' },
  search: {
    all: 'Buscar en la biblioteca',
    image: 'Buscar imágenes',
    file: 'Buscar archivos',
    link: 'Buscar enlaces'
  },
  refresh: 'Actualizar',
  refreshing: 'Actualizando',
  viewAll: 'Ver todo',
  columns: { name: 'Nombre', location: 'Ubicación', path: 'Ruta', url: 'URL', chat: 'Chat', actions: 'Acciones' },
  range: (start, end, total, tab) =>
    `${start}–${end} de ${total} ${{ all: 'elementos', image: 'imágenes', file: 'archivos', link: 'enlaces' }[tab]}`,
  pages: 'Páginas',
  page: page => `Página ${page}`,
  previousPage: 'Página anterior',
  nextPage: 'Página siguiente',
  position: (index, total) => `${index} de ${total}`,
  previousImage: 'Imagen anterior',
  nextImage: 'Imagen siguiente',
  meta: { chat: 'Chat', created: 'Creado', path: 'Ruta' },
  copyPath: 'Copiar ruta',
  copyUrl: 'Copiar URL',
  openFile: 'Abrir archivo',
  openLink: 'Abrir enlace',
  itemActions: name => `Acciones para ${name}`,
  download: 'Descargar',
  openChat: 'Abrir chat',
  close: 'Cerrar',
  zoomIn: 'Acercar',
  zoomOut: 'Alejar',
  fit: 'Ajustar',
  enlarge: 'Abrir a tamaño completo',
  imageSource: (type, chat, when) => `${type} · De «${chat}» · ${when}`,
  thumbnails: 'Imágenes',
  emptyTitle: 'Todavía no hay nada',
  emptyDescription: 'Las imágenes, archivos y enlaces de tus chats recientes aparecen aquí.',
  noMatchesTitle: 'Sin resultados',
  noMatchesDescription: query => `Nada coincide con «${query}».`,
  errorTitle: 'No se pudo cargar la biblioteca',
  errorDescription: 'No se pudieron revisar tus chats. Lo encontrado antes sigue aquí.',
  retry: 'Reintentar',
  loading: 'Cargando la biblioteca',
  imageUnavailable: 'Imagen no disponible',
  attach: {
    action: 'Adjuntar al borrador',
    attached: name => `${name} está adjunto a tu borrador. No se envía nada hasta que lo envíes.`,
    otherOwner: profile => `Este archivo pertenece al perfil ${profile}. Cambia a ese perfil para adjuntarlo.`,
    changedTitle: 'Este archivo ha cambiado',
    changedBody: name =>
      `${name} puede haber cambiado desde este chat. Se adjuntará el archivo tal como está ahora, no la versión listada aquí.`,
    confirm: 'Adjuntar versión actual',
    failed: 'No se pudo adjuntar este archivo',
    sendChanged: names =>
      `${names} cambió después de adjuntarlo. Quítalo y vuelve a adjuntarlo para enviar la versión actual.`
  }
}

const ja: LibraryCopy = {
  browse: {
    grouped: '種類別',
    list: 'リスト',
    grid: 'グリッド',
    oldest: '古い順',
    anyDate: 'すべての期間',
    day: '過去24時間',
    week: '過去7日間',
    month: '過去30日間',
    agents: 'すべてのエージェント',
    machines: 'すべてのマシン',
    chats: 'すべてのチャット'
  },
  summary: (items, time) => `${items} 件${time ? ` · ${time} に更新` : ''}`,
  tabs: { all: 'すべて', image: '画像', file: 'ファイル', link: 'リンク' },
  search: { all: 'ライブラリを検索', image: '画像を検索', file: 'ファイルを検索', link: 'リンクを検索' },
  refresh: '更新',
  refreshing: '更新中',
  viewAll: 'すべて表示',
  columns: { name: '名前', location: '場所', path: 'パス', url: 'URL', chat: 'チャット', actions: '操作' },
  range: (start, end, total) => `${total} 件中 ${start}–${end} 件`,
  pages: 'ページ',
  page: page => `${page} ページ`,
  previousPage: '前のページ',
  nextPage: '次のページ',
  position: (index, total) => `${index} / ${total}`,
  previousImage: '前の画像',
  nextImage: '次の画像',
  meta: { chat: 'チャット', created: '作成日時', path: 'パス' },
  copyPath: 'パスをコピー',
  copyUrl: 'URL をコピー',
  openFile: 'ファイルを開く',
  openLink: 'リンクを開く',
  itemActions: name => `${name} の操作`,
  download: 'ダウンロード',
  openChat: 'チャットを開く',
  close: '閉じる',
  zoomIn: '拡大',
  zoomOut: '縮小',
  fit: '全体表示',
  enlarge: '原寸で開く',
  imageSource: (type, chat, when) => `${type} · 「${chat}」から · ${when}`,
  thumbnails: '画像',
  emptyTitle: 'まだ何もありません',
  emptyDescription: '最近のチャットの画像、ファイル、リンクがここに表示されます。',
  noMatchesTitle: '一致なし',
  noMatchesDescription: query => `「${query}」に一致するものはありません。`,
  errorTitle: 'ライブラリを読み込めませんでした',
  errorDescription: 'チャットを確認できませんでした。以前に見つかった項目は表示されたままです。',
  retry: '再試行',
  loading: 'ライブラリを読み込み中',
  imageUnavailable: '画像を表示できません',
  attach: {
    action: '下書きに添付',
    attached: name => `${name} を下書きに添付しました。送信するまで何も送られません。`,
    otherOwner: profile =>
      `このファイルはプロファイル ${profile} のものです。添付するにはそのプロファイルに切り替えてください。`,
    changedTitle: 'このファイルは変更されています',
    changedBody: name =>
      `${name} はこのチャットの後に変更された可能性があります。ここに表示されている版ではなく、現在のファイルが添付されます。`,
    confirm: '現在の版を添付',
    failed: 'このファイルを添付できませんでした',
    sendChanged: names => `${names} は添付後に変更されました。現在の版を送るには、削除してから添付し直してください。`
  }
}

const zh: LibraryCopy = {
  browse: {
    grouped: '按类型',
    list: '列表',
    grid: '网格',
    oldest: '最早',
    anyDate: '不限日期',
    day: '过去 24 小时',
    week: '过去 7 天',
    month: '过去 30 天',
    agents: '所有智能体',
    machines: '所有机器',
    chats: '所有对话'
  },
  summary: (items, time) => `${items} 项${time ? ` · 更新于 ${time}` : ''}`,
  tabs: { all: '全部', image: '图片', file: '文件', link: '链接' },
  search: { all: '搜索资料库', image: '搜索图片', file: '搜索文件', link: '搜索链接' },
  refresh: '刷新',
  refreshing: '正在刷新',
  viewAll: '查看全部',
  columns: { name: '名称', location: '位置', path: '路径', url: 'URL', chat: '对话', actions: '操作' },
  range: (start, end, total) => `第 ${start}–${end} 项，共 ${total} 项`,
  pages: '页码',
  page: page => `第 ${page} 页`,
  previousPage: '上一页',
  nextPage: '下一页',
  position: (index, total) => `${index} / ${total}`,
  previousImage: '上一张',
  nextImage: '下一张',
  meta: { chat: '对话', created: '创建时间', path: '路径' },
  copyPath: '复制路径',
  copyUrl: '复制 URL',
  openFile: '打开文件',
  openLink: '打开链接',
  itemActions: name => `${name} 的操作`,
  download: '下载',
  openChat: '打开对话',
  close: '关闭',
  zoomIn: '放大',
  zoomOut: '缩小',
  fit: '适应',
  enlarge: '查看原图',
  imageSource: (type, chat, when) => `${type} · 来自“${chat}” · ${when}`,
  thumbnails: '图片',
  emptyTitle: '这里还没有内容',
  emptyDescription: '最近对话中的图片、文件和链接会显示在这里。',
  noMatchesTitle: '没有匹配项',
  noMatchesDescription: query => `没有与“${query}”匹配的内容。`,
  errorTitle: '无法加载资料库',
  errorDescription: '无法检查你的对话。之前找到的内容仍会保留。',
  retry: '重试',
  loading: '正在加载资料库',
  imageUnavailable: '图片不可用',
  attach: {
    action: '附加到草稿',
    attached: name => `${name} 已附加到草稿。在你发送之前不会发送任何内容。`,
    otherOwner: profile => `此文件属于配置文件 ${profile}。请切换到该配置文件后再附加。`,
    changedTitle: '此文件已更改',
    changedBody: name => `${name} 可能在此聊天之后已更改。附加的是文件的当前版本，而不是此处列出的版本。`,
    confirm: '附加当前版本',
    failed: '无法附加此文件',
    sendChanged: names => `${names} 在附加后已更改。请移除并重新附加以发送当前版本。`
  }
}

const zhHant: LibraryCopy = {
  browse: {
    grouped: '依類型',
    list: '清單',
    grid: '格狀',
    oldest: '最早',
    anyDate: '不限日期',
    day: '過去 24 小時',
    week: '過去 7 天',
    month: '過去 30 天',
    agents: '所有代理程式',
    machines: '所有電腦',
    chats: '所有對話'
  },
  summary: (items, time) => `${items} 項${time ? ` · 更新於 ${time}` : ''}`,
  tabs: { all: '全部', image: '圖片', file: '檔案', link: '連結' },
  search: { all: '搜尋資料庫', image: '搜尋圖片', file: '搜尋檔案', link: '搜尋連結' },
  refresh: '重新整理',
  refreshing: '正在重新整理',
  viewAll: '查看全部',
  columns: { name: '名稱', location: '位置', path: '路徑', url: 'URL', chat: '對話', actions: '操作' },
  range: (start, end, total) => `第 ${start}–${end} 項，共 ${total} 項`,
  pages: '頁碼',
  page: page => `第 ${page} 頁`,
  previousPage: '上一頁',
  nextPage: '下一頁',
  position: (index, total) => `${index} / ${total}`,
  previousImage: '上一張',
  nextImage: '下一張',
  meta: { chat: '對話', created: '建立時間', path: '路徑' },
  copyPath: '複製路徑',
  copyUrl: '複製 URL',
  openFile: '開啟檔案',
  openLink: '開啟連結',
  itemActions: name => `${name} 的操作`,
  download: '下載',
  openChat: '開啟對話',
  close: '關閉',
  zoomIn: '放大',
  zoomOut: '縮小',
  fit: '符合',
  enlarge: '查看原圖',
  imageSource: (type, chat, when) => `${type} · 來自「${chat}」 · ${when}`,
  thumbnails: '圖片',
  emptyTitle: '這裡還沒有內容',
  emptyDescription: '最近對話中的圖片、檔案和連結會顯示在這裡。',
  noMatchesTitle: '沒有相符項目',
  noMatchesDescription: query => `沒有與「${query}」相符的內容。`,
  errorTitle: '無法載入資料庫',
  errorDescription: '無法檢查你的對話。先前找到的內容仍會保留。',
  retry: '重試',
  loading: '正在載入資料庫',
  imageUnavailable: '圖片無法使用',
  attach: {
    action: '附加到草稿',
    attached: name => `${name} 已附加到草稿。在你傳送之前不會傳送任何內容。`,
    otherOwner: profile => `此檔案屬於設定檔 ${profile}。請切換到該設定檔後再附加。`,
    changedTitle: '此檔案已變更',
    changedBody: name => `${name} 可能在此聊天之後已變更。附加的是檔案的目前版本，而不是此處列出的版本。`,
    confirm: '附加目前版本',
    failed: '無法附加此檔案',
    sendChanged: names => `${names} 在附加後已變更。請移除並重新附加以傳送目前版本。`
  }
}

const ru: LibraryCopy = {
  browse: {
    grouped: 'По типу',
    list: 'Список',
    grid: 'Сетка',
    oldest: 'Сначала старые',
    anyDate: 'Любая дата',
    day: 'За 24 часа',
    week: 'За 7 дней',
    month: 'За 30 дней',
    agents: 'Все агенты',
    machines: 'Все устройства',
    chats: 'Все чаты'
  },
  summary: (items, time) => `Элементов: ${items}${time ? ` · Обновлено в ${time}` : ''}`,
  tabs: { all: 'Все', image: 'Изображения', file: 'Файлы', link: 'Ссылки' },
  search: {
    all: 'Поиск в библиотеке',
    image: 'Поиск изображений',
    file: 'Поиск файлов',
    link: 'Поиск ссылок'
  },
  refresh: 'Обновить',
  refreshing: 'Обновление',
  viewAll: 'Показать все',
  columns: { name: 'Название', location: 'Расположение', path: 'Путь', url: 'URL', chat: 'Чат', actions: 'Действия' },
  range: (start, end, total) => `${start}–${end} из ${total}`,
  pages: 'Страницы',
  page: page => `Страница ${page}`,
  previousPage: 'Предыдущая страница',
  nextPage: 'Следующая страница',
  position: (index, total) => `${index} из ${total}`,
  previousImage: 'Предыдущее изображение',
  nextImage: 'Следующее изображение',
  meta: { chat: 'Чат', created: 'Создано', path: 'Путь' },
  copyPath: 'Копировать путь',
  copyUrl: 'Копировать URL',
  openFile: 'Открыть файл',
  openLink: 'Открыть ссылку',
  itemActions: name => `Действия: ${name}`,
  download: 'Скачать',
  openChat: 'Открыть чат',
  close: 'Закрыть',
  zoomIn: 'Увеличить',
  zoomOut: 'Уменьшить',
  fit: 'По размеру',
  enlarge: 'Открыть в полном размере',
  imageSource: (type, chat, when) => `${type} · Из «${chat}» · ${when}`,
  thumbnails: 'Изображения',
  emptyTitle: 'Здесь пока пусто',
  emptyDescription: 'Здесь появятся изображения, файлы и ссылки из ваших недавних чатов.',
  noMatchesTitle: 'Ничего не найдено',
  noMatchesDescription: query => `Нет совпадений с «${query}».`,
  errorTitle: 'Не удалось загрузить библиотеку',
  errorDescription: 'Не удалось проверить чаты. Найденное ранее остаётся на месте.',
  retry: 'Повторить',
  loading: 'Загрузка библиотеки',
  imageUnavailable: 'Изображение недоступно',
  attach: {
    action: 'Прикрепить к черновику',
    attached: name => `${name} прикреплён к черновику. Ничего не отправится, пока вы не отправите сообщение.`,
    otherOwner: profile => `Этот файл принадлежит профилю ${profile}. Переключитесь на него, чтобы прикрепить файл.`,
    changedTitle: 'Файл изменился',
    changedBody: name =>
      `${name} мог измениться после этого чата. Будет прикреплён файл в текущем виде, а не версия из списка.`,
    confirm: 'Прикрепить текущую версию',
    failed: 'Не удалось прикрепить файл',
    sendChanged: names =>
      `${names} изменился после прикрепления. Удалите его и прикрепите снова, чтобы отправить текущую версию.`
  }
}

const ar: LibraryCopy = {
  browse: {
    grouped: 'حسب النوع',
    list: 'قائمة',
    grid: 'شبكة',
    oldest: 'الأقدم',
    anyDate: 'كل التواريخ',
    day: 'آخر 24 ساعة',
    week: 'آخر 7 أيام',
    month: 'آخر 30 يومًا',
    agents: 'كل الوكلاء',
    machines: 'كل الأجهزة',
    chats: 'كل المحادثات'
  },
  summary: (items, time) => `العناصر: ${items}${time ? ` · آخر تحديث ${time}` : ''}`,
  tabs: { all: 'الكل', image: 'الصور', file: 'الملفات', link: 'الروابط' },
  search: { all: 'البحث في المكتبة', image: 'البحث في الصور', file: 'البحث في الملفات', link: 'البحث في الروابط' },
  refresh: 'تحديث',
  refreshing: 'جارٍ التحديث',
  viewAll: 'عرض الكل',
  columns: { name: 'الاسم', location: 'الموقع', path: 'المسار', url: 'الرابط', chat: 'المحادثة', actions: 'الإجراءات' },
  range: (start, end, total) => `${start}–${end} من ${total}`,
  pages: 'الصفحات',
  page: page => `الصفحة ${page}`,
  previousPage: 'الصفحة السابقة',
  nextPage: 'الصفحة التالية',
  position: (index, total) => `${index} من ${total}`,
  previousImage: 'الصورة السابقة',
  nextImage: 'الصورة التالية',
  meta: { chat: 'المحادثة', created: 'تاريخ الإنشاء', path: 'المسار' },
  copyPath: 'نسخ المسار',
  copyUrl: 'نسخ الرابط',
  openFile: 'فتح الملف',
  openLink: 'فتح الرابط',
  itemActions: name => `إجراءات ${name}`,
  download: 'تنزيل',
  openChat: 'فتح المحادثة',
  close: 'إغلاق',
  zoomIn: 'تكبير',
  zoomOut: 'تصغير',
  fit: 'ملاءمة',
  enlarge: 'فتح بالحجم الكامل',
  imageSource: (type, chat, when) => `${type} · من «${chat}» · ${when}`,
  thumbnails: 'الصور',
  emptyTitle: 'لا شيء هنا بعد',
  emptyDescription: 'تظهر هنا الصور والملفات والروابط من محادثاتك الأخيرة.',
  noMatchesTitle: 'لا توجد نتائج',
  noMatchesDescription: query => `لا شيء يطابق «${query}».`,
  errorTitle: 'تعذّر تحميل المكتبة',
  errorDescription: 'تعذّر فحص محادثاتك. ما عُثر عليه سابقًا لا يزال هنا.',
  retry: 'إعادة المحاولة',
  loading: 'جارٍ تحميل المكتبة',
  imageUnavailable: 'الصورة غير متاحة',
  attach: {
    action: 'إرفاق بالمسودة',
    attached: name => `تم إرفاق ${name} بمسودتك. لن يُرسل شيء حتى ترسلها.`,
    otherOwner: profile => `هذا الملف يخص الملف الشخصي ${profile}. انتقل إليه لإرفاق الملف.`,
    changedTitle: 'تغيّر هذا الملف',
    changedBody: name => `ربما تغيّر ${name} منذ هذه المحادثة. سيُرفق الملف بحالته الحالية وليس النسخة المدرجة هنا.`,
    confirm: 'إرفاق النسخة الحالية',
    failed: 'تعذّر إرفاق هذا الملف',
    sendChanged: names => `تغيّر ${names} بعد إرفاقه. أزله وأرفقه مجددًا لإرسال النسخة الحالية.`
  }
}

const cs: LibraryCopy = {
  browse: {
    grouped: 'Po skupinách',
    list: 'Seznam',
    grid: 'Mřížka',
    oldest: 'Od nejstarších',
    anyDate: 'Kdykoli',
    day: 'Posledních 24 hodin',
    week: 'Posledních 7 dní',
    month: 'Posledních 30 dní',
    agents: 'Všichni agenti',
    machines: 'Všechny počítače',
    chats: 'Všechny chaty'
  },
  summary: (items, time) =>
    `${items} ${items === 1 ? 'položka' : items >= 2 && items <= 4 ? 'položky' : 'položek'}${time ? ` · Aktualizováno ${time}` : ''}`,
  tabs: { all: 'Vše', image: 'Obrázky', file: 'Soubory', link: 'Odkazy' },
  search: { all: 'Hledat v knihovně', image: 'Hledat obrázky', file: 'Hledat soubory', link: 'Hledat odkazy' },
  refresh: 'Obnovit',
  refreshing: 'Obnovuje se',
  viewAll: 'Zobrazit vše',
  columns: { name: 'Název', location: 'Umístění', path: 'Cesta', url: 'URL', chat: 'Chat', actions: 'Akce' },
  range: (start, end, total, tab) =>
    `${{ all: 'Položky', image: 'Obrázky', file: 'Soubory', link: 'Odkazy' }[tab]}: ${start}–${end} z ${total}`,
  pages: 'Strany',
  page: page => `Strana ${page}`,
  previousPage: 'Předchozí stránka',
  nextPage: 'Další stránka',
  position: (index, total) => `${index} z ${total}`,
  previousImage: 'Předchozí obrázek',
  nextImage: 'Další obrázek',
  meta: { chat: 'Chat', created: 'Vytvořeno', path: 'Cesta' },
  copyPath: 'Kopírovat cestu',
  copyUrl: 'Kopírovat adresu URL',
  openFile: 'Otevřít soubor',
  openLink: 'Otevřít odkaz',
  itemActions: name => `Akce pro položku ${name}`,
  download: 'Stáhnout',
  openChat: 'Otevřít chat',
  close: 'Zavřít',
  zoomIn: 'Přiblížit',
  zoomOut: 'Oddálit',
  fit: 'Přizpůsobit',
  enlarge: 'Otevřít v plné velikosti',
  imageSource: (type, chat, when) => `${type} · Z „${chat}“ · ${when}`,
  thumbnails: 'Obrázky',
  emptyTitle: 'Zatím je tu prázdno',
  emptyDescription: 'Obrázky, soubory a odkazy z nedávných chatů se zobrazí tady.',
  noMatchesTitle: 'Žádné shody',
  noMatchesDescription: query => `Nic tu neodpovídá „${query}“.`,
  errorTitle: 'Knihovnu se nepodařilo načíst',
  errorDescription: 'Chaty se nepodařilo zkontrolovat. Co se našlo dřív, je tu pořád.',
  retry: 'Zkusit znovu',
  loading: 'Načítání knihovny',
  imageUnavailable: 'Obrázek není k dispozici',
  attach: {
    action: 'Přiložit ke konceptu',
    attached: name => `Soubor ${name} je přiložený ke konceptu. Dokud zprávu neodešlete, nic se nepošle.`,
    otherOwner: profile => `Tento soubor patří profilu ${profile}. Pokud ho chcete přiložit, přepněte na tento profil.`,
    changedTitle: 'Soubor se změnil',
    changedBody: name =>
      `Soubor ${name} se od tohoto chatu mohl změnit. Přiloží se jeho aktuální verze, ne ta, která je tu uvedená.`,
    confirm: 'Přiložit aktuální verzi',
    failed: 'Soubor se nepodařilo přiložit',
    sendChanged: names =>
      `Po přiložení došlo ke změně: ${names}. Chcete-li odeslat aktuální verzi, každý změněný soubor odeberte a znovu přiložte.`
  }
}

const COPY: Record<BundledLocale, LibraryCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const libraryCopy = redesignCopy('library', COPY)

export function useLibraryCopy(): LibraryCopy {
  return libraryCopy(useI18n().locale)
}

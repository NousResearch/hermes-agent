import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { ArtifactFilter } from '../artifacts/artifact-utils'

/** The redesigned Library's own words (Figma 1163:17584 "Library — redesign"). Only the redesign
 *  renders them; classic keeps the catalog's `artifacts` strings. The page title is the redesign
 *  overlay's `simplifiedAgents.library`. */
export interface LibraryCopy {
  summary: (items: number, time: null | string) => string
  tabs: Record<ArtifactFilter, string>
  search: Record<ArtifactFilter, string>
  refresh: string
  refreshing: string
  viewAll: string
  columns: { name: string; location: string; path: string; url: string; chat: string }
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
}

const en: LibraryCopy = {
  summary: (items, time) => `${items} ${items === 1 ? 'item' : 'items'}${time ? ` · Updated ${time}` : ''}`,
  tabs: { all: 'All', image: 'Images', file: 'Files', link: 'Links' },
  search: { all: 'Search library', image: 'Search images', file: 'Search files', link: 'Search links' },
  refresh: 'Refresh',
  refreshing: 'Refreshing',
  viewAll: 'View all',
  columns: { name: 'Name', location: 'Location', path: 'Path', url: 'URL', chat: 'Chat' },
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
  imageUnavailable: 'Image unavailable'
}
async function loadLibraryCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<LibraryCopy> {
  const mod = await import('./library-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const libraryCopy = redesignCopyLazy('library', en, loadLibraryCopyLocale)

export function useLibraryCopy(): LibraryCopy {
  return libraryCopy(useI18n().locale)
}

import { registry } from '@/contrib/registry'

export const SIDEBAR_NEW_CHAT_AREA = 'sidebar.newChat'
export const SIDEBAR_ARCHIVE_AREA = 'sidebar.archive'

export interface SidebarNewChatContribution {
  projects?: boolean
}

export interface SidebarArchiveContribution {
  shortcut?: string
  hover?: boolean
  undo?: boolean
}

export function archiveChord() {
  for (const { data } of registry.getArea(SIDEBAR_ARCHIVE_AREA)) {
    const chord = (data as SidebarArchiveContribution)?.shortcut
    if (typeof chord === 'string' && /^mod\+shift\+[a-z]$/.test(chord)) {
      return chord
    }
  }
  return undefined
}

export function archiveEnabled(option: 'hover' | 'undo'): boolean {
  return registry
    .getArea(SIDEBAR_ARCHIVE_AREA)
    .some(({ data }) => (data as SidebarArchiveContribution)?.[option] === true)
}

// Pointer movement must not invalidate the sidebar. Only the shortcut reads this.
let hovered: { el: HTMLElement; archive: () => void } | undefined

export function setHover(el: HTMLElement, archive: () => void) {
  if (archiveEnabled('hover')) {
    hovered = { el, archive }
  }
}

export function clearHover(el: HTMLElement) {
  if (hovered?.el === el) {
    hovered = undefined
  }
}

export function archiveShortcut(selected: () => void, repeat: boolean) {
  if (!archiveEnabled('hover')) {
    return selected
  }

  // A held chord must not archive the next row sliding under the pointer.
  if (repeat) {
    return () => undefined
  }

  return hovered?.el.isConnected ? hovered.archive : selected
}

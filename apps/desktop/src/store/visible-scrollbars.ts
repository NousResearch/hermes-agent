import { persistentAtom } from '@/lib/persisted'

export const SCROLL_PANELS = ['preview', 'chat', 'history', 'files', 'pages', 'code'] as const
export type ScrollPanel = (typeof SCROLL_PANELS)[number]

// A machine-level appearance preference. Only known panels reach the CSS token list.
export const $visibleScrollbars = persistentAtom<readonly ScrollPanel[]>('hermes.desktop.visibleScrollbars.v1', [], {
  decode: raw => {
    const tokens = new Set(raw.split(' '))
    return SCROLL_PANELS.filter(panel => tokens.has(panel))
  },
  encode: panels => (panels.length ? panels.join(' ') : null)
})

export function toggleScrollbar(panel: ScrollPanel): void {
  const current = $visibleScrollbars.get()
  $visibleScrollbars.set(current.includes(panel) ? current.filter(item => item !== panel) : [...current, panel])
}

export function installVisibleScrollbars(root: HTMLElement = document.documentElement): () => void {
  return $visibleScrollbars.subscribe(panels => {
    if (panels.length) {
      root.dataset.visibleScrollbars = panels.join(' ')
    } else {
      delete root.dataset.visibleScrollbars
    }
  })
}

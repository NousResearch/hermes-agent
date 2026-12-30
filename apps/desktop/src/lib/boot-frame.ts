import { readKey, writeKey } from './storage'

/** Read by the inline script in index.html, which draws the panes until the app's first render. */
export const BOOT_FRAME_KEY = 'hermes-boot-frame'

const PANES = 'body, [data-slot="layout-tree"], [data-tree-group], [data-tree-group] [data-slot="sidebar"]'

/** One pane as inline CSS, a style per painted layer (the redesign tints a pane through `::after`):
 *  where it sits and how its surface looks, never what it shows. */
function paneStyles(pane: HTMLElement): string[] {
  const { height, left, top, width } = pane.getBoundingClientRect()
  const { border, borderRadius } = getComputedStyle(pane)

  return [null, '::after'].flatMap(layer => {
    const { background, content } = getComputedStyle(pane, layer)

    return layer && content === 'none'
      ? []
      : `left:${left}px;top:${top}px;width:${width}px;height:${height}px;` +
          `background:${background};border:${border};border-radius:${borderRadius}`
  })
}

/** Keep the window's panes for the next launch. */
export function saveBootFrame(): void {
  const panes = [...document.querySelectorAll<HTMLElement>(PANES)].filter(pane => pane.offsetWidth && pane.offsetHeight)
  const scheme =
    document.documentElement.style.colorScheme ||
    readKey('hermes-boot-color-scheme') ||
    (window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')

  writeKey(
    BOOT_FRAME_KEY,
    JSON.stringify({ height: innerHeight, panes: panes.flatMap(paneStyles), scheme, width: innerWidth })
  )
}

/** Main window only: every other window has a layout of its own. */
export function installBootFrame(): void {
  window.addEventListener('pagehide', saveBootFrame)
}

import { browserUiScale } from '@/lib/browser-zoom'

/** Use the visible card, not the dock's transparent fade or the intrinsic
 * height of a folded drawer (which keeps its children mounted). */
function topEdge(dock: HTMLElement, input: DOMRect) {
  let edge = input
  const drawer = dock.querySelector(':scope > .status-drawer')?.getBoundingClientRect()
  if (drawer && drawer.height > 0) {
    const card = dock.querySelector('[data-slot="composer-status-stack"] > div')?.getBoundingClientRect()
    if (card && card.height > 0 && card.top < drawer.bottom && card.bottom > drawer.top) {
      edge = new DOMRect(card.left, Math.max(card.top, drawer.top), card.width, card.height)
    }
  }
  for (const strip of dock.querySelectorAll(':scope > [data-slot="composer-above"], :scope > .free-plan-limit-strip')) {
    const box = strip.getBoundingClientRect()
    if (box.height > 0 && box.top < edge.top) {
      edge = box
    }
  }
  return edge
}

export function measureOverlay(bounds: HTMLElement, dock: HTMLElement, input: HTMLElement) {
  const box = bounds.getBoundingClientRect()
  const card = input.getBoundingClientRect()
  if (!box.width || !box.height || !card.width || !card.height) {
    return null
  }
  const scale = browserUiScale(bounds, box)
  const edge = topEdge(dock, card)
  return {
    width: box.width / scale,
    height: box.height / scale,
    composer: { left: (edge.left - box.left) / scale, top: (edge.top - box.top) / scale, width: edge.width / scale },
    scrolledUp: dock.hasAttribute('data-thread-scrolled-up')
  }
}

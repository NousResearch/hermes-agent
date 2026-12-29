import { useEffect, useState } from 'react'

// Theme repaints (themes/context.tsx) toggle `.dark` + rewrite inline custom
// props/data-hermes-* on <html>. Canvas/probe consumers that rasterize the
// *computed* color-mix()/oklch tokens must re-resolve AFTER the paint — useTheme()
// can't, since a child's effect runs before the provider's applyTheme. A
// MutationObserver fires post-mutation, so the next getComputedStyle is fresh.
// One observer, fanned out to every listener.
const ATTRS = ['class', 'style', 'data-hermes-mode', 'data-hermes-theme']
const listeners = new Set<() => void>()
let observer: MutationObserver | null = null
// Cancels the deferred geometry repaint while one is scheduled.
let cancelFramed: (() => void) | null = null

const publish = () => listeners.forEach(l => l())

// A rail drag writes :root twice per move, a layout effect before rAF and the workspace
// ResizeObserver after it. A skin that reads geometry repaints once per frame, in the task after
// it, when both have landed. Palette changes never wait: they publish on their own batch.
function publishAfterFrame() {
  if (cancelFramed) {
    return
  }

  let timer: ReturnType<typeof setTimeout> | undefined

  const frame = requestAnimationFrame(() => {
    timer = setTimeout(() => {
      cancelFramed = null
      publish()
    })
  })

  cancelFramed = () => {
    cancelAnimationFrame(frame)
    clearTimeout(timer)
  }
}

// These root vars position chrome, not palette/font tokens. Keep every other
// inline declaration (including arbitrary skin vars and !important) observable.
export const GEOMETRY_VARS = new Set([
  '--workspace-left',
  '--workspace-right',
  '--glass-rail-edge',
  '--glass-frame-start',
  '--glass-frame-top',
  '--glass-frame-bottom',
  '--toast-floor-height',
  // Written per pointermove while the nav rail / a sash drags.
  '--portal-rail-width',
  '--portal-sidebar-width',
  '--developer-tool-panel-width',
  // Window chrome and the visual viewport (soft keyboard, resize, scrollbar gutter).
  '--portal-band-start',
  '--portal-page-scrollbar-gutter',
  '--titlebar-band-height',
  '--window-native-start',
  '--window-native-top',
  '--window-controls-right',
  '--browser-viewport-height',
  '--browser-viewport-top'
])

// Stylesheet tokens that resolve through the vars above (`--portal-rail-reserve:
// var(--portal-rail-width)`), so they move on the same frame without ever being written inline.
// use-theme-epoch.test.tsx derives this list from the stylesheets and fails on a missing alias.
const GEOMETRY_NAMES = [
  ...GEOMETRY_VARS,
  '--artwork-origin-x',
  '--artwork-origin-y',
  '--discovery-bleed',
  '--discovery-stage',
  '--global-nav-width',
  '--page-stage-gutter',
  '--page-stage-nav',
  '--page-stage-pad-end',
  '--page-stage-pad-start',
  '--page-stage-scrollbar',
  '--portal-panel-width',
  '--portal-rail-popover-offset',
  '--portal-rail-reserve',
  '--portal-session-tab-lead',
  '--portal-sheet-end-max-width',
  '--portal-sheet-panel-max-width',
  '--portal-sheet-panel-width',
  '--thread-timeline-inset'
]

// Authored CSS can derive colours/fonts from geometry, but only by naming the variable or one of
// its aliases. A skin whose customCSS never does (the redesign's default Portal skin) must not turn
// every pane-resize frame into a repaint.
const derivesFromGeometry = (css: null | string | undefined): boolean =>
  Boolean(css && GEOMETRY_NAMES.some(name => css.includes(name)))

function themeStyle(style: CSSStyleDeclaration): string {
  let snapshot = ''

  for (let i = 0; i < style.length; i += 1) {
    const name = style.item(i)

    if (GEOMETRY_VARS.has(name)) {
      continue
    }

    snapshot += `${name}:${style.getPropertyValue(name)}${style.getPropertyPriority(name) ? ' !important' : ''};`
  }

  return snapshot
}

/** Subscribe to theme repaints imperatively (ref/canvas, no re-render). */
export function onThemeRepaint(fn: () => void): () => void {
  if (!observer && typeof document !== 'undefined') {
    const root = document.documentElement
    let previousStyle = themeStyle(root.style)
    observer = new MutationObserver(records => {
      const nextStyle = themeStyle(root.style)

      // applyTheme also writes these attributes when only customCSS changes.
      // Even same-value attribute writes must still publish that repaint.
      const themed = nextStyle !== previousStyle || records.some(record => record.attributeName !== 'style')

      previousStyle = nextStyle

      if (themed) {
        publish()
      } else if (derivesFromGeometry(document.getElementById('hermes-desktop-custom-css')?.textContent)) {
        publishAfterFrame()
      }
    })
    observer.observe(root, { attributeFilter: ATTRS, attributes: true })
  }

  listeners.add(fn)

  return () => {
    listeners.delete(fn)

    if (listeners.size === 0) {
      observer?.disconnect()
      observer = null
      // A repaint still waiting on its frame belongs to the listeners that just left: whoever
      // subscribes next has read current styles and hears only about new mutations.
      cancelFramed?.()
      cancelFramed = null
    }
  }
}

/** A counter that ticks on every theme repaint — depend on it to re-resolve colors. */
export function useThemeEpoch(): number {
  const [epoch, setEpoch] = useState(0)

  useEffect(() => onThemeRepaint(() => setEpoch(e => e + 1)), [])

  return epoch
}

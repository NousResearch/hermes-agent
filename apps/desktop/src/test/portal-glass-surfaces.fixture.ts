// A Glass chat window's surfaces in the redesign, for e2e/core/portal-glass-surfaces.spec.ts: the shell
// root, the docked chat sidebar's zone and the chat's stage, under the app's real cascade. The spec
// gives the page a transparent backing, as a Windows Glass window has, and reads the pixels.
import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-stylesheets'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { publishWorkspaceGeometry } from '@/components/pane-shell/geometry'

const LINE = 'The quick brown fox jumps over the lazy dog, 0123456789.'
// The theme provider is not mounted here: give the text the dark theme's ink so its edges read.
const TEXT = 'style="color:#ececef;font-size:14px"'

type GlassScope = 'sidebar' | 'window'

const root = document.documentElement
root.dataset.shell = 'portal'
root.classList.add('dark')
root.dataset.artworkDark = 'vanilla'

document.getElementById('root')!.innerHTML = `
  <div data-contrib-shell="" class="flex h-full min-h-0 w-screen flex-col bg-(--ui-bg-chrome) text-(--ui-text-primary)">
    <div class="flex h-full min-h-0">
      <nav data-slot="global-nav" class="w-[120px] shrink-0"></nav>
      <div data-slot="layout-cover" class="relative flex min-h-0 min-w-0 flex-1">
      <div data-slot="layout-tree" class="relative flex min-h-0 min-w-0 flex-1">
      <div data-tree-group="sessions" data-zone-pane="sessions" class="relative flex h-full w-[320px] flex-col">
        <div data-slot="sidebar" class="portal-sidebar bg-sidebar flex h-full w-[320px] flex-col p-4">
          ${`<p ${TEXT}>${LINE}</p>`.repeat(12)}
        </div>
      </div>
      <div data-tree-group="main" data-zone-pane="workspace" class="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-(--ui-editor-surface-background)">
        <div data-chat-surface="" class="flex flex-col gap-2 p-6">${`<p ${TEXT}>${LINE}</p>`.repeat(12)}</div>
      </div>
      </div>
      </div>
    </div>
  </div>`

// The tree root does this in the app: each Glass panel's artwork is placed from its measured position.
publishWorkspaceGeometry()

/** What store/translucency.ts sets on <html> for Glass at its default 29% tint. */
const setGlass = (scope: GlassScope | null) => {
  root.toggleAttribute('data-hermes-glass-on', scope !== null)
  root.toggleAttribute('data-hermes-glass', scope !== null)

  if (scope === null) {
    root.removeAttribute('data-hermes-glass-scope')
    root.style.removeProperty('--translucency-glass-keep')
    root.style.removeProperty('--glass-rail-edge')
    root.style.removeProperty('--glass-frame-start')
    root.style.removeProperty('--glass-frame-top')
    root.style.removeProperty('--glass-frame-bottom')

    return
  }

  root.setAttribute('data-hermes-glass-scope', scope)
  root.style.setProperty('--translucency-glass-keep', '71%')
  root.style.setProperty(
    '--glass-rail-edge',
    `${Math.round(document.querySelector('[data-slot="sidebar"]')!.getBoundingClientRect().right)}px`
  )

  const frame = document.querySelector('[data-slot="layout-tree"]')!.getBoundingClientRect()
  root.style.setProperty('--glass-frame-start', `${Math.round(frame.left)}px`)
  root.style.setProperty('--glass-frame-top', `${Math.round(frame.top)}px`)
  root.style.setProperty('--glass-frame-bottom', `${Math.round(window.innerHeight - frame.bottom)}px`)
}

Object.assign(window, { setGlass })

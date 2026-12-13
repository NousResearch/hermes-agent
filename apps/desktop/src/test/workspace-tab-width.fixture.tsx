import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/overview-pane.css'
import '@/app/redesign/portal-floating.css'
import '@/app/redesign/portal-shell.css'

import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import { group } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n/context'
import { setInterfaceMode } from '@/store/interface-mode'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import { setTabStripDefault } from '@/store/tabstrip-prefs'
import { ThemeProvider } from '@/themes/context'
import { portalTheme } from '@/themes/portal'

// Fixture for the chat tab strip: the main workspace tab plus two session tabs, one with a long
// title. Mock titles only; nothing here reads a real session.

const TABS = [
  { data: { placement: 'main', uncloseable: true }, id: 'workspace', title: 'Butter' },
  { data: { placement: 'main' }, id: 'session-tile:mint', title: 'Mint' },
  { data: { placement: 'main' }, id: 'session-tile:long', title: 'Refactor the nightly export job to stream rows' }
] as const

function applyThemeSeeds() {
  const root = document.documentElement
  const palette = portalTheme.darkColors ?? portalTheme.colors
  const sidebarBg = palette.sidebarBackground ?? palette.background

  root.classList.add('dark')
  root.style.setProperty('--portal-skin-window', '#0a0a1a')
  root.style.setProperty('--ui-bg-chrome', sidebarBg)
  root.style.setProperty('--ui-bg-elevated', palette.card)
  root.style.setProperty('--ui-editor-surface-background', palette.background)
  root.style.setProperty('--ui-sidebar-surface-background', sidebarBg)
  root.style.setProperty('--ui-text-primary', palette.foreground)
  root.style.setProperty('--ui-text-secondary', palette.mutedForeground)
  root.style.setProperty('--ui-text-tertiary', palette.mutedForeground)
  root.style.setProperty('--ui-stroke-tertiary', palette.border)
  root.style.setProperty('--ui-stroke-quaternary', palette.border)
  root.style.setProperty('--ui-base', '#ffffff')
  root.style.setProperty('--theme-primary', palette.primary)
}

for (const { data, id, title } of TABS) {
  registry.register({ area: 'panes', data, id, render: () => <div className="p-6">{title}</div>, title })
}

provideZoneHeader(usePortalZoneHeader)
installShellAttribute()
installTitlebarBandProperty()
applyThemeSeeds()
setInterfaceMode('advanced')
setTabStripDefault('always')
$shellChoice.set(true)
$layoutTree.set(group(TABS.map(tab => tab.id), { active: 'workspace', id: 'main-zone' }))

createRoot(document.getElementById('root')!).render(
  <I18nProvider>
    <ThemeProvider>
      <RootTooltipProvider>
        <MemoryRouter initialEntries={['/']}>
          <div className="flex h-full min-h-0 w-screen" data-contrib-shell="" style={{ background: 'var(--portal-skin-window)' }}>
            <LayoutTreeRoot titlebar />
          </div>
        </MemoryRouter>
      </RootTooltipProvider>
    </ThemeProvider>
  </I18nProvider>
)

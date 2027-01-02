import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-floating.css'
import '@/app/redesign/portal-shell.css'

import type { ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $layoutTree, $newSessionTabAction } from '@/components/pane-shell/tree/store'
import { Codicon } from '@/components/ui/codicon'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n/context'
import { setInterfaceMode } from '@/store/interface-mode'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import { setTabStripDefault } from '@/store/tabstrip-prefs'
import { ThemeProvider } from '@/themes/context'

// The real tab strip, conversation header and stylesheet around made-up tabs. The address picks the row:
// `chats` (how many, 0 for a tool panel), `front` (a pane id), `extra` (tool tabs after the chats), `side` (pixels taken by
// sidebars), `mode`, `marks` (every chat shows a status mark), and `beside` (another zone with a chat and a
// file tab, at the `start` or the `end` of the row's zone).
const query = new URLSearchParams(window.location.search)

const CHATS = [
  'Plan the spring garden',
  'Refactor the nightly export job so it streams rows',
  'Mint tea',
  'Book the ferry to the island',
  'Sort the holiday photos',
  'Fix the bike light',
  'Compare the two quotes',
  'Review the incident notes',
  'Write the release summary',
  'Water the balcony plants'
]

const glyph = (name: string) => () => <Codicon name={name} size="0.8125rem" />

const EXTRAS: Record<string, { id: string; source?: string; tabLead?: () => ReactNode; title: string }> = {
  browser: { id: 'preview-tile:site', title: 'wiki.invalid' },
  extension: { id: 'scribe:pane', source: 'plugin:scribe', title: 'Scribe notes' },
  file: { id: 'preview-tile:readme', title: 'README.md' },
  files: { id: 'files', tabLead: glyph('files'), title: 'Files' },
  logs: { id: 'logs', title: 'Logs' },
  page: { id: 'route-tile:/artifacts', title: 'Artifacts' },
  plugin: { id: 'plugin-workspace:scribe', title: 'Scribe' },
  terminal: { id: 'terminal', tabLead: glyph('terminal'), title: 'Terminal' }
}

// As wide as the real working / needs-input mark.
const mark = () => <span className="inline-block size-[13px] rounded-full bg-current" />

const chats = CHATS.slice(0, Number(query.get('chats') ?? 3)).map((title, index) => ({
  id: index ? `session-tile:chat-${index}` : 'workspace',
  source: undefined,
  tabLead: query.has('marks') ? mark : undefined,
  title,
  uncloseable: false
}))

const extras = (query.get('extra') ?? '').split(',').filter(Boolean).map(name => ({ source: undefined, tabLead: undefined, ...EXTRAS[name]! }))
const tabs = [...chats, ...extras]
const others = query.has('beside')
  ? [
      { id: 'session-tile:beside', source: undefined, tabLead: undefined, title: 'Tea' },
      { id: 'preview-tile:beside', source: undefined, tabLead: undefined, title: 'notes.md' }
    ]
  : []

for (const { id, source, tabLead, title } of [...tabs, ...others]) {
  registry.register({
    area: 'panes',
    data: { placement: 'main', tabLead },
    id,
    render: () => <div className="p-6">{title}</div>,
    source,
    title
  })
}

// Closing a plugin's only pane switches the plugin off; this one has a second.
registry.register({ area: 'panes', id: 'scribe:other', render: () => null, source: 'plugin:scribe', title: 'Other' })

provideZoneHeader(usePortalZoneHeader)
installShellAttribute()
installTitlebarBandProperty()
setInterfaceMode(query.get('mode') === 'simple' ? 'simple' : 'advanced')
setTabStripDefault('always')
$shellChoice.set(true)
$newSessionTabAction.set(() => undefined)
const row = group(tabs.map(tab => tab.id), { active: query.get('front') ?? 'workspace', id: 'main-zone' })
const beside = group(['session-tile:beside', 'preview-tile:beside'], { active: 'session-tile:beside', id: 'side-zone' })
const place = query.get('beside')

$layoutTree.set(place ? split('row', place === 'start' ? [beside, row] : [row, beside]) : row)

// `locale=ar` in the address turns the row around.
createRoot(document.getElementById('root')!).render(
  <I18nProvider configClient={null} initialLocale={query.get('locale') ?? 'en'}>
    <ThemeProvider>
      <RootTooltipProvider>
        <MemoryRouter initialEntries={['/']}>
          <div
            className="box-border flex h-full min-h-0 w-screen"
            data-contrib-shell=""
            style={{ paddingInlineStart: Number(query.get('side') ?? 0) }}
          >
            <LayoutTreeRoot titlebar />
          </div>
        </MemoryRouter>
      </RootTooltipProvider>
    </ThemeProvider>
  </I18nProvider>
)

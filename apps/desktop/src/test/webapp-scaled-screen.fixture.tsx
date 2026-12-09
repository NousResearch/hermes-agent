import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/redesign/portal-shell.css'

import { host } from '@hermes/plugin-sdk'
import { createRoot } from 'react-dom/client'

import { I18nProvider } from '@/i18n/context'
import { createBrowserZoom } from '@/lib/browser-zoom'
import { type DisplayStatus, viewerHash } from '@/plugins/hermes-bots/screen-connection'
import { BotScreenPane } from '@/plugins/hermes-bots/screen-pane'
import { $screenState } from '@/plugins/hermes-bots/screen-state'
import { ThemeProvider } from '@/themes/context'

const VIEWER_ID = 'scaled-screen-e2e-viewer'

localStorage.clear()
localStorage.setItem('hermes-desktop-mode-v1', 'dark')
localStorage.setItem('hermes-desktop-theme-v2', 'portal')

document.documentElement.dataset.shell = 'portal'
document.documentElement.classList.add('dark')

const params = new URLSearchParams(window.location.search)
const initialScale = Number(params.get('scale')) || 100
const rfbPort = params.get('rfbPort') ?? ''
const zoom = createBrowserZoom('/webapp-scaled-screen-test')
zoom.setPercent(initialScale)

const baseStatus = async (): Promise<DisplayStatus> => {
  const hash = await viewerHash(VIEWER_ID)

  return {
    display: ':21',
    geometry: '1440x900',
    install_command: null,
    installed: true,
    lease: {
      epoch: 1,
      holder: 'human',
      reason: '',
      since: Math.floor(Date.now() / 1000),
      viewer_hash: hash,
      viewer_id: null
    },
    missing: [],
    pid: 4242,
    profile: 'default',
    profile_key: '/synthetic/agent/.hermes',
    running: true,
    socket: '/synthetic/runtime/rfb.sock',
    supported: true
  }
}

host.requestProfile = (async (_route, method) => {
  const status = await baseStatus()

  if (method === 'display.observe') {
    return { ...status, ticket: 'scaled-screen-ticket', viewer_id: VIEWER_ID }
  }

  if (method === 'display.lease.acquire' || method === 'display.lease.release') {
    return { lease: status.lease }
  }

  return status
}) as typeof host.requestProfile

Object.assign(window, {
  hermesDesktop: {
    getConnection: async () => ({
      httpUrl: `http://127.0.0.1:${rfbPort}`,
      wsUrl: `ws://127.0.0.1:${rfbPort}/api/ws`
    }),
    zoom
  },
  setTestZoom: zoom.setPercent
})

$screenState.set({})

function ScaledScreenStage() {
  return (
    <div className="flex h-full w-full bg-background text-foreground" style={{ containerType: 'inline-size' }}>
      <aside aria-label="Sidebar" className="w-[240px] shrink-0 border-r border-border bg-card" />
      <main className="flex min-h-0 min-w-0 flex-1 flex-col" style={{ containerType: 'inline-size' }}>
        <BotScreenPane bot={{ name: 'default' }} />
      </main>
    </div>
  )
}

function FixtureApp() {
  return (
    <I18nProvider>
      <ThemeProvider>
        <ScaledScreenStage />
      </ThemeProvider>
    </I18nProvider>
  )
}

createRoot(document.getElementById('root')!).render(<FixtureApp />)

import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/redesign/portal-controls.css'
import '@/app/redesign/portal-floating.css'

import { useState } from 'react'
import { createRoot } from 'react-dom/client'

import { SimplifiedGlobalNav } from '@/app/chat/sidebar/simplified-global-nav'
import { createPluginContext } from '@/contrib/plugin'
import { $portalMainChatOwner } from '@/store/agent-sidebar-preferences'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { mainOwner, seedMainChats, setMainPage } from './portal-main-chats-data'
import { MainChatsHarness } from './portal-main-chats-harness'

const savedOwner = $portalMainChatOwner.get()
seedMainChats()
$portalMainChatOwner.set(savedOwner)
$shellChoice.set(true)
document.documentElement.dataset.shell = 'portal'
document.documentElement.dataset.hermesDesktopHost = 'browser'
localStorage.setItem('hermes-desktop-mode-v1', 'dark')
document.documentElement.classList.add('dark')

const disposers: (() => void)[] = []
const pluginUrl = '/sidebar-proof-plugin.js'
const plugin = await import(/* @vite-ignore */ pluginUrl)
plugin.default?.register(createPluginContext('nelson', dispose => disposers.push(dispose)))
window.addEventListener('pagehide', () => disposers.reverse().forEach(dispose => dispose()))

function Fixture() {
  const [page, setPage] = useState(1)

  return (
    <MainChatsHarness
      onLoadMoreSessions={async () => {
        setMainPage(page + 1)
        setPage(page + 1)
      }}
    >
      <SimplifiedGlobalNav onNavigate={() => undefined} />
    </MainChatsHarness>
  )
}

// The fixture exposes only deterministic store changes, never a production connection.
Object.assign(window, { sidebarFixture: { mainOwner, setMainPage } })
createRoot(document.getElementById('root')!).render(
  <ThemeProvider>
    <Fixture />
  </ThemeProvider>
)

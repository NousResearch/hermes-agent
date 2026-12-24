import { TextMessagePartProvider } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { $terminals } from '@/app/right-sidebar/terminal/terminals'
import { MarkdownText, MessageTextContent } from '@/components/assistant-ui/markdown-text'
import { $connectionsRegistry } from '@/store/connections'
import { $connection, $currentCwd } from '@/store/session'

const FENCE = '```bash\npwd\n```'

const originalDesktop = window.hermesDesktop

afterEach(() => {
  cleanup()
  $terminals.set([])
  $connectionsRegistry.set(null)
  $currentCwd.set('')
  $connection.set(null)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop })
})

it("Run opens in the folder and on the machine of the reply's own chat, and text outside a chat has no Run", async () => {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { terminal: {} } })
  $connectionsRegistry.set({
    connections: ['local', 'nas'].map(id => ({
      id,
      kind: id === 'local' ? 'local' : 'remote',
      label: id,
      tokenPreview: null,
      tokenSet: false
    })),
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })
  // The main chat is on This device in /primary; the reply is in a tile on nas in /tile.
  $currentCwd.set('/primary')

  render(
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $cwd: atom('/tile'), kind: 'tile' }}>
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'nas', target: 'tile:b' }}>
        <TextMessagePartProvider text={FENCE}>
          <MarkdownText />
        </TextMessagePartProvider>
      </ComposerScopeProvider>
    </SessionViewProvider>
  )

  fireEvent.click(await screen.findByRole('button', { name: 'Run in terminal' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Run' }))
  await waitFor(() => expect($terminals.get()).toHaveLength(1))
  expect($terminals.get()[0]).toMatchObject({ connectionId: 'nas', cwd: '/tile' })
  cleanup()

  // Owner known by profile alone: the scope's connection is only the primary shown for it, so the tab opens
  // on the machine in front, like a new terminal, and never on that stand-in.
  $terminals.set([])
  $connection.set({ connectionId: 'nas' } as never)
  render(
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'work', profileOnly: true }}>
      <TextMessagePartProvider text={FENCE}>
        <MarkdownText />
      </TextMessagePartProvider>
    </ComposerScopeProvider>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Run in terminal' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Run' }))
  await waitFor(() => expect($terminals.get()).toHaveLength(1))
  expect($terminals.get()[0]).toMatchObject({ connectionId: 'nas', cwd: '/primary' })
  cleanup()

  // Bot rooms, Kanban tasks, and foreign previews: no chat owns the text.
  for (const previewOnly of [false, true]) {
    render(<MessageTextContent media={false} previewOnly={previewOnly} text={FENCE} />)
    await screen.findByRole('button', { name: 'Copy code' })
    expect(screen.queryByRole('button', { name: 'Run in terminal' })).toBeNull()
    cleanup()
  }
})

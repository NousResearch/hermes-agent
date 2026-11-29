// The real chat boundary tells a link which bot owns the chat it is in, so a
// remote bot's link goes to that bot's Screen and a local one stays on the rail.
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { stubThreadEnvironment } from '@/components/assistant-ui/test-utils'
import { ExternalLink } from '@/lib/external-link'
import { openScreenLink } from '@/plugins/hermes-bots/screen-link'
import { $previewTabs, closeRightRail } from '@/store/preview'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $selectedStoredSessionId, setSessionOwnerHint } from '@/store/session'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './composer/scope'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

vi.mock('@/plugins/hermes-bots/screen-link', () => ({ openScreenLink: vi.fn().mockResolvedValue(true) }))

stubThreadEnvironment()

afterEach(() => {
  cleanup()
  closeRightRail()
  vi.clearAllMocks()
  $connection.set(null)
  $activeGatewayProfile.set('default')
})

type Connection = NonNullable<ReturnType<typeof $connection.get>>

function renderChat(storedId: string, scope = MAIN_COMPOSER_SCOPE) {
  const view = { ...PRIMARY_SESSION_VIEW, $messages: atom([]), $storedId: atom(storedId), $runtimeId: atom(null) }

  render(
    <SessionViewProvider value={view}>
      <ComposerScopeProvider value={scope}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={vi.fn()}
          onEdit={vi.fn()}
          onReload={vi.fn()}
          onThreadMessagesChange={vi.fn()}
          suppressMessages={false}
        >
          <ExternalLink href="https://example.com/owned">Owned link</ExternalLink>
        </ChatRuntimeBoundary>
      </ComposerScopeProvider>
    </SessionViewProvider>
  )

  return view
}

function installBridge() {
  const openExternal = vi.fn()
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { openExternal, api: vi.fn() } })

  return openExternal
}

it.each(['agtech', 'marketing', 'default'])('a remote %s bot chat link goes to that bot’s Screen', async profile => {
  const storedId = `${profile}-remote-chat`
  const openExternal = installBridge()
  $connection.set({ connectionId: 'r730', mode: 'remote' } as Connection)
  $activeGatewayProfile.set(profile)
  $selectedStoredSessionId.set(storedId)
  setSessionOwnerHint(storedId, { connectionId: 'r730', profile })
  renderChat(storedId)

  fireEvent.click(screen.getByRole('link', { name: 'Owned link' }))

  await waitFor(() =>
    expect(openScreenLink).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'r730', profile }),
      'https://example.com/owned',
      expect.any(Function)
    )
  )
  expect(openExternal).not.toHaveBeenCalled()
  expect($previewTabs.get()).toHaveLength(0)
})

it('a side chat of a remote bot uses the side chat’s owner, not the window’s gateway', async () => {
  installBridge()
  $connection.set({ connectionId: 'other-device', mode: 'remote' } as Connection)
  $activeGatewayProfile.set('some-other-profile')
  renderChat('side-chat', { ...MAIN_COMPOSER_SCOPE, connectionId: 'r730', profile: 'agtech' })

  fireEvent.click(screen.getByRole('link', { name: 'Owned link' }))

  await waitFor(() =>
    expect(openScreenLink).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'r730', profile: 'agtech' }),
      'https://example.com/owned',
      expect.any(Function)
    )
  )
})

it('a local chat link stays on the right rail', async () => {
  installBridge()
  $connection.set({ connectionId: 'local', mode: 'local' } as Connection)
  renderChat('local-chat')

  fireEvent.click(screen.getByRole('link', { name: 'Owned link' }))

  await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/owned'))
  expect(openScreenLink).not.toHaveBeenCalled()
})

it('reports the chat as no longer current once the window moves to another connection', async () => {
  installBridge()
  $connection.set({ connectionId: 'r730', mode: 'remote' } as Connection)
  $activeGatewayProfile.set('agtech')
  setSessionOwnerHint('moving-chat', { connectionId: 'r730', profile: 'agtech' })
  renderChat('moving-chat')

  fireEvent.click(screen.getByRole('link', { name: 'Owned link' }))
  await waitFor(() => expect(openScreenLink).toHaveBeenCalled())

  const isCurrent = vi.mocked(openScreenLink).mock.calls[0][2]

  expect(isCurrent()).toBe(true)
  act(() => $connection.set({ connectionId: 'another-r730', mode: 'remote' } as Connection))
  expect(isCurrent()).toBe(false)
})

import { host } from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PortalAgentMenu } from '@/app/chat/sidebar/portal/portal-agent-menu'
import type { SimplifiedAgent } from '@/app/chat/sidebar/use-simplified-agents'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { stubMenuDomApis } from '@/test/jsdom'

import { $temporaryChats, closeTemporaryChatDialog, TEMPORARY_CHAT_PROVIDER_AREA } from './modes'
import { TemporaryChatDialog } from './temporary-chat-dialog'
import { TemporaryChatLabel } from './temporary-chat-label'

vi.mock('@/app/chat/sidebar/simplified-bot-chat-row', () => ({ useBotModeLoaded: () => false }))

const OPS: SimplifiedAgent = { connectionId: 'lab', gateway: 'Lab box', id: 'lab/ops', label: 'ops', profile: 'ops' }

function renderAgentMenu(sessionId: string) {
  render(
    <MemoryRouter>
      <RootTooltipProvider>
        <PortalAgentMenu agent={OPS} hidden={false} onOpen={() => {}} pending={false} />
        <TemporaryChatDialog />
        <TemporaryChatLabel storedSessionId={sessionId} />
      </RootTooltipProvider>
    </MemoryRouter>
  )
  fireEvent.pointerDown(screen.getByRole('button', { name: /ops · Lab box$/ }), { button: 0, ctrlKey: false })
}

let dispose: (() => void) | null = null

beforeEach(() => {
  stubMenuDomApis()
  vi.spyOn(host, 'profileRoutes').mockResolvedValue([])
})

afterEach(() => {
  cleanup()
  dispose?.()
  dispose = null
  closeTemporaryChatDialog()
  $temporaryChats.set({})
  vi.restoreAllMocks()
})

it('offers a temporary chat from the agent menu but never labels one without an installed provider', async () => {
  renderAgentMenu('s-plain')

  fireEvent.click(await screen.findByRole('menuitem', { name: 'New temporary chat…' }))

  const dialog = await screen.findByRole('dialog')
  expect(dialog.textContent).toContain('Temporary chats aren’t set up')
  expect(dialog.textContent).toContain('saved like any other')
  expect(screen.queryByRole('button', { name: 'Start temporary chat' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Browse plugins' })).toBeTruthy()
  expect(screen.queryByText(/^Temporary chat ·/)).toBeNull()
})

it('shows the provider’s retention before starting, labels the chat it opened, and confirms before saving', async () => {
  const start = vi.fn(async () => 's-temp')
  const save = vi.fn(async () => {})
  dispose = registry.register({
    area: TEMPORARY_CHAT_PROVIDER_AREA,
    data: {
      label: 'Example Private Mode',
      restrictions: 'Memory writes are blocked in every chat on this computer.',
      retention: 'Deleted from history 30 minutes after you close it.',
      save,
      start
    },
    id: 'example',
    source: 'example-plugin'
  })
  renderAgentMenu('s-temp')

  fireEvent.click(await screen.findByRole('menuitem', { name: 'New temporary chat…' }))
  const dialog = await screen.findByRole('dialog')
  expect(dialog.textContent).toContain('New temporary chat with ops')
  expect(dialog.textContent).toContain('Deleted from history 30 minutes after you close it.')
  expect(dialog.textContent).toContain('Memory writes are blocked in every chat on this computer.')
  expect(screen.queryByText(/^Temporary chat ·/)).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Start temporary chat' }))
  await waitFor(() => expect(start).toHaveBeenCalledExactlyOnceWith({ connectionId: 'lab', profile: 'ops' }))

  expect((await screen.findByText(/^Temporary chat ·/)).textContent).toBe('Temporary chat · Example Private Mode')

  fireEvent.click(screen.getByRole('button', { name: 'Save to history…' }))
  expect(save).not.toHaveBeenCalled()
  fireEvent.click(await screen.findByRole('button', { name: 'Save to history' }))
  await waitFor(() => expect(save).toHaveBeenCalledExactlyOnceWith('s-temp'))
  await waitFor(() => expect(screen.queryByText(/^Temporary chat ·/)).toBeNull())
})

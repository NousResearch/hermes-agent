import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const { botMode, openHermesChat } = vi.hoisted(() => ({
  botMode: { loaded: false },
  openHermesChat: vi.fn(async () => 'bot-chat-2')
}))

vi.mock('../../hermes-chat', () => ({ MAIN_HERMES_PROFILE: 'default', openHermesChat }))
vi.mock('../simplified-bot-chat-row', () => ({ useBotModeLoaded: () => botMode.loaded }))
vi.mock('@/app/stable-navigate', () => ({ useStableNavigate: () => () => undefined }))
vi.mock('@/components/ui/agent-orb', () => ({ AgentOrb: () => <span data-testid="orb" /> }))

import { PortalHermesEntry } from './portal-hermes-entry'

function renderEntry() {
  render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <PortalHermesEntry />
      </I18nProvider>
    </MemoryRouter>
  )
}

afterEach(() => {
  cleanup()
  botMode.loaded = false
  openHermesChat.mockClear()
})

describe("the sidebar's pinned Hermes entry", () => {
  it("opens main Hermes's ongoing chat outside Bot Mode", async () => {
    renderEntry()

    fireEvent.click(screen.getByRole('button', { name: /Hermes/ }))
    await act(async () => {})

    expect(openHermesChat).toHaveBeenCalledWith('default', expect.any(Function))
  })

  it("stands down in Bot Mode, whose Hermes row is that chat's door", () => {
    botMode.loaded = true
    renderEntry()

    expect(screen.queryByRole('button', { name: /Hermes/ })).toBeNull()
  })
})

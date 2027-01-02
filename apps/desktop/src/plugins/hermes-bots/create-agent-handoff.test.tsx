/**
 * New agent's handoff and look, in the redesign shell:
 * - typing the Name never re-rolls the automatic orb or colour, and Create saves the look the
 *   preview showed (HADESK-470);
 * - Create confirms the agent by the name the user typed and keeps that notice on screen through
 *   the switch to its chat (HADESK-469).
 * Advanced keeping the dialog's width is a rendered-layout check: e2e/core/webapp-agent-dialog-width.
 */

import type * as Sdk from '@hermes/plugin-sdk'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { Suspense } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { createAgentHarness } from './create-agent-test-utils'
import { translateBots } from './i18n-test-helper'

const mocks = await vi.hoisted(async () => (await import('./create-agent-test-utils')).createMocks())

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const mocked = (await import('./create-agent-test-utils')).sdkMock(await importOriginal(), mocks, () => translateBots)
  mocked.usePortalShell = () => true

  return mocked
})
vi.mock('./canonical-chat', () => ({ createCanonicalChat: mocks.createCanonicalChat }))
vi.mock('./profile-ops', () => ({ deleteBot: mocks.deleteBot }))
vi.mock('./data', async importOriginal => ({ ...(await importOriginal<object>()), saveBotMeta: mocks.saveBotMeta }))
vi.mock('./avatar-image', async importOriginal => ({
  ...(await importOriginal<object>()),
  probeImagen: () => undefined
}))

const { renderDialog } = createAgentHarness(mocks)

const nameInput = () => screen.getByPlaceholderText('inbox-triage')

/** What the avatar tab shows: the preview orb's tint, the pressed swatch and the pressed artwork. */
function lookIn(root: ParentNode) {
  const orb = root.querySelector('[data-slot="agent-orb"]')
  const pressed = [...root.querySelectorAll('[aria-pressed="true"], [aria-checked="true"]')]
    .map(el => el.getAttribute('aria-label'))
    .filter(Boolean)

  return { orb: orb?.getAttribute('style') ?? null, pressed }
}

const dialogRoot = () => screen.getByRole('dialog')

describe('New agent look', () => {
  it('keeps the automatic look while the name is typed, pasted and erased, and saves that look', async () => {
    await renderDialog(true)
    const before = lookIn(dialogRoot())

    expect(before.orb).toBeTruthy()

    for (const value of ['R', 'Re', 'Research', 'Research Bot', 'Research ']) {
      fireEvent.change(nameInput(), { target: { value } })
      expect(lookIn(dialogRoot())).toEqual(before)
    }

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))
    await waitFor(() => expect(mocks.saveBotMeta).toHaveBeenCalled())

    const [, saved] = mocks.saveBotMeta.mock.calls[0] as [unknown, { color?: string; shape: string }]
    const { AvatarEditorPreview, AvatarPicker } = await import('./avatar-picker')
    const replay = render(
      <div data-testid="replay">
        <AvatarEditorPreview color={saved.color ?? null} image={null} name="research" shape={saved.shape} size={56} />
        <AvatarPicker
          color={saved.color ?? null}
          image={null}
          lookName="research"
          onColor={() => undefined}
          onImage={() => undefined}
          onShape={() => undefined}
          shape={saved.shape}
        />
      </div>
    )

    // The saved agent renders the look the dialog offered, whatever its slug hashes to.
    expect(lookIn(replay.getByTestId('replay'))).toEqual(before)
  })
})

describe('New agent handoff', () => {
  it('confirms the agent by its typed name after its chat opens, and keeps that name', async () => {
    await renderDialog(true)
    fireEvent.change(nameInput(), { target: { value: 'Inbox Triage' } })
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith('inbox-triage', { kickoff: true }))
    await waitFor(() =>
      expect(mocks.notify).toHaveBeenCalledWith({
        kind: 'success',
        message: translateBots('editor.created', 'Inbox Triage')
      })
    )

    // Opening the chat clears ordinary notices, so the confirmation must come after it.
    const opened = mocks.createCanonicalChat.mock.invocationCallOrder[0]
    const confirmed =
      mocks.notify.mock.invocationCallOrder[mocks.notify.mock.calls.findIndex(([n]) => n.kind === 'success')]

    expect(confirmed).toBeGreaterThan(opened)
    // The sidebar and chat read the agent by the name typed, not its slug.
    expect(mocks.saveBotMeta).toHaveBeenCalledWith('inbox-triage', expect.objectContaining({ title: 'Inbox Triage' }))
  })
})

describe('New agent handoff fallback', () => {
  it('shows the confirmation only after the fallback new chat has replaced the screen', async () => {
    const { useStore } = await import('@nanostores/react')
    const { useFreshSessionRequest } = await import('@/app/contrib/wiring-effects')
    const { $notifications, clearNotifications, notify } = await import('@/store/notifications')
    const { $freshSessionRequest } = await import('@/store/profile')
    const actual = await vi.importActual<typeof Sdk>('@hermes/plugin-sdk')

    mocks.notify.mockImplementation(notify)
    mocks.createCanonicalChat.mockRejectedValueOnce(new Error('canonical chat unavailable'))
    // The real door: it asks the chat controller for a fresh draft.
    mocks.newChat.mockImplementationOnce(actual.host.newChat)

    // The chat controller, busy for a while (a lazy chunk, a long render) before it commits the
    // fresh draft. Its reset is the real hook calling the real notice sweep.
    let busy = true
    let commit = () => undefined as void
    const committed = new Promise<void>(resolve => (commit = resolve))
    const before = $freshSessionRequest.get()
    const startFreshDraft = () => clearNotifications()

    function ChatController() {
      const request = useStore($freshSessionRequest)

      if (busy && request > before) {
        throw committed
      }

      useFreshSessionRequest(startFreshDraft)

      return null
    }

    render(
      <Suspense fallback={null}>
        <ChatController />
      </Suspense>
    )
    await renderDialog(true)
    fireEvent.change(nameInput(), { target: { value: 'Inbox Triage' } })
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.newChat).toHaveBeenCalledWith('inbox-triage'))
    await act(async () => new Promise(resolve => setTimeout(resolve, 200)))
    // Busy well past a frame, then the fresh draft lands and sweeps ordinary notices.
    await act(async () => {
      busy = false
      commit()
      await committed
    })

    await waitFor(() =>
      expect($notifications.get().map(n => n.message)).toContain(translateBots('editor.created', 'Inbox Triage'))
    )
  })
})

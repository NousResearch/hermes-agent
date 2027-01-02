import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $gateway } from '@/store/gateway'
import { $gatewayState } from '@/store/session'
import { applySessionControlSnapshot, clearAllSessionControl } from '@/store/session-control'

import { ComposerStatusStack } from './index'

const SNAPSHOT = {
  goal: {
    contract: { boundaries: '', constraints: '', outcome: '', stop_when: '', verification: '' },
    gates: [],
    max_turns: 20,
    status: 'active',
    subgoals: [],
    title: 'Ship the release notes',
    turns_used: 1
  },
  heartbeat: null,
  loop: null,
  revision: 'r1',
  updated_at: 1
}

const OWNED_BY_TELEGRAM = {
  detail: '/goal runs in the telegram chat that owns this session, not from this viewer',
  field: 'session_source',
  reason: 'unsupported_command'
}

afterEach(() => {
  cleanup()
  $gateway.set(null as never)
  clearAllSessionControl()
})

// #173492: the refusal as the gateway sends it, through the real store, to what the user reads.
it.each([
  [
    'names the app',
    'unsupported_command',
    { ...OWNED_BY_TELEGRAM, platform: 'telegram' },
    'This is a Telegram chat. Do this in Telegram.'
  ],
  [
    'keeps the sentence of a gateway that sends no app name',
    'unsupported_command',
    OWNED_BY_TELEGRAM,
    OWNED_BY_TELEGRAM.detail
  ],
  [
    'has a plain sentence for a bare code',
    'permission_denied',
    { reason: 'permission_denied' },
    "This chat can't be controlled from here."
  ]
])('a refused goal control %s', async (name, message, data, sentence) => {
  const sessionId = name // its own: a late read of the previous case's chat must not touch this one

  $gateway.set({
    request: async (method: string) => {
      if (method === 'session.control') {
        throw new JsonRpcGatewayError(message, { code: 4001, data })
      }

      return { control: SNAPSHOT }
    }
  } as never)
  $gatewayState.set('open')
  applySessionControlSnapshot(sessionId, SNAPSHOT)
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStatusStack queue={null} sessionId={sessionId} />
      </I18nProvider>
    </MemoryRouter>
  )

  fireEvent.click(await screen.findByRole('button', { name: /pause goal/i }))
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(sentence))
  // Dismissing the action's message uncovers the store's own copy of the same failure.
  fireEvent.click(screen.getByRole('button', { name: /dismiss error/i }))
  const left = screen.getByRole('alert').textContent
  expect(left).toContain(sentence)
  expect(left).not.toMatch(/permission_denied|unsupported_command/)
})

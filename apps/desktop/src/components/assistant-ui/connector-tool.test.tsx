import type { ConnectionOperationTarget } from '@hermes/shared'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  answers,
  move,
  renderCard,
  resetCards,
  SESSION_ID,
  show,
  type Shown
} from '@/components/assistant-ui/cards/connect-card-harness'
import { openConnectionDoneLink } from '@/components/assistant-ui/connector-tool'
import { resolveTranslations } from '@/i18n'
import { $notifications } from '@/store/notifications'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

// The wording the active shell renders (the redesign by default).
const en = resolveTranslations('en')

const GMAIL: ConnectionOperationTarget = {
  action: 'connect',
  connect_url: 'https://connect.example/gmail',
  kind: 'connector',
  name: 'gmail',
  state: 'pending'
}

const DEAD_GMAIL: ConnectionOperationTarget = {
  ...GMAIL,
  connect_url: null,
  state: 'failed'
}

function renderOffer(shown: Shown = { targets: [GMAIL] }) {
  show(shown)

  return renderCard()
}

afterEach(() => {
  cleanup()
  resetCards()
  $notifications.set([])
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.clearAllMocks()
})

function Where() {
  const { pathname, search } = useLocation()

  return <output data-testid="where">{`${pathname}${search}`}</output>
}

describe('ConnectorOffer named-account notice', () => {
  it('names the connected account and opens Rename for that account id on the Connectors tab', async () => {
    setSessionOwnerHint(SESSION_ID, {
      connectionId: 'local',
      profile: 'default'
    })
    show({
      settled: true,
      targets: [
        {
          ...GMAIL,
          alias: 'work',
          connection_id: 'ca_work',
          state: 'connected'
        }
      ]
    })
    renderCard(card => (
      <MemoryRouter initialEntries={['/chat']}>
        <Routes>
          <Route element={card} path="/chat" />
          <Route element={<Where />} path="*" />
        </Routes>
      </MemoryRouter>
    ))

    expect(screen.getAllByText(en.connectors.namedAccount('Gmail', 'work'))).toHaveLength(1)

    fireEvent.click(await screen.findByRole('button', { name: en.connectors.renameAccount }))

    expect(screen.getByTestId('where').textContent).toBe(
      '/capabilities?tab=connectors&connector=gmail&profile=default&rename=ca_work&connection=local'
    )
  })
})

describe('ConnectorTool operation card', () => {
  it('opens the stored link from Connect on a waiting row and answers nothing', () => {
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    renderOffer({ targets: [{ ...GMAIL, state: 'initiated' }] })

    const connect = screen.getByRole('button', { name: 'Connect' })
    expect(connect.hasAttribute('disabled')).toBe(false)
    fireEvent.click(connect)

    expect(openExternal).toHaveBeenCalledWith('https://connect.example/gmail')
    expect(answers).not.toHaveBeenCalled()
  })

  it('Try again asks for a new link once and never opens a browser by itself', () => {
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    renderOffer({ targets: [DEAD_GMAIL] })
    const retry = screen.getByRole('button', { name: en.connectors.retry })
    fireEvent.click(retry)
    fireEvent.click(retry)

    expect(answers.mock.calls).toEqual([[{ action: 'run:gmail', rev: 1, values: {} }]])
    expect(openExternal).not.toHaveBeenCalled()
  })

  it('a refused Try again says so in a toast and leaves the row as it was', async () => {
    renderOffer({ targets: [DEAD_GMAIL] })
    const retry = screen.getByRole('button', { name: en.connectors.retry })
    fireEvent.click(retry)
    move({ seq: 2, targets: [DEAD_GMAIL], working: ['gmail'] })
    expect(retry.getAttribute('aria-busy')).toBe('true')

    move({
      seq: 3,
      targets: [{ ...DEAD_GMAIL, detail: 'A new link could not be made.' }]
    })
    await waitFor(() => {
      expect($notifications.get().map(({ kind, title }) => ({ kind, title }))).toEqual([
        { kind: 'error', title: 'Could not start authorization for Gmail.' }
      ])
    })
    expect(screen.getByRole('button', { name: en.connectors.retry }).hasAttribute('disabled')).toBe(false)
  })

  it('Not now, and Skip remaining once a row resolved, skip what is left and keep the confirmed connection', () => {
    renderOffer()
    fireEvent.click(screen.getByRole('button', { name: en.connectors.skip }))
    expect(answers).toHaveBeenLastCalledWith({
      action: 'skip_rest',
      rev: 1,
      values: {}
    })

    move({
      seq: 2,
      targets: [
        { ...GMAIL, state: 'connected' },
        { ...GMAIL, name: 'notion' }
      ]
    })
    fireEvent.click(screen.getByRole('button', { name: en.connectors.skipRemaining }))
    expect(answers).toHaveBeenLastCalledWith({
      action: 'skip_rest',
      rev: 2,
      values: {}
    })
    expect(screen.getByText(en.connectors.connected)).toBeTruthy()
  })

  it('keeps every row live while another one connects, and never marks it connected', () => {
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    renderOffer({
      targets: [
        GMAIL,
        {
          ...GMAIL,
          connect_url: 'https://connect.example/notion',
          name: 'notion'
        }
      ]
    })

    const [gmail, notion] = screen.getAllByRole('button', { name: en.connectors.connect })
    fireEvent.click(gmail)

    const status = (button: HTMLElement) => button.closest('[data-connector-row]')?.querySelector('[role="status"]')
    expect(notion.hasAttribute('disabled')).toBe(false)
    expect(status(gmail)?.textContent).toBe(en.connectors.waiting)
    expect(status(notion)?.textContent).toBe(en.connectors.notConnected)
    expect(screen.queryByText(en.connectors.connected)).toBeNull()
  })

  it('leaves the other rows live while one gets a new link, and their press waits for the next question', () => {
    const targets = [DEAD_GMAIL, { ...DEAD_GMAIL, name: 'notion' }]
    renderOffer({ targets })

    const [first, second] = screen.getAllByRole('button', {
      name: en.connectors.retry
    })
    fireEvent.click(first)
    expect(first.getAttribute('aria-busy')).toBe('true')
    expect(second.hasAttribute('disabled')).toBe(false)

    fireEvent.click(second)
    expect(answers).toHaveBeenCalledTimes(1)
    move({ seq: 2, targets, working: ['gmail'] })
    expect(answers).toHaveBeenLastCalledWith({
      action: 'run:notion',
      rev: 2,
      values: {}
    })
  })

  it('offers no resting mark and no type badge on a connector row', () => {
    renderOffer({ targets: [GMAIL, { ...GMAIL, name: 'notion' }] })

    for (const row of window.document.querySelectorAll('[data-connector-row]')) {
      expect(row.querySelector('[role="status"] svg')).toBeNull()
    }
    expect(screen.queryByText(en.assistant.catalogInstall.kind.plugin)).toBeNull()
    expect(screen.queryByText(en.assistant.catalogInstall.kind.skill)).toBeNull()
  })

  it('renders a settled operation as three words and no live controls', () => {
    renderOffer({
      settled: true,
      targets: [
        { ...GMAIL, state: 'connected' },
        { ...GMAIL, name: 'notion', state: 'skipped' },
        { ...GMAIL, detail: 'Access denied by user', name: 'linear', state: 'not_connected' }
      ]
    })

    // ScaffoldRow paints every settled tool row as a disabled disclosure button; the contract is
    // that nothing is actionable and nothing explains.
    const buttons = [...window.document.querySelectorAll('[data-connector-offer] button')]

    expect(buttons.every(button => button.hasAttribute('disabled'))).toBe(true)
    expect(screen.queryByRole('button', { name: en.connectors.skip })).toBeNull()
    expect(screen.queryByRole('button', { name: en.connectors.skipRemaining })).toBeNull()
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByText('Skipped')).toBeTruthy()
    expect(screen.getByText('Not connected')).toBeTruthy()
    expect(screen.queryByText('Access denied by user')).toBeNull()
  })
})

describe('openConnectionDoneLink', () => {
  it('shows the chat whose card opened the sign-in, and nothing for a finished or unknown one', () => {
    const navigate = vi.fn()
    const stored = (runtimeId: string) => `stored-of-${runtimeId}`

    show({ targets: [GMAIL] })
    openConnectionDoneLink('operation-9', navigate, stored)
    expect(navigate).not.toHaveBeenCalled()
    openConnectionDoneLink('operation-1', navigate, stored)
    expect(navigate.mock.calls).toEqual([[expect.stringContaining(`stored-of-${SESSION_ID}`)]])

    show({ seq: 2, settled: true, targets: [GMAIL] })
    openConnectionDoneLink('operation-1', navigate, stored)
    expect(navigate).toHaveBeenCalledTimes(1)
  })
})

import type { CardRequestParams } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $cards, CARD_ARG, closeCardRequest, parkCard, toolCard, updateCard } from '@/store/cards'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $openCardSessions } from '@/store/session-card-wait'

import { CardHost } from './card-host'

const respond = vi.fn()

const base: CardRequestParams = {
  card: {
    data: {
      app: 'Gmail',
      approve_url: 'https://portal.test/grants/gr_1',
      connector: 'gmail',
      permissions: ['read'],
      request_id: 'gr_1'
    },
    type: 'grant'
  },
  card_id: 'card_1',
  deadline_at: 9_999_999_999,
  rev: 1,
  session_id: 's1',
  state: 'open',
  tool_call_id: 'call_1',
  view: {
    actions: [
      { id: 'allow', label: 'Allow', role: 'primary' },
      { id: 'not_now', label: 'Not now', role: 'decline' }
    ],
    title: 'Gmail access'
  }
}

/** A type this app was built before: it knows only what the view says. */
const unknownType = {
  ...base,
  card: { data: {}, type: 'lunch' },
  view: {
    actions: [
      { id: 'book', label: 'Book', role: 'primary' },
      { id: 'no', label: 'Skip lunch', role: 'decline' }
    ],
    fields: [{ id: 'name', kind: 'text', label: 'Name', required: true }],
    title: 'Book lunch?'
  }
  // SAFETY: a newer backend sends a card type outside the generated union.
} as unknown as CardRequestParams

const $row = toolCard('s1', 'call_1', { [CARD_ARG]: 'card_1' }, true)

function Row() {
  const card = useStore($row)

  return card ? <CardHost card={card} /> : null
}

function show(params: CardRequestParams, requestId = 'srq-1') {
  rememberServerRequest({ fail: vi.fn(), id: requestId, method: 'card', params: { ...params }, respond })
  parkCard(params, requestId)

  return render(
    <QueryClientProvider client={new QueryClient()}>
      <Row />
    </QueryClientProvider>
  )
}

const bridge = {
  openExternal: vi.fn(async () => undefined),
  portalGrants: {
    approve: vi.fn(),
    deny: vi.fn(async () => 'denied'),
    openPage: vi.fn(async (_id: string, address?: string) => (address ? 'other-portal' : 'opened')),
    read: vi.fn()
  }
}

// The Portal's own record of the request; the card above says only `read`.
const ASKED = { delete: false, read: true, watch: true, write: false }

const person = (
  accounts: { id: string; label: string; mailbox: null | string }[],
  { connector = 'gmail', status = 'pending' } = {}
) => ({
  kind: 'request',
  request: { accounts, agentName: 'soc2-violator', connector, permissions: ASKED, status }
})

beforeEach(() => {
  vi.stubGlobal('hermesDesktop', bridge)
  Object.assign(window, { hermesDesktop: bridge })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $cards.set({})
  $openCardSessions.set(new Set())
  resetServerRequestsForTests()
})

describe('CardHost', () => {
  it('draws a type it has never heard of from its view, and answers what the person filled in', () => {
    show(unknownType)
    expect(screen.getByRole('button', { name: 'Book' }).hasAttribute('disabled')).toBe(true)
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Sid' } })
    fireEvent.click(screen.getByRole('button', { name: 'Book' }))
    expect(respond).toHaveBeenCalledWith({ action: 'book', rev: 1, values: { name: 'Sid' } })
  })

  it.each([
    ['open_url', 1],
    ['submit', 0]
  ] as const)('answers a button of kind %s, and opens the card’s page %d times', (kind, pages) => {
    const view = {
      actions: [
        { id: 'go', kind, label: 'Go', role: 'primary' },
        { id: 'no', label: 'Not now', role: 'decline' }
      ],
      link: { label: 'Review', url: 'https://portal.test/page' },
      title: 'Watch this?'
    } satisfies CardRequestParams['view']

    show({ ...unknownType, view })
    fireEvent.click(screen.getByRole('button', { name: 'Go' }))
    expect(respond).toHaveBeenCalledWith({ action: 'go', rev: 1, values: {} })
    expect(bridge.openExternal).toHaveBeenCalledTimes(pages)
  })

  it('approves the picked account on the Portal before it tells the agent to look', async () => {
    bridge.portalGrants.read.mockResolvedValue(
      person([
        { id: 'acct_1', label: 'work', mailbox: null },
        { id: 'acct_2', label: 'home', mailbox: null }
      ])
    )
    bridge.portalGrants.approve.mockImplementation(async () => {
      expect(respond).not.toHaveBeenCalled()

      return 'approved'
    })
    show(base)
    fireEvent.click(await screen.findByLabelText('home'))
    fireEvent.click(screen.getByRole('button', { name: 'Allow' }))
    await waitFor(() => expect(respond).toHaveBeenCalledWith({ action: 'allow', rev: 1, values: {} }))
    expect(bridge.portalGrants.approve).toHaveBeenCalledWith({
      accountId: 'acct_2',
      permissions: ASKED,
      requestId: 'gr_1'
    })
  })

  it('approves nothing from a card that names another app than its request', async () => {
    bridge.portalGrants.read.mockResolvedValue(
      person([{ id: 'acct_1', label: 'work', mailbox: null }], { connector: 'googlecalendar' })
    )
    show(base)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Review in Nous Portal' }).hasAttribute('disabled')).toBe(false)
    )
    expect(screen.queryByRole('button', { name: 'Allow' })).toBeNull()
  })

  it('does not say no for a request someone allowed first', async () => {
    bridge.portalGrants.read.mockResolvedValue(person([{ id: 'acct_1', label: 'work', mailbox: null }]))
    bridge.portalGrants.deny.mockResolvedValueOnce('approved')
    show(base)
    await screen.findByRole('button', { name: 'Allow' })
    fireEvent.click(screen.getByRole('button', { name: 'Not now' }))
    await waitFor(() => expect(respond).toHaveBeenCalledWith({ action: 'allow', rev: 1, values: {} }))
  })
  it.each([
    ['signed out', { kind: 'signed-out' }, 'Review in Nous Portal', ['gr_1', 'https://evil.test/grants/gr_1']],
    ['without an account to pick', person([]), 'Connect', ['gr_1']]
  ])('never opens the address the agent sent: %s', async (_when, read, button, asked) => {
    bridge.portalGrants.read.mockResolvedValue(read)
    show({
      ...base,
      // SAFETY: the grant card's data with the address changed.
      card: { ...base.card, data: { ...base.card.data, approve_url: 'https://evil.test/grants/gr_1' } }
    } as CardRequestParams)
    await waitFor(() => expect(screen.getByRole('button', { name: button }).hasAttribute('disabled')).toBe(false))
    fireEvent.click(screen.getByRole('button', { name: button }))
    expect(bridge.portalGrants.openPage).toHaveBeenCalledWith(...asked)
    expect(bridge.openExternal).not.toHaveBeenCalled()

    if (button === 'Review in Nous Portal') {
      expect((await screen.findByRole('status')).textContent).toContain('https://evil.test/grants/gr_1')
    }
  })

  it('opens the link of the agent that serves it in the Webapp, which has no Portal login', async () => {
    Object.assign(window, { hermesDesktop: { openExternal: bridge.openExternal } })
    show({ ...base, view: { ...base.view, facts: [{ label: 'Access', value: 'Read + Write' }] } })
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Review in Nous Portal' }).hasAttribute('disabled')).toBe(false)
    )
    fireEvent.click(screen.getByRole('button', { name: 'Review in Nous Portal' }))
    expect(bridge.openExternal).toHaveBeenCalledWith('https://portal.test/grants/gr_1')
    expect(screen.getByText('Read + Write')).toBeTruthy()
    expect((await screen.findByRole('status')).textContent).toBe('Waiting for your browser…')
    expect(respond).not.toHaveBeenCalled()
  })
})

describe('a Watch card', () => {
  const watch = (elsewhere?: { agent: string; movable: boolean }): CardRequestParams => ({
    ...base,
    card: {
      data: { account: 'work', app: 'GitHub', connector: 'github', elsewhere, what: 'new issues in hermes' },
      type: 'watch'
    },
    view: {
      actions: [
        { id: 'start', label: elsewhere ? 'Watch here too' : 'Watch', role: 'primary' },
        { id: 'not_now', label: 'Not now', role: 'decline' }
      ],
      detail: 'new issues in hermes',
      title: 'Watch GitHub'
    }
  })

  const receipt = (view: ReturnType<typeof show>) => view.container.querySelector('[data-card-outcome]')

  it('names the filter, the account and who has it already, and shrinks to a receipt', () => {
    const asked = watch({ agent: 'mac-mini', movable: false })
    const view = show(asked)
    ;['Watch GitHub', 'work', 'new issues in hermes', 'Already on mac-mini'].forEach(text => screen.getByText(text))
    fireEvent.click(screen.getByRole('button', { name: 'Watch here too' }))
    expect(respond).toHaveBeenCalledWith({ action: 'start', rev: 1, values: {} })
    expect(screen.getByText('Watch here too').closest('button')?.getAttribute('aria-busy')).toBe('true')
    act(() => void updateCard('s1', { ...asked, outcome: 'Watch started: GitHub', rev: 2, state: 'done' }))
    expect(screen.queryByRole('button')).toBeNull()
    expect(receipt(view)?.textContent).toMatch(/new issues in hermesGitHub · workWatch started$/)
  })

  it.each([
    ['declined', null, 'Not now'],
    ['withdrawn', 'Watch didn’t start: GitHub', 'Watch didn’t start'],
    ['withdrawn', null, undefined],
    ['dismissed', null, undefined]
  ] as const)('says only what happened when it ends as %s (%s)', (state, outcome, says) => {
    const view = show(watch())
    act(() => void updateCard('s1', { ...watch(), outcome, rev: 2, state }))
    expect(receipt(view)?.lastElementChild?.textContent).toBe(says)
  })
})

describe('the card store', () => {
  it('counts any open card as waiting for the person until it settles', () => {
    show(unknownType)
    expect($openCardSessions.get().has('s1')).toBe(true)
    closeCardRequest('srq-1')
    updateCard('s1', { ...unknownType, rev: 2, state: 'working' })
    expect($openCardSessions.get().has('s1')).toBe(true)
    updateCard('s1', { ...unknownType, rev: 3, state: 'done' })
    expect($openCardSessions.get().has('s1')).toBe(false)
    expect(parkCard(unknownType, 'srq-1')).toBe(false)
    expect($openCardSessions.get().has('s1')).toBe(false)
  })
})

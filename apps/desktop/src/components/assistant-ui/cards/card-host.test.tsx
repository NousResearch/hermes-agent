import type { CardRequestParams } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $cards, closeCardRequest, dismissCards, parkCard, toolCard, updateCard } from '@/store/cards'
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
    title: 'Let this agent use your Gmail?'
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

const $row = toolCard('s1', 'call_1')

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
  portalGrants: { approve: vi.fn(), deny: vi.fn(async () => 'denied'), read: vi.fn() }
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

  it('tells the agent nothing when the Portal refuses the approval', async () => {
    bridge.portalGrants.read.mockResolvedValue(person([{ id: 'acct_1', label: 'work', mailbox: null }]))
    bridge.portalGrants.approve.mockRejectedValue(new Error('offline'))
    show(base)
    fireEvent.click(await screen.findByRole('button', { name: 'Allow' }))
    await waitFor(() => expect(bridge.portalGrants.approve).toHaveBeenCalled())
    expect(respond).not.toHaveBeenCalled()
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

  it('opens the Portal page when this app is signed out', async () => {
    bridge.portalGrants.read.mockResolvedValue({ kind: 'signed-out' })
    show(base)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Review in Nous Portal' }).hasAttribute('disabled')).toBe(false)
    )
    fireEvent.click(screen.getByRole('button', { name: 'Review in Nous Portal' }))
    expect(bridge.openExternal).toHaveBeenCalledWith('https://portal.test/grants/gr_1')
    expect(respond).not.toHaveBeenCalled()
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

  it('ignores a late frame, and a sent message answers with no action', () => {
    show({ ...unknownType, rev: 4 })
    updateCard('s1', { ...unknownType, rev: 3, state: 'done' })
    expect($openCardSessions.get().has('s1')).toBe(true)
    dismissCards('s1')
    expect(respond).toHaveBeenCalledWith({ action: null, rev: 4, values: {} })
  })
})

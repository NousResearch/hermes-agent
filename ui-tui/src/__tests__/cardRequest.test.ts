import type { CardUpdatePayload } from '@hermes/shared/gateway-events'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { reportSettledCard } from '../app/cardPrompt.js'
import { createServerRequestHandler } from '../app/createServerRequestHandler.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { resetServerRequestsForTests } from '../app/serverRequestStore.js'

const opened = vi.hoisted(() => vi.fn())

vi.mock('../lib/openExternalUrl.js', () => ({ openExternalUrl: opened }))

const card = (rev: number, view: object = {}) => ({
  card: { data: {}, type: 'grant' },
  card_id: 'card_1',
  rev,
  session_id: 's1',
  state: 'open',
  view: {
    actions: [
      { id: 'allow', kind: 'open_url', label: 'Allow', role: 'primary' },
      { id: 'not_now', label: 'Not now', role: 'decline' }
    ],
    link: { label: 'Review in Nous Portal', url: 'https://portal.test/grants/gr_1' },
    detail: 'To find the invoice',
    facts: [{ label: 'Access', value: 'Read' }],
    title: 'Gmail access',
    ...view
  }
})

describe('a card in the terminal', () => {
  const lines: string[] = []
  const respond = vi.fn()

  const handle = createServerRequestHandler({
    focusedSessionId: () => 's1',
    ringPromptBell: () => undefined,
    setStatus: () => undefined,
    sys: text => void lines.push(text)
  })

  const show = (params: object, id = 'srq-1') =>
    handle({ fail: vi.fn(), id, method: 'card', params: { ...params }, respond })

  beforeEach(() => {
    lines.length = 0
    vi.clearAllMocks()
    resetOverlayState()
    resetServerRequestsForTests()
  })

  it('prints the whole link once and opens it from the prompt', () => {
    show(card(1))
    show(card(3), 'srq-2')
    expect(lines).toEqual(['https://portal.test/grants/gr_1'])
    expect(getOverlayState().confirm).toMatchObject({
      confirmLabel: 'Review in Nous Portal',
      detail: '“To find the invoice”',
      opensPage: true,
      title: 'Gmail access · Read'
    })

    show(card(1), 'srq-1')
    getOverlayState().confirm?.onConfirm()
    expect(opened).toHaveBeenCalledWith('https://portal.test/grants/gr_1')
    expect(respond).toHaveBeenCalledWith({ action: 'allow', rev: 3 })
  })

  it('sends the answer of a button that submits without opening the card’s page', () => {
    const actions = [
      { id: 'start', kind: 'submit', label: 'Watch', role: 'primary' },
      { id: 'not_now', label: 'Not now', role: 'decline' }
    ]

    show({ ...card(1, { actions }), card_id: 'card_5' })
    expect(getOverlayState().confirm?.confirmLabel).toBe('Watch')
    getOverlayState().confirm?.onConfirm()
    expect(opened).not.toHaveBeenCalled()
    expect(respond).toHaveBeenCalledWith({ action: 'start', rev: 1 })
  })

  it('closes when the person answered somewhere else, and says how it ended', () => {
    show({ ...card(1), card_id: 'card_2' })
    // SAFETY: only the fields reportSettledCard reads.
    const settled = {
      card: { data: {}, type: 'grant' },
      card_id: 'card_2',
      outcome: 'Gmail allowed',
      state: 'done'
    } as unknown as CardUpdatePayload
    reportSettledCard(settled, text => void lines.push(text))
    expect(lines.at(-1)).toBe('Gmail allowed')
    expect(getOverlayState().confirm).toBeNull()
    show({ ...card(1), card_id: 'card_2' }, 'srq-9')
    expect(getOverlayState().confirm).toBeNull()
  })

  it('is not declined by closing it: the link must keep working', () => {
    show({ ...card(1), card_id: 'card_4' })
    getOverlayState().confirm?.onDismiss?.()
    expect(respond).toHaveBeenCalledWith({ action: null, rev: 1 })
  })

  it('declines with the card, and leaves a form to a client that can draw one', () => {
    show({ ...card(1), card_id: 'card_3' })
    getOverlayState().confirm?.onCancel?.()
    expect(respond).toHaveBeenCalledWith({ action: 'not_now', rev: 1 })
    expect(show(card(1, { fields: [{ id: 'key', kind: 'secret', label: 'Key' }] }))).toBe(false)
  })
})

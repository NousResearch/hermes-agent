import { vi } from 'vitest'

import { $cards, parkCard } from './cards'
import { rememberServerRequest } from './server-requests'

/** An access card waiting in `sessionId`, and the only one. Returns what its answers go to. */
export function openTestCard(sessionId: string) {
  const respond = vi.fn()

  const params = {
    card: {
      data: { app: 'Gmail', approve_url: 'https://portal.test', connector: 'gmail', permissions: [], request_id: 'gr_1' },
      type: 'grant' as const
    },
    card_id: 'card_1',
    deadline_at: 9_999_999_999,
    rev: 1,
    session_id: sessionId,
    state: 'open' as const,
    view: { title: 'Let this agent use your Gmail?' }
  }

  $cards.set({})
  rememberServerRequest({ fail: vi.fn(), id: 'srq-card', method: 'card', params, respond })
  parkCard(params, 'srq-card')

  return respond
}

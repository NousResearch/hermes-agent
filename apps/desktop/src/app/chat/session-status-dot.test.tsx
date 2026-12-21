import { render } from '@testing-library/react'
import { expect, it } from 'vitest'

import { rehydrateLiveSessionStatuses } from '@/app/contrib/hooks/use-background-sync'
import { clearAllSessionStates } from '@/store/session-states'

import { SessionStatusDot } from './session-status-dot'

it('reads an active Bot Chat by logical owner with a segment fallback across resets', () => {
  const ownerMarker = { connectionId: 'local', profile: 'default', id: 'root' }
  for (const tip of ['root', 'reset', 'compressed']) {
    for (const id of new Set([tip, ownerMarker.id])) {
      for (const status of ['working', 'waiting', 'idle'] as const) {
        rehydrateLiveSessionStatuses({ sessions: [{ id, session_key: id, status }] })
        const props = tip === 'compressed' ? { logicalSessionId: ownerMarker.id } : { ownerMarker }
        const view = render(<SessionStatusDot {...props} storedSessionId={tip} />)
        const dot = view.queryByRole('status')
        view.unmount()
        clearAllSessionStates()
        expect.soft(Boolean(dot), `${tip}/${id}/${status}`).toBe(status !== 'idle')
        if (status === 'waiting') {
          expect.soft(dot?.className).toContain('bg-ds-warning')
        }
      }
    }
  }
})

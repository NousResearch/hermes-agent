import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { useSelectModelFamily } from '@/app/shell/model-picker/use-model-picker-filters'
import { setModelPreset } from '@/store/model-presets'

import {
  A,
  B,
  cleanupRevisionFenceState,
  mountLiveEnvironment,
  resetRevisionFenceState
} from './model-controls-revision-fence-harness'

vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/confirm', () => ({ confirm: vi.fn() }))

beforeEach(resetRevisionFenceState)
afterEach(cleanupRevisionFenceState)

// The session starts on model A at `ultra`; model B remembers `low`.
function mountPicker() {
  setModelPreset(B.provider, B.model, { effort: 'low' })
  const h = mountLiveEnvironment(5)

  const picker = renderHook(() =>
    useSelectModelFamily({
      controller: h.result.current.menu.controller,
      defaultEffort: h.result.current.menu.defaultEffort,
      recordRecent: false,
      trackSelection: () => undefined
    })
  )

  let picked!: Promise<boolean>

  act(() => {
    picked = picker.result.current({ id: B.model } as never, { slug: B.provider } as never)
  })

  return { h, picked: () => picked }
}

describe('a model pick paints its remembered effort with the model', () => {
  it('shows the picked model with its own effort while the switch is in flight', async () => {
    const { h, picked } = mountPicker()

    await waitFor(() => expect(h.pendingModelReplies).toHaveLength(1))
    expect(PRIMARY_SESSION_VIEW.$model.get()).toBe(B.model)
    expect(PRIMARY_SESSION_VIEW.$reasoningEffort.get()).toBe('low')

    h.owner.model = B.model
    h.owner.provider = B.provider
    h.owner.revision = 6
    h.owner.generation = 3

    await act(async () => {
      h.pendingModelReplies[0].reply.resolve({
        execution_generation: 3,
        model: B.model,
        operation: 'model',
        provider: B.provider,
        revision: 6,
        session_id: h.sid
      })
      await expect(picked()).resolves.toBe(true)
    })

    await waitFor(() => expect(h.owner.effort).toBe('low'))
    expect(PRIMARY_SESSION_VIEW.$reasoningEffort.get()).toBe('low')
    h.queryClient.clear()
  })

  // The session keeps `ultra` when either write fails, so the pill must not stay on `low`.
  it.each([
    ['the model switch is refused', 'switch'],
    ['the effort write is refused after the switch applied', 'effort']
  ] as const)('falls back to the confirmed effort when %s', async (_case, failing) => {
    const { h, picked } = mountPicker()

    await waitFor(() => expect(h.pendingModelReplies).toHaveLength(1))

    await act(async () => {
      if (failing === 'switch') {
        h.pendingModelReplies[0].reply.reject(new Error('switch refused'))
        await expect(picked()).resolves.toBe(false)

        return
      }

      // The gateway's revision stays at 5, so the follow-up effort write hits a revision conflict.
      h.owner.model = B.model
      h.owner.provider = B.provider
      h.pendingModelReplies[0].reply.resolve({
        execution_generation: 3,
        model: B.model,
        operation: 'model',
        provider: B.provider,
        revision: 6,
        session_id: h.sid
      })
      await expect(picked()).resolves.toBe(true)
    })

    if (failing === 'switch') {
      expect(PRIMARY_SESSION_VIEW.$model.get()).toBe(A.model)
      expect(PRIMARY_SESSION_VIEW.$reasoningEffortWire.get()).toBe('ultra')
      expect(h.mutations.filter(m => m.operation === 'reasoning')).toEqual([])
    } else {
      await waitFor(() => expect(h.mutations.some(m => m.operation === 'reasoning')).toBe(true))
    }

    await waitFor(() => expect(PRIMARY_SESSION_VIEW.$reasoningEffort.get()).toBe('ultra'))
    expect(h.owner.effort).toBe('ultra')
    h.queryClient.clear()
  })
})

// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { usePrependMeasurementKeys } from './use-prepend-measurement-keys'

/** Long enough for several animation frames to pass. */
async function frames() {
  await act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, 120))
  })
}

describe('usePrependMeasurementKeys', () => {
  it('keeps measuring a prepend whose budget commit lands frames after the baseline', async () => {
    const { rerender, result } = renderHook(
      ({ budget }: { budget: number }) => usePrependMeasurementKeys('session', budget, 'rows'),
      { initialProps: { budget: 600 } }
    )

    result.current.visibleRowKeysRef.current = ['r2', 'r3']
    act(() => result.current.captureBaseline())

    // The backfill's budget transition is held off past two frames.
    await frames()
    expect(result.current.baselineKeys).toEqual(new Set(['r2', 'r3']))

    // It commits: r1 mounts outside the baseline and is measured unvirtualized.
    result.current.visibleRowKeysRef.current = ['r1', 'r2', 'r3']
    rerender({ budget: 900 })
    expect(result.current.baselineKeys).toEqual(new Set(['r2', 'r3']))

    await frames()
    expect(result.current.baselineKeys).toBeNull()
  })
})

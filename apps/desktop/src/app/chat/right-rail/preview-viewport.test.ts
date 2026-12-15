import { afterEach, describe, expect, it, vi } from 'vitest'

import { $sessionStates } from '@/store/session-states'

import { $previewViewports, actOnPreviewViewport, setPreviewViewport, settledViewportTabs } from './preview-viewport'
import { viewportFit } from './preview-viewport-frame'

// The page the tool measures: whatever `pageSize` says, as the guest would.
let pageSize = { dpr: 1, height: 900, width: 1440 }

vi.mock('./preview-active-tab', () => ({ activePreviewTabFor: () => ({ id: 'tab-1' }) }))
vi.mock('./preview-script-runner', () => ({
  activePreviewScriptRunner: () => async () => JSON.stringify({ ...pageSize, offenders: [], overflowX: 0 })
}))

afterEach(() => {
  $previewViewports.set({})
  $sessionStates.set({})
})

describe('drive_preview viewport answers only with what the page measured', () => {
  it('fails, and gives the pane back, when the page is not at the size asked for', async () => {
    pageSize = { dpr: 1, height: 900, width: 1440 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', label: 'mobile', width: 390 })

    expect(result.success).toBe(false)
    expect(result.error).toContain('1440x900')
    expect($previewViewports.get()['tab-1']).toBeUndefined()
  }, 10_000)

  it('succeeds at the measured size and pixel ratio, and the pane shows that measurement', async () => {
    pageSize = { dpr: 3, height: 844, width: 390 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', label: 'mobile', scale: 3, width: 390 })

    expect(result).toMatchObject({ success: true, viewport: { dpr: 3, height: 844, width: 390 } })
    expect($previewViewports.get()['tab-1']?.measured).toEqual({ dpr: 3, height: 844, width: 390 })
  })
})

describe('a viewport lease belongs to the check (and chat) that set it', () => {
  const chatA = { profile: 'default', runtimeId: 'rt-a', sessionId: 's-a' }
  const chatB = { profile: 'default', runtimeId: 'rt-b', sessionId: 's-b' }

  it('an older check failing on a shared tab leaves the newer check its size', async () => {
    $sessionStates.set({ 'rt-a': { busy: true }, 'rt-b': { busy: true } } as never)
    pageSize = { dpr: 1, height: 768, width: 1024 }

    const older = actOnPreviewViewport({ height: 844, kind: 'viewport', width: 390 }, chatA)
    const newer = await actOnPreviewViewport({ height: 768, kind: 'viewport', width: 1024 }, chatB)

    expect(newer.success).toBe(true)
    expect((await older).success).toBe(false)
    expect($previewViewports.get()['tab-1']).toMatchObject({ runtimeId: 'rt-b', width: 1024 })

    // Chat A's reset (or its turn-end cleanup) is not chat B's to undo either.
    await actOnPreviewViewport({ kind: 'viewport', reset: true }, chatA)
    expect($previewViewports.get()['tab-1']).toMatchObject({ runtimeId: 'rt-b' })
  }, 10_000)

  it('a check whose turn already ended (Stop first) never holds the pane', async () => {
    $sessionStates.set({ 'rt-a': { busy: false } } as never)
    pageSize = { dpr: 1, height: 844, width: 390 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', width: 390 }, chatA)

    expect(result.success).toBe(false)
    expect($previewViewports.get()['tab-1']).toBeUndefined()
  })
})

describe('temporary preview viewport', () => {
  it('ends when the turn that set it settles, and only then', () => {
    const lease = {
      height: 844,
      label: 'mobile',
      runtimeId: 'rt-1',
      width: 390
    }
    const other = {
      height: 768,
      label: '1024x768',
      runtimeId: 'rt-other-window',
      width: 1024
    }
    const unowned = { height: 900, label: 'desktop', runtimeId: undefined, width: 1440 }

    expect(settledViewportTabs({ a: lease, b: other, c: unowned }, { 'rt-1': { busy: true } })).toEqual([])
    expect(settledViewportTabs({ a: lease, b: other, c: unowned }, { 'rt-1': { busy: false } })).toEqual(['a'])

    // Wired to the live session store: Stop or a finished reply clears it.
    setPreviewViewport('tab-1', lease)
    $sessionStates.set({ 'rt-1': { busy: true } } as never)
    expect($previewViewports.get()['tab-1']).toEqual(lease)
    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    expect($previewViewports.get()['tab-1']).toBeUndefined()
  })

  it('fits the page into the pane without enlarging it', () => {
    expect(viewportFit({ height: 900, width: 600 }, 390, 844)).toEqual({
      left: 105,
      scale: 1
    })

    const wide = viewportFit({ height: 700, width: 480 }, 1440, 900)
    expect(wide.scale).toBeCloseTo(1 / 3)
    expect(wide.left).toBe(0)
  })
})

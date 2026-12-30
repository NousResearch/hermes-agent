// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const STORAGE_KEY = 'hermes.desktop.toolDisclosure.v1'
const KEEP_OPENED_STORAGE_KEY = 'hermes.desktop.toolView.keepOpened'

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

describe('tool drawer persistence', () => {
  it('never restores a persisted open tool drawer', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        'tool-entry:m1:tool:call-1': true,
        'tool-run:m1:call-1': true,
        'tool-diff:m1:tool:call-1': true,
        'tool-entry:m2:tool:call-2': false,
        'notes:open': true
      })
    )

    const { $toolDisclosureStates } = await import('./tool-view')

    // Open drawers are ephemeral: a completed turn (and any restart) rests
    // collapsed. Explicit closes, file-edit diffs, and unrelated disclosures
    // still load.
    expect($toolDisclosureStates.get()).toEqual({
      'tool-diff:m1:tool:call-1': true,
      'tool-entry:m2:tool:call-2': false,
      'notes:open': true
    })
  })

  it('restores an open tool drawer when the keep-opened preference is on', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        'tool-entry:m1:tool:call-1': true,
        'tool-run:m1:call-1': true,
        'tool-diff:m1:tool:call-1': true
      })
    )
    window.localStorage.setItem(KEEP_OPENED_STORAGE_KEY, 'true')

    const { $toolDisclosureStates, $keepOpenedToolRows } = await import('./tool-view')

    expect($keepOpenedToolRows.get()).toBe(true)
    expect($toolDisclosureStates.get()).toEqual({
      'tool-entry:m1:tool:call-1': true,
      'tool-run:m1:call-1': true,
      'tool-diff:m1:tool:call-1': true
    })
  })
})

describe('retracting tool drawers', () => {
  it('closes every open row and run in the given turn only', async () => {
    const { $toolDisclosureStates, retractToolDisclosures, setToolDisclosureOpen } = await import('./tool-view')

    setToolDisclosureOpen('tool-entry:m1:tool:call-1', true)
    setToolDisclosureOpen('tool-run:m1:call-1', true)
    setToolDisclosureOpen('tool-entry:m2:tool:call-2', true)
    setToolDisclosureOpen('notes:open', true)

    expect(retractToolDisclosures(['m1'])).toBe(2)
    expect($toolDisclosureStates.get()).toEqual({
      'tool-entry:m1:tool:call-1': false,
      'tool-run:m1:call-1': false,
      'tool-entry:m2:tool:call-2': true,
      'notes:open': true
    })

    // Already retracted: a no-op that reports nothing to do.
    expect(retractToolDisclosures(['m1'])).toBe(0)
  })

  it('never retracts a file-edit diff, even when it is persisted open', async () => {
    const { $toolDisclosureStates, isToolDrawerDisclosureId, retractToolDisclosures, setToolDisclosureOpen } = await import(
      './tool-view'
    )

    expect(isToolDrawerDisclosureId('tool-diff:m1:tool:call-1')).toBe(false)

    setToolDisclosureOpen('tool-diff:m1:tool:call-1', true)

    expect(retractToolDisclosures(['m1'])).toBe(0)
    expect($toolDisclosureStates.get()['tool-diff:m1:tool:call-1']).toBe(true)
  })

  it('leaves opened rows open when the keep-opened preference is on', async () => {
    const { $toolDisclosureStates, retractToolDisclosures, setKeepOpenedToolRows, setToolDisclosureOpen } =
      await import('./tool-view')

    setToolDisclosureOpen('tool-entry:m1:tool:call-1', true)
    setToolDisclosureOpen('tool-run:m1:call-1', true)
    setKeepOpenedToolRows(true)

    expect(retractToolDisclosures(['m1'])).toBe(0)
    expect($toolDisclosureStates.get()).toEqual({
      'tool-entry:m1:tool:call-1': true,
      'tool-run:m1:call-1': true
    })

    // Turning it off hands the rows back to the retract on the next step.
    setKeepOpenedToolRows(false)
    expect(retractToolDisclosures(['m1'])).toBe(2)
    expect($toolDisclosureStates.get()).toEqual({
      'tool-entry:m1:tool:call-1': false,
      'tool-run:m1:call-1': false
    })
  })
})

import { beforeEach, describe, expect, it, vi } from 'vitest'

const STORAGE_KEY = 'hermes.desktop.toolDisclosure.v1'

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
        'tool-entry:m2:tool:call-2': false,
        'notes:open': true
      })
    )

    const { $toolDisclosureStates } = await import('./tool-view')

    // Open drawers are ephemeral: a completed turn (and any restart) rests
    // collapsed. Explicit closes and unrelated disclosures still load.
    expect($toolDisclosureStates.get()).toEqual({
      'tool-entry:m2:tool:call-2': false,
      'notes:open': true
    })
  })

  it('identifies the owning assistant message of a drawer id', async () => {
    const { toolDrawerMessageId } = await import('./tool-view')

    expect(toolDrawerMessageId('tool-entry:assistant-7:tool:call-1')).toBe('assistant-7')
    expect(toolDrawerMessageId('tool-run:assistant-7:call-1')).toBe('assistant-7')
    expect(toolDrawerMessageId('notes:open')).toBeNull()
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

  it('closes one message on its own when it mounts from history', async () => {
    const { $toolDisclosureStates, retractToolDisclosure, setToolDisclosureOpen } = await import('./tool-view')

    setToolDisclosureOpen('tool-entry:m3:tool:call-3', true)
    setToolDisclosureOpen('tool-entry:m4:tool:call-4', true)

    expect(retractToolDisclosure('m3')).toBe(1)
    expect($toolDisclosureStates.get()['tool-entry:m3:tool:call-3']).toBe(false)
    expect($toolDisclosureStates.get()['tool-entry:m4:tool:call-4']).toBe(true)
  })

  it('ignores an empty turn', async () => {
    const { retractToolDisclosures } = await import('./tool-view')

    expect(retractToolDisclosures([])).toBe(0)
  })
})

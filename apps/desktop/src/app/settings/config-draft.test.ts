import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { saveHermesConfig } from '@/hermes'

import { type ConfigSettingsDraft, saveDraftSnapshot } from './config-draft'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  saveHermesConfig: vi.fn()
}))

const draft = (baseline: Record<string, unknown>, removals: ConfigSettingsDraft['removals']): ConfigSettingsDraft => ({
  config: baseline,
  baseline,
  writeScope: 'research',
  version: 2,
  savedVersion: 0,
  removals,
  queue: Promise.resolve()
})

beforeEach(() => vi.mocked(saveHermesConfig).mockReset().mockResolvedValue({ ok: true }))

describe('saveDraftSnapshot', () => {
  it('sends a Delete even when the baseline never held the entry', async () => {
    // After an import that left `personalities` out, the file keeps entries the baseline lacks;
    // a later create + delete of one of those names must still remove it from disk.
    const pending = draft({ display: { personality: '' } }, [{ path: ['personalities', 'poet'], version: 2 }])

    await saveDraftSnapshot(pending, 2, { display: { personality: '' } }, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({}, 'research', { unset: [['personalities', 'poet']] })
    expect(pending.removals).toEqual([])
  })

  it('drops a removal the snapshot re-created, and keeps a later one for its own save', async () => {
    const poet = { personalities: { poet: 'Rhyme.' } }
    const pending = draft(poet, [
      { path: ['personalities', 'poet'], version: 1 },
      { path: ['personalities', 'poet'], version: 3 }
    ])

    await saveDraftSnapshot(pending, 2, poet, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({}, 'research', { unset: [] })
    expect(pending.removals).toEqual([{ path: ['personalities', 'poet'], version: 3 }])
  })
})

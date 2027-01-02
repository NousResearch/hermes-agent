import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getHermesConfigRecord, saveHermesConfig } from '@/hermes'

import { type ConfigSettingsDraft, saveDraftSnapshot } from './config-draft'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(),
  saveHermesConfig: vi.fn()
}))

const draft = (baseline: Record<string, unknown>, removals: ConfigSettingsDraft['removals']): ConfigSettingsDraft => ({
  config: baseline,
  baseline,
  writeScope: 'research',
  version: 2,
  savedVersion: 0,
  removals,
  ownedKeys: [],
  ownedIntent: {},
  queue: Promise.resolve()
})

beforeEach(() => vi.mocked(saveHermesConfig).mockReset().mockResolvedValue({ ok: true }))

describe('saveDraftSnapshot', () => {
  it('never sends a backend-owned key, whatever the snapshot holds for it', async () => {
    // A snapshot taken while a pick was in flight, or after one was refused, may hold any value.
    const pending = {
      ...draft({ stt: { provider: 'local', language: '' } }, [{ path: ['stt', 'provider'], version: 2 }]),
      ownedKeys: ['stt.provider']
    }

    await saveDraftSnapshot(pending, 2, { stt: { provider: 'groq', language: 'en' } }, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({ stt: { language: 'en' } }, 'research', { unset: [] })
    // The baseline keeps what the backend has for it.
    expect(pending.baseline).toEqual({ stt: { provider: 'local', language: 'en' } })
  })

  it('sends a Delete even when the baseline never held the entry', async () => {
    // After an import that left `personalities` out, the file keeps entries the baseline lacks;
    // a later create + delete of one of those names must still remove it from disk.
    const pending = draft({ display: { personality: '' } }, [{ path: ['personalities', 'poet'], version: 2 }])

    await saveDraftSnapshot(pending, 2, { display: { personality: '' } }, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({}, 'research', { unset: [['personalities', 'poet']] })
    expect(pending.removals).toEqual([])
  })

  it('replaces an entry deleted and re-created under the same name, keeping a later removal', async () => {
    // Merged over the old entry, the new personality kept the deleted one's tone in its prompt.
    const pending = draft({ personalities: { poet: { description: 'Verse', system_prompt: 'old', tone: 'Stern' } } }, [
      { path: ['personalities', 'poet'], version: 1 },
      { path: ['personalities', 'poet'], version: 3 }
    ])

    const recreated = { personalities: { poet: { description: 'Verse', system_prompt: 'new' } } }
    await saveDraftSnapshot(pending, 2, recreated, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith(recreated, 'research', { unset: [['personalities', 'poet']] })
    expect(pending.removals).toEqual([{ path: ['personalities', 'poet'], version: 3 }])
  })

  it('keeps an "Always allow" that reached the file after the page read it, and brings nothing else back', async () => {
    const pending = draft({ command_allowlist: ['ls *', 'git push', 'podman *'] }, [])
    const edited = { command_allowlist: ['ls *', 'git push', 'npm run *'] }
    pending.config = edited
    // Meanwhile a chat granted `execute_code`, and another client took `git push` back.
    vi.mocked(getHermesConfigRecord).mockResolvedValue({ command_allowlist: ['ls *', 'podman *', 'execute_code'] })

    await saveDraftSnapshot(pending, 2, edited, 'failed')

    const saved = { command_allowlist: ['ls *', 'execute_code', 'npm run *'] }
    expect(saveHermesConfig).toHaveBeenCalledWith(saved, 'research', { unset: [] })
    // The page shows it, so clearing the list next clears it all.
    expect(pending.config).toEqual(saved)
    expect(pending.baseline).toEqual(saved)
  })

  it('takes over that approval under edits made while the save waits', async () => {
    const edited = { command_allowlist: ['ls *', 'npm run *'], other: 1 }
    const pending = draft({ command_allowlist: ['ls *'], other: 1 }, [])
    pending.config = edited
    vi.mocked(getHermesConfigRecord).mockResolvedValue({ command_allowlist: ['ls *', 'execute_code'], other: 1 })
    vi.mocked(saveHermesConfig).mockImplementationOnce(async () => {
      pending.config = { command_allowlist: ['npm run *'], other: 2 }
      pending.version = 3

      return { ok: true }
    })

    await saveDraftSnapshot(pending, 2, edited, 'failed')

    expect(pending.config).toEqual({ command_allowlist: ['execute_code', 'npm run *'], other: 2 })
  })
})

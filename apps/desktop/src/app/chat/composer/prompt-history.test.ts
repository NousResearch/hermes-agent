import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'

import { promptHistoryEntries, rememberPrompt, resetPromptHistoryCache, suggestFromHistory } from './prompt-history'

afterEach(() => resetPromptHistoryCache())

describe('suggestFromHistory', () => {
  it('skips the whole prompt when a different line contains a credential', () => {
    const entries = ['deploy private\nuse sk-made-up-key-0000', 'deploy staging']

    expect(suggestFromHistory('deploy ', entries)).toBe('staging')
  })

  it("completes the draft's last line from the newest matching history line, as the CLI does", () => {
    const entries = ['fix the lint errors', 'deploy staging\nfix the tests in gateway/', 'fix the tests']

    expect(suggestFromHistory('fix the', entries)).toBe(' lint errors')
    expect(suggestFromHistory('notes:\nfix the t', entries)).toBe('ests in gateway/')
    expect(suggestFromHistory('fix the lint errors', entries)).toBeNull()
    expect(suggestFromHistory('   ', entries)).toBeNull()
    expect(suggestFromHistory('Fix', entries)).toBeNull()
  })
})

describe('rememberPrompt', () => {
  it('never caches a credential, and drops a sent prompt the owner did not keep (refused, failed)', async () => {
    const answers: Record<string, () => Promise<unknown>> = {
      'deploy staging': async () => ({ ok: true, remembered: true }),
      // The owner's detector is broader than the pre-check: it refuses this one.
      'use the key for staging': async () => ({ ok: true, remembered: false }),
      'rotate the staging box': () => Promise.reject(new Error('request timed out')),
      'use sk-made-up-key-0000 for staging': () => new Promise(() => undefined)
    }
    const request = vi.fn((_method: string, params: Record<string, unknown>) => answers[String(params.text)]!())
    const gateway = { connectionState: 'open', request, socketIdentity: {} } as unknown as HermesGateway
    const entries = () => promptHistoryEntries(undefined, null, gateway)

    for (const text of Object.keys(answers)) {
      rememberPrompt(gateway, undefined, null, text)
    }

    // Ordinary prompts complete at once; the key never enters the cache, even while its save is pending.
    expect(entries()).toEqual(['rotate the staging box', 'use the key for staging', 'deploy staging'])

    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(4))
    await vi.waitFor(() => expect(entries()).toEqual(['deploy staging']))
    expect(suggestFromHistory('use ', entries())).toBeNull()
  })
})

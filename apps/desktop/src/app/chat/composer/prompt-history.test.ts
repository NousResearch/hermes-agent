import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'

import { promptHistoryEntries, rememberPrompt, resetPromptHistoryCache, suggestFromHistory } from './prompt-history'

afterEach(() => resetPromptHistoryCache())

describe('suggestFromHistory', () => {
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
  it('stops suggesting a sent prompt the owner left out of the shared history', async () => {
    const remembered: Record<string, boolean> = { 'deploy staging': true, 'use the key for staging': false }
    const request = vi.fn(async (_method: string, params: Record<string, unknown>) => ({
      ok: true,
      remembered: remembered[String(params.text)]
    }))
    const gateway = { connectionState: 'open', request, socketIdentity: {} } as unknown as HermesGateway

    rememberPrompt(gateway, undefined, null, 'deploy staging')
    rememberPrompt(gateway, undefined, null, 'use the key for staging')
    // Both complete at once, before the owner answers.
    expect(promptHistoryEntries(undefined, null, gateway)).toEqual(['use the key for staging', 'deploy staging'])

    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(promptHistoryEntries(undefined, null, gateway)).toEqual(['deploy staging']))
    expect(suggestFromHistory('use the', promptHistoryEntries(undefined, null, gateway))).toBeNull()
  })
})

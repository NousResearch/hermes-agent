import { beforeEach, describe, expect, it, vi } from 'vitest'

const refreshVoiceLiveOwner = vi.fn(async (..._args: unknown[]) => null)

vi.mock('@/store/voice-live', () => ({ refreshVoiceLiveOwner: (...args: unknown[]) => refreshVoiceLiveOwner(...args) }))
vi.mock('./use-scoped-voice-live-status', () => ({ useScopedVoiceLiveStatus: () => ({ status: null }) }))

import { refreshVoiceReadinessAfterSave } from './voice-live-field-options'

beforeEach(() => vi.clearAllMocks())

describe('refreshVoiceReadinessAfterSave', () => {
  const owner = { connectionId: 'conn-b', profile: 'research' }

  it('re-reads the saved owner after a voice config change', () => {
    refreshVoiceReadinessAfterSave({ voice: { voice_chat_mode: 'gemini-live' } }, owner)

    expect(refreshVoiceLiveOwner).toHaveBeenCalledExactlyOnceWith(owner)
  })

  it('ignores saves that touch no voice setting', () => {
    refreshVoiceReadinessAfterSave({ memory: {} }, owner)

    expect(refreshVoiceLiveOwner).not.toHaveBeenCalled()
  })
})

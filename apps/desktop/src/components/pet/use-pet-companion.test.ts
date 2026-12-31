// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { usePetCompanion } from './use-pet-companion'

function mount(focus: string) {
  return renderHook(({ focus: f }: { focus: string }) =>
    usePetCompanion({
      busy: false,
      chatFocus: f,
      chatMessages: [],
      chatOpen: true,
      onAsk: vi.fn(),
      onOpenChat: vi.fn(),
      pluginMessage: null
    }), { initialProps: { focus } })
}

describe('usePetCompanion draft isolation', () => {
  it('clears an unsent draft when the focused session changes', () => {
    const { result, rerender } = mount('s1')
    act(() => result.current.setChatDraft('question about s1'))
    expect(result.current.chatDraft).toBe('question about s1')

    rerender({ focus: 's2' })
    expect(result.current.chatDraft).toBe('')
  })
})

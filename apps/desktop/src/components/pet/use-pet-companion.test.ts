// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { dispatchNativeNotification } from '@/store/native-notifications'
import type { PetChatMessage } from '@/store/pet-chat'

import { usePetCompanion } from './use-pet-companion'

vi.mock('@/store/native-notifications', () => ({
  dispatchNativeNotification: vi.fn(() => true)
}))
vi.mock('@/store/pet', () => ({
  $petInfo: { get: () => ({ displayName: 'Boba' }) }
}))

interface MountProps {
  chatMessages?: PetChatMessage[]
  chatOpen?: boolean
  focus: string
}

function mount(initial: MountProps) {
  return renderHook((props: MountProps) =>
    usePetCompanion({
      busy: false,
      chatFocus: props.focus,
      chatMessages: props.chatMessages ?? [],
      chatOpen: props.chatOpen ?? true,
      onAsk: vi.fn(),
      onOpenChat: vi.fn(),
      pluginMessage: null
    }), { initialProps: initial })
}

const USER: PetChatMessage = { id: 'pc1', role: 'user', text: 'what happened?', at: 1 }
const PET: PetChatMessage = { id: 'pc2', role: 'pet', text: 'the build passed', at: 2, taskId: 'btw_1' }

describe('usePetCompanion', () => {
  beforeEach(() => vi.clearAllMocks())

  it('clears an unsent draft when the focused session changes', () => {
    const { result, rerender } = mount({ focus: 's1' })
    act(() => result.current.setChatDraft('question about s1'))
    expect(result.current.chatDraft).toBe('question about s1')

    rerender({ focus: 's2' })
    expect(result.current.chatDraft).toBe('')
  })

  it('keeps the draft when the same session re-renders', () => {
    const { result, rerender } = mount({ focus: 's1' })
    act(() => result.current.setChatDraft('still here'))

    rerender({ focus: 's1' })
    expect(result.current.chatDraft).toBe('still here')
  })

  it('fires one coalesced OS toast when an answer arrives with the chat closed', () => {
    const { result, rerender } = mount({ chatMessages: [USER], chatOpen: false, focus: 's1' })
    expect(dispatchNativeNotification).not.toHaveBeenCalled()

    rerender({ chatMessages: [USER, PET], chatOpen: false, focus: 's1' })

    expect(dispatchNativeNotification).toHaveBeenCalledTimes(1)
    expect(dispatchNativeNotification).toHaveBeenCalledWith({
      body: 'the build passed',
      coalesceKey: 'pet-answer:pc2',
      kind: 'backgroundDone',
      sessionId: 's1',
      title: 'Boba'
    })
    expect(result.current.hasUnreadAnswer).toBe(true)
  })

  it('stays quiet when the chat is open and the answer arrives', () => {
    const { rerender } = mount({ chatMessages: [USER], chatOpen: true, focus: 's1' })

    rerender({ chatMessages: [USER, PET], chatOpen: true, focus: 's1' })

    expect(dispatchNativeNotification).not.toHaveBeenCalled()
  })
})

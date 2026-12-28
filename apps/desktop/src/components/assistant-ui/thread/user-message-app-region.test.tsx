import { AssistantRuntimeProvider, ExportedMessageRepository, type ThreadMessage } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

const env = vi.hoisted(() => ({ secondary: false }))

vi.mock('@/store/windows', async () => ({
  ...(await vi.importActual<Record<string, unknown>>('@/store/windows')),
  isSecondaryWindow: () => env.secondary
}))

stubThreadEnvironment()
stubThreadViewportSize()

function Harness() {
  const repository = ExportedMessageRepository.fromArray([userMessage(), assistantMessage()])
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: repository,
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onEdit: async () => {},
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

afterEach(() => {
  cleanup()
  env.secondary = false
})

// A `no-drag` rect inside the transcript is not clipped to its scroll
// container: Electron 44 inherits window-drag, so a scrolled-out bubble folds
// its region over the in-flow titlebar above and cancels that titlebar's drag
// region (HADESK-386). Only a secondary window's floating titlebar strip needs
// the bubble carve-out.
describe('user bubble window-drag wear', () => {
  it.each([false, true])('carves the bubble out only in a secondary window (secondary=%s)', secondary => {
    env.secondary = secondary
    const { container } = render(<Harness />)
    const bubble = container.querySelector<HTMLElement>('.composer-human-message')

    expect(bubble).not.toBeNull()
    expect(bubble!.className.includes('[-webkit-app-region:no-drag]')).toBe(secondary)
  })
})

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $touchPointer } from '@/lib/touch-interaction'

import { stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

function Harness({
  isRunning = false,
  onCancel,
  onRestoreToMessage
}: {
  isRunning?: boolean
  onCancel?: () => void
  onRestoreToMessage?: (messageId: string, target?: unknown) => void
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [userMessage()],
    isRunning,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread onCancel={onCancel} onRestoreToMessage={onRestoreToMessage} />
    </AssistantRuntimeProvider>
  )
}

function touchLayout(enabled: boolean) {
  if (enabled) {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  } else {
    delete window.document.documentElement.dataset.hermesDesktopHost
  }

  $touchPointer.set(enabled)
}

afterEach(() => {
  cleanup()
  touchLayout(false)
})

describe('user message touch controls', () => {
  it('does not pin a Stop button over a running prompt on touch', () => {
    touchLayout(true)
    const { container } = render(<Harness isRunning onCancel={vi.fn()} />)

    // The composer owns Stop on touch; the message bubble must not duplicate it.
    expect(screen.queryByRole('button', { name: en.assistant.thread.stop })).toBeNull()
  })

  it('renders Restore in the touch action row and confirms through the thread callback', () => {
    touchLayout(true)
    const onRestoreToMessage = vi.fn()
    const { container } = render(<Harness onRestoreToMessage={onRestoreToMessage} />)

    const restore = container.querySelector('[data-slot="aui_user-touch-restore"]')
    expect(restore).toBeTruthy()
    expect(restore?.getAttribute('aria-label')).toBe(en.assistant.thread.restoreCheckpoint)

    fireEvent.click(restore!)
    expect(screen.getByText(en.assistant.thread.restoreTitle)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: en.assistant.thread.restoreConfirm }))
    expect(onRestoreToMessage).toHaveBeenCalledWith('user-1', {
      text: 'edit me please',
      userOrdinal: 0
    })
  })

  it('keeps the desktop hover overlay and its Stop button', () => {
    touchLayout(false)
    const { container } = render(<Harness isRunning onCancel={vi.fn()} onRestoreToMessage={vi.fn()} />)

    expect(screen.getByRole('button', { name: en.assistant.thread.stop })).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_user-touch-restore"]')).toBeNull()
  })
})

import { render } from '@testing-library/react'
import type { FC } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { TranscriptWindowProvider } from './transcript-window'

/**
 * A history page (a timeline-rail jump) keeps Branch in new chat and drops
 * Restore checkpoint. Branch names the clicked bubble by its durable row so
 * the branch is cut from the full transcript there; Restore rewinds the live
 * chat, so it stays live-only.
 */
let components: Record<string, FC> = {}
let assistantProps: { onBranchInNewChat?: (messageId: string, worktree?: boolean) => void } = {}
let userProps: { onRequestRestoreConfirm?: unknown } = {}

vi.mock('@/components/assistant-ui/thread/list', () => ({
  ThreadMessageList: (props: { components: Record<string, FC> }) => {
    components = props.components

    return null
  }
}))

vi.mock('@/components/assistant-ui/thread/assistant-message', () => ({
  AssistantMessage: (props: typeof assistantProps) => {
    assistantProps = props

    return null
  }
}))

vi.mock('@/components/assistant-ui/thread/user-message', () => ({
  UserMessage: (props: typeof userProps) => {
    userProps = props

    return null
  }
}))

vi.mock('@/components/assistant-ui/thread/timeline', () => ({ ThreadTimeline: () => null }))

vi.mock('@/components/assistant-ui/thread/status', () => ({
  BackgroundResumeNotice: () => null,
  CenteredThreadSpinner: () => null
}))

vi.mock('@/i18n', () => ({
  translateNow: (key: string) => key,
  useI18n: () => ({
    t: {
      assistant: { thread: { restoreBody: 'body', restoreConfirm: 'Restore', restoreTitle: 'Restore?' } },
      common: { cancel: 'Cancel', confirm: 'Confirm', done: 'Done', loading: 'Loading' }
    }
  })
}))

const { Thread } = await import('./index')

const pageReply: ChatMessage = { id: 'page-reply', parts: [], role: 'assistant', rowId: 42 }

function mount(isHistorical: boolean) {
  const onBranchInNewChat = vi.fn()

  render(
    <TranscriptWindowProvider
      value={{
        currentMessages: isHistorical ? [pageReply] : [],
        expandWindow: () => {},
        isHistorical,
        olderAvailable: false
      }}
    >
      <Thread onBranchInNewChat={onBranchInNewChat} onRestoreToMessage={() => {}} sessionId="chat" />
    </TranscriptWindowProvider>
  )

  const { AssistantMessage, UserMessage } = components

  render(
    <>
      <AssistantMessage />
      <UserMessage />
    </>
  )

  return onBranchInNewChat
}

describe('Thread actions on a history page', () => {
  it('keeps Branch, naming the clicked bubble by its durable row, and drops Restore', () => {
    const branch = mount(true)

    expect(userProps.onRequestRestoreConfirm).toBeUndefined()
    assistantProps.onBranchInNewChat?.('page-reply')
    assistantProps.onBranchInNewChat?.('not-on-page')

    expect(branch.mock.calls).toEqual([
      ['page-reply', 42],
      ['not-on-page', null]
    ])
  })

  it('forwards the worktree fork flag with the durable row on a history page and alone on a live one', () => {
    const paged = mount(true)

    assistantProps.onBranchInNewChat?.('page-reply', true)
    expect(paged.mock.calls).toEqual([['page-reply', 42, true]])

    const live = mount(false)

    assistantProps.onBranchInNewChat?.('live-reply', true)
    expect(live.mock.calls).toEqual([['live-reply', undefined, true]])
  })

  it('branches a live bubble by its id alone and keeps Restore', () => {
    const branch = mount(false)

    expect(userProps.onRequestRestoreConfirm).toBeDefined()
    assistantProps.onBranchInNewChat?.('live-reply')

    expect(branch).toHaveBeenCalledTimes(1)
    expect(branch.mock.calls[0]?.[0]).toBe('live-reply')
    expect(branch.mock.calls[0]?.[1]).toBeUndefined()
  })
})

import { MessagePrimitive, type ThreadMessage } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PaneLifecycleContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '../test-utils'

import { HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS, ThreadMessageList } from './list'

stubThreadEnvironment()
stubThreadViewportSize()

const TURNS = 30
let mounts = 0
let unmounts = 0

function Row() {
  useEffect(() => {
    mounts += 1

    return () => {
      unmounts += 1
    }
  }, [])

  return <MessagePrimitive.Root />
}

const components = { AssistantMessage: Row, UserMessage: Row }

const messages: ThreadMessage[] = Array.from({ length: TURNS }, (_, turn): ThreadMessage[] => [
  {
    id: `user-${turn}`,
    createdAt: new Date(0),
    role: 'user',
    content: [{ type: 'text', text: `prompt ${turn}` }],
    attachments: [],
    metadata: { custom: {} }
  },
  {
    id: `assistant-${turn}`,
    createdAt: new Date(0),
    role: 'assistant',
    content: [{ type: 'text', text: 'a paragraph of reply text. '.repeat(40) }],
    status: { type: 'complete', reason: 'stop' },
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  }
]).flat()

const pane = (visible: boolean) => (
  <PaneVisibleContext value={visible}>
    <PaneLifecycleContext value={visible ? 'visible' : 'hot-hidden'}>
      <ThreadRuntime messages={messages}>
        <ThreadMessageList clampToComposer={false} components={components} sessionKey="tab-a" />
      </ThreadRuntime>
    </PaneLifecycleContext>
  </PaneVisibleContext>
)

async function mountBackfilled() {
  mounts = 0
  unmounts = 0

  const view = render(pane(true))

  await waitFor(() => expect(mounts - unmounts).toBe(TURNS * 2))

  return view
}

afterEach(() => {
  vi.useRealTimers()
  cleanup()
})

describe('hot-hidden transcript clamp', () => {
  it('unmounts no rows when a tab is hidden and flipped straight back', async () => {
    const view = await mountBackfilled()
    const mounted = mounts

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    view.rerender(pane(false))
    // Past the click commit, one tick short of the trim the hide armed.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS - 1)
    })

    expect(unmounts).toBe(0)

    view.rerender(pane(true))
    // Past that deadline: a trim the reveal failed to cancel would fire here.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS * 2)
    })

    expect(unmounts).toBe(0)
    expect(mounts).toBe(mounted)
  })

  it('still trims a tab that stays hidden down to its retention budget', async () => {
    const view = await mountBackfilled()

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    view.rerender(pane(false))
    expect(unmounts).toBe(0)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS)
    })

    expect(unmounts).toBeGreaterThan(TURNS)
    expect(mounts - unmounts).toBeGreaterThan(0)
  })
})

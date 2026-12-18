import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { artifactsForSession, clearArtifactRegistry } from '@/store/artifacts'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { MarkdownText } from './markdown-text'

const SESSION = 'session-stream-artifacts'
const metadata = { custom: {}, steps: [], unstable_annotations: [], unstable_data: [], unstable_state: null }

// A fence still streaming: its closing ``` has not arrived yet.
const PARTIAL =
  'Here is a first draft:\n\n```html\n<!doctype html>\n<html><head><title>Juniper Tea House</title>' +
  '<style>body{margin:0;font-family:system-ui,sans-serif;background:#f8fafc;color:#1f2937}main{max-width:560px'

function Transcript({ messages, running }: { messages: ThreadMessage[]; running: boolean }) {
  const runtime = useExternalStoreRuntime({ isRunning: running, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Messages
        components={{ Message: () => <MessagePrimitive.Parts components={{ Text: MarkdownText }} /> }}
      />
    </AssistantRuntimeProvider>
  )
}

function runningReply(content: ThreadMessage['content']): ThreadMessage {
  return {
    content,
    createdAt: new Date(0),
    id: 'assistant-1',
    metadata,
    role: 'assistant',
    status: { type: 'running' }
  } as ThreadMessage
}

describe('artifact registration while the reply streams', () => {
  beforeEach(() => {
    $activeSessionId.set(SESSION)
    $selectedStoredSessionId.set(null)
    clearArtifactRegistry()
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    clearArtifactRegistry()
  })

  it('does not version a half-streamed fence when a later part follows it in the running reply', async () => {
    // A running reply whose text part is no longer the LAST part reads as
    // part-complete in assistant-ui, though the message is still streaming.
    const messages = [
      runningReply([
        { text: PARTIAL, type: 'text' },
        { text: '', type: 'text' }
      ] as ThreadMessage['content'])
    ]

    render(<Transcript messages={messages} running />)
    await screen.findByText('Juniper Tea House')

    expect(artifactsForSession(SESSION)).toHaveLength(0)
  })

  it('registers the finished fence once the reply completes', async () => {
    const full = `${PARTIAL};margin:48px auto}</style></head><body><main><h1>Juniper Tea House</h1>\n</main></body></html>\n\`\`\`\n`
    const done = { ...runningReply([{ text: full, type: 'text' }] as ThreadMessage['content']) }
    const messages = [{ ...done, status: { reason: 'stop', type: 'complete' } } as ThreadMessage]

    render(<Transcript messages={messages} running={false} />)
    await screen.findByText('Juniper Tea House')

    expect(artifactsForSession(SESSION)).toHaveLength(1)
    expect(artifactsForSession(SESSION)[0]?.versions).toHaveLength(1)
  })
})

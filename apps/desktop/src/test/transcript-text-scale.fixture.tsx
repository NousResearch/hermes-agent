import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/components/assistant-ui/thread/redesign.css'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { createRoot } from 'react-dom/client'

import { Thread } from '@/components/assistant-ui/thread'
import type { CanonicalGroupEvent } from '@/plugins/hermes-bots/canonical-group-history'
import { CanonicalGroupContinuedRow, CanonicalGroupPausedRow } from '@/plugins/hermes-bots/canonical-group-routed'
import { RoomMessage, RoomNoticeRow, type RoomStatusLabels, RoomTypingRow } from '@/plugins/hermes-bots/group-room-ui'
import { setChatTextScale } from '@/store/chat-text-scale'

// The redesigned (portal) transcript with the lines drawn at a fixed size that the chat text scale
// must still move: a file edit's +/- counts and diff, a terminal tool's command and exit badge, a
// /usage plan gauge, a single search's result count and duration, a live run's ticker row, and a group
// room's author, notice, paused and continued discussion and typing lines.
document.documentElement.dataset.shell = 'portal'
document.documentElement.classList.add('dark')

Object.assign(window, { setChatTextScale })

const at = new Date('2026-05-01T00:00:00.000Z')
const PATCH_DIFF =
  '--- a/src/main.ts\n+++ b/src/main.ts\n@@ -1,2 +1,2 @@\n-export const main = () => foo()\n+export const main = () => bar()\n'
const USAGE =
  'slash:/usage\nSession Token Usage\nInput tokens:                 13,527\n\nNous Plan\nToday  [||        ]  20% used'

const hits = (count: number) =>
  Array.from({ length: count }, (_, index) => ({ title: `Hit ${index}`, url: `https://example.com/${index}` }))

const search = (id: string, query: string, count: number) => ({
  type: 'tool-call',
  toolCallId: id,
  toolName: 'web_search',
  args: { query },
  argsText: JSON.stringify({ query }),
  result: { success: true, results: hits(count), duration_s: 2 }
})

const metadata = { custom: {}, steps: [], unstable_annotations: [], unstable_data: [], unstable_state: null }

const MESSAGES = [
  { id: 'user-1', role: 'user', content: [{ type: 'text', text: 'Fix the build.' }], createdAt: at, metadata },
  {
    id: 'assistant-1',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'call-patch',
        toolName: 'patch',
        args: { path: 'src/main.ts' },
        argsText: '{"path":"src/main.ts"}',
        result: { success: true, diff: PATCH_DIFF }
      },
      { type: 'text', text: 'Renamed the call.' }
    ],
    createdAt: at,
    metadata,
    status: { type: 'complete', reason: 'stop' }
  },
  {
    id: 'assistant-2',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'call-terminal',
        toolName: 'terminal',
        args: { command: 'tail build.log' },
        argsText: '{"command":"tail build.log"}',
        result: { output: 'error TS2304', exit_code: 1 }
      }
    ],
    createdAt: at,
    metadata,
    status: { type: 'complete', reason: 'stop' }
  },
  {
    id: 'assistant-3',
    role: 'assistant',
    content: [search('call-search', 'vite reload', 3)],
    createdAt: at,
    metadata,
    status: { type: 'complete', reason: 'stop' }
  },
  { id: 'system-1', role: 'system', content: [{ type: 'text', text: USAGE }], createdAt: at, metadata },
  // Still running: the collapsed run shows its latest call in the one-line ticker.
  {
    id: 'assistant-4',
    role: 'assistant',
    content: [search('call-run-a', 'alpha', 2), search('call-run-b', 'bravo', 4)],
    createdAt: at,
    metadata,
    status: { type: 'running' }
  }
] as unknown as ThreadMessage[]

const PAUSED = { seq: 9, kind: 'discussion_paused', payload: {} } as CanonicalGroupEvent

const LABELS = {
  statusWorking: 'working',
  typing: '{name} is typing',
  typingTool: '{name} is running {tool}'
} as RoomStatusLabels

function FixtureApp() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: MESSAGES, isRunning: true, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <div className="flex h-full flex-col">
        <div className="relative min-h-0 flex-1" data-chat-surface="">
          <Thread />
        </div>
        <div data-room-surface="">
          <div data-room-transcript="">
            <RoomMessage author="Teknium" isUser timestampMs={at.getTime()}>
              Ship it.
            </RoomMessage>
            <RoomNoticeRow kind="failed">
              <span data-testid="room-notice-text">scout failed</span>
            </RoomNoticeRow>
            <CanonicalGroupPausedRow event={PAUSED} paused={{ actionable: false, count: 12 }} />
            <CanonicalGroupContinuedRow />
            <RoomTypingRow
              avatar={null}
              labels={LABELS}
              name="scout"
              status={{ kind: 'working', startedAt: Date.now() / 1000 }}
            />
          </div>
        </div>
      </div>
    </AssistantRuntimeProvider>
  )
}

createRoot(document.getElementById('root')!).render(<FixtureApp />)

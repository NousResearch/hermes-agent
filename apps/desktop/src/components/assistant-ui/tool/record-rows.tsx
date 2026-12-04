import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { ToolFallback, ToolGroupSlot, ToolRecordViewContext } from '@/components/assistant-ui/tool/fallback'
import { $interfaceMode } from '@/store/interface-mode'
import { $portalShell } from '@/store/shell-variant'

/** One finished tool call as a group chat's room log records it: which tool ran, whether it succeeded
 *  and how long it took. A room's log reaches every member's gateway, so it carries nothing taken from
 *  the call's arguments or result. */
export interface ToolRecord {
  name: string
  status?: 'ok' | 'error'
  duration_s?: number
}

const RECORD_COMPLETE = { type: 'complete', reason: 'stop' } as const

function recordMessage(id: string, records: readonly ToolRecord[]): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content: records.map((record, index) => ({
      type: 'tool-call',
      toolCallId: `${id}:${index}`,
      toolName: record.name,
      args: {},
      argsText: '',
      isError: record.status === 'error',
      result: {},
      ...(typeof record.duration_s === 'number' ? { toolResultMetadata: { duration_s: record.duration_s } } : {})
    })),
    status: RECORD_COMPLETE,
    createdAt: new Date(0),
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  } as unknown as ThreadMessage
}

// The chat's own tool grouping and rows (``MESSAGE_PARTS_COMPONENTS`` minus text and reasoning, which a
// record never holds). Module-level so the parts memo holds across renders.
const RECORD_PARTS_COMPONENTS = { ToolGroup: ToolGroupSlot, tools: { Fallback: ToolFallback } } as const

function RecordMessage() {
  return <MessagePrimitive.Parts components={RECORD_PARTS_COMPONENTS} />
}

const RECORD_MESSAGE_COMPONENTS = { Message: RecordMessage }

/** Finished tool calls painted with the one-to-one chat's own tool rows, outside a chat transcript: a
 *  read-only runtime holding one completed assistant message of those calls. A record is machinery, so
 *  it shows in the redesigned shell's Advanced mode only; Simple and the classic shell keep the
 *  conversation alone. */
export function ToolRecordRows({ id, records }: { id: string; records: readonly ToolRecord[] }) {
  const portal = useStore($portalShell)
  const advanced = useStore($interfaceMode) === 'advanced'

  return portal && advanced && records.length > 0 ? <ToolRecordThread id={id} records={records} /> : null
}

function ToolRecordThread({ id, records }: { id: string; records: readonly ToolRecord[] }) {
  const messages = useMemo(() => [recordMessage(id, records)], [id, records])
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages, isRunning: false, onNew: async () => {} })

  return (
    // The thread-content slot carries the chat's tool-row styling (the redesigned shell scopes it there);
    // its transcript padding and width cap are the host's, not this inset's.
    <div className="mt-1 grid min-w-0 max-w-none! gap-0.5 px-0!" data-slot="aui_thread-content" data-tool-records="">
      <ToolRecordViewContext.Provider value>
        <AssistantRuntimeProvider runtime={runtime}>
          <ThreadPrimitive.Messages components={RECORD_MESSAGE_COMPONENTS} />
        </AssistantRuntimeProvider>
      </ToolRecordViewContext.Provider>
    </div>
  )
}

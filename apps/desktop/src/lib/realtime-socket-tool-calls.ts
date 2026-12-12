import type { VoiceLiveDelegationOptions } from './voice-live'

/** A function call as the Realtime server reports it (an output item, or the arguments-done event). */
export interface FunctionCallItem {
  type?: string
  status?: string
  name?: string
  call_id?: string
  arguments?: unknown
}

type ToolAction = NonNullable<VoiceLiveDelegationOptions['action']>

/** The shared hand-off tools the gateway's `session.update` declares, by name. */
export const TOOL_ACTIONS: Readonly<Record<string, { action: ToolAction; argument: null | string; status: string }>> = {
  ask_hermes: { action: 'ask', argument: 'request', status: 'working' },
  cancel_hermes: { action: 'cancel', argument: null, status: 'cancelled' },
  steer_hermes: { action: 'steer', argument: 'message', status: 'steered' }
}

export function parseArgs(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object') {
    return raw as Record<string, unknown>
  }

  try {
    const parsed: unknown = JSON.parse(String(raw ?? '{}'))

    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

/**
 * Which function calls may run: only those whose item finished `completed`. A call in a response the
 * user interrupted ends `cancelled`/`incomplete` and must not start work. The completed item arrives as
 * `response.output_item.done`; the response's own terminal status settles calls known only from
 * `response.function_call_arguments.done`. Each call id runs at most once.
 */
export class CompletedToolCalls {
  private readonly pending = new Map<string, { call: FunctionCallItem; responseId: string }>()
  private readonly settled = new Set<string>()
  private readonly finished = new Map<string, string>()
  private readonly run: (call: FunctionCallItem) => void

  constructor(run: (call: FunctionCallItem) => void) {
    this.run = run
  }

  argumentsDone(call: FunctionCallItem, responseId: string): void {
    const callId = String(call.call_id ?? '')

    if (!callId || this.settled.has(callId)) {
      return
    }

    const status = responseId ? this.finished.get(responseId) : undefined

    if (status) {
      this.settle(call, status)
    } else {
      this.pending.set(callId, { call, responseId })
    }
  }

  itemDone(item: FunctionCallItem | undefined): void {
    if (item?.type === 'function_call' && item.call_id && !this.settled.has(item.call_id)) {
      const stashed = this.pending.get(item.call_id)?.call
      this.settle({ ...stashed, ...item }, item.status ?? '')
    }
  }

  responseDone(responseId: string, status: string, output: FunctionCallItem[] = []): void {
    if (responseId) {
      this.finished.set(responseId, status)

      if (this.finished.size > 64) {
        this.finished.delete(this.finished.keys().next().value as string)
      }
    }

    for (const item of output) {
      if (item.type === 'function_call' && item.call_id && !this.settled.has(item.call_id)) {
        this.settle({ ...this.pending.get(item.call_id)?.call, ...item }, item.status ?? status)
      }
    }

    for (const [callId, entry] of [...this.pending]) {
      if (!entry.responseId || entry.responseId === responseId) {
        this.settle(entry.call, status)
        this.pending.delete(callId)
      }
    }
  }

  private settle(call: FunctionCallItem, status: string): void {
    const callId = String(call.call_id ?? '')
    this.settled.add(callId)
    this.pending.delete(callId)

    if (status === 'completed') {
      this.run(call)
    }
  }
}

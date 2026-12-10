import type { ReactNode } from 'react'

/** A contribution rendered in the transcript while an opted-in tool call is being assembled. */
export const TOOL_ARGUMENT_RENDERER_AREA = 'transcript.toolArguments'

export interface ToolArgumentRendererProps {
  /** True after the provider has closed the argument stream; the tool may still be running. */
  final: boolean
  /** True when the provider stream ended before a complete argument payload arrived. */
  aborted: boolean
  /** Accumulated argument JSON so far. May be invalid JSON while fragments are arriving. */
  argumentsText: string
  /** Stable per-call key (provider index, with the call id appended when known). */
  callKey: string
  callId: null | string
  callIndex: null | number
  /** Number of UTF-16 code units received so far. */
  offset: number
  /** Runtime session id whose transcript owns this in-progress call. */
  sessionId: string
  toolName: string
  turnId: string
  /** False once the argument stream has settled or aborted. */
  running: boolean
}

/** Payload for a `transcript.toolArguments` contribution's `data`. */
export interface ToolArgumentRendererContribution {
  /** Exact tool names; a trailing `*` matches a name prefix. */
  tools: readonly string[]
  /** Draw the provisional call. Returning null draws nothing. */
  render: (props: ToolArgumentRendererProps) => ReactNode
}

export function toolArgumentPatternMatches(pattern: string, toolName: string): boolean {
  return pattern.endsWith('*') ? pattern.length > 1 && toolName.startsWith(pattern.slice(0, -1)) : toolName === pattern
}

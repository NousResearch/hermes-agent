import { connectorText, recordOf } from './connector-tools'
import type { ToolResultSource } from './tool-result-metadata'

/**
 * Which surface a tool call renders as.
 *
 * Two consumers have to agree on this and they sit on opposite sides of the
 * app: the transcript decides what to draw, and the DOM render budget decides
 * how much of the transcript to mount. Pricing a turn correctly means pricing
 * what the grouping actually renders, so the classification lives on its own
 * rather than inside either one.
 */

const FILE_EDIT_TOOL_NAMES = new Set(['edit_file', 'patch', 'write_file'])

/** Renders a diff — the deliverable of the turn, and the one card whose cost scales. */
export function isFileEditTool(toolName: string): boolean {
  return FILE_EDIT_TOOL_NAMES.has(toolName)
}

// Tools that draw their own surface and must never be folded into a run's
// summary. Two kinds, for the same reason — the thing on screen IS the point:
//
//   - File edits are the deliverable, not scaffolding. The diff is what the
//     user reviews, so it stays visible at its place in the turn, live and
//     settled, the way a PR shows its changes.
//   - `clarify`, `image_generate` and `delegate_task` bypass ToolEntry to
//     render their own markup: a question the user has to answer, an image
//     they asked for, the several agents a fan-out is running.
//   - `manage_connections` and `manage_catalog` are consent cards; their controls must stay visible.
//   - `set_theme` shows a picker card while it waits for the user, then a one-line receipt.
//   - `setup_beat` is the onboarding chat's card for one beat, then a one-line receipt.
//
// Everything else is ephemeral activity — reads, searches, commands — which is
// what a run summarizes and what the live ticker cycles through.
const CARD_TOOL_NAMES = [
  'clarify',
  'delegate_task',
  'image_generate',
  'manage_catalog',
  'manage_connections',
  'set_theme',
  'setup_beat'
] as const

export type CardToolName = (typeof CARD_TOOL_NAMES)[number]

export function isCardToolName(toolName: string): toolName is CardToolName {
  return (CARD_TOOL_NAMES as readonly string[]).includes(toolName)
}

// Name the run splitter uses for a manage_connections part it has classified as a card.
export const CONNECTION_CARD_KEY = 'manage_connections:card'

export function isCardTool(toolName: string): boolean {
  return isCardToolName(toolName) || toolName === CONNECTION_CARD_KEY || isFileEditTool(toolName)
}

// Cards a finished turn keeps on screen when its work folds into one line: an
// image the user asked for, and the cards they answered or set something up
// through. Everything else (reads, commands, edits, questions, subagents) is the
// work itself and folds with it; the changed-files card still sums the edits.
const VISIBLE_WHEN_WORK_FOLDED = new Set<string>(['image_generate', 'manage_catalog', 'set_theme', 'setup_beat'])

// Work owned entirely by the turn's summary: its rows are drawn from the fold's
// task list, never again beside the answer.
const WORK_SUMMARY_ONLY_TOOLS: Record<string, true> = { delegate_task: true }

// An MCP server can attach a view to any call. Its name alone cannot identify a card.
export function hasMcpApp(part: ToolResultSource): boolean {
  return Boolean(part.toolResultMetadata?.mcp_app)
}

/**
 * Whether a card stays outside a finished turn's folded work.
 *
 * A live `manage_connections` offer is the one card that also has to stay while
 * it is unsettled: a Connect / Reconnect / Install button must never hide in
 * history. Once it settles it is the work the summary names, so it folds with
 * everything else.
 */
export function keepsWhenWorkFolded(part: ToolResultSource & { toolName?: string }): boolean {
  const { result, toolName = '' } = part

  if (hasMcpApp(part)) {
    return true
  }

  if (WORK_SUMMARY_ONLY_TOOLS[toolName] === true) {
    return false
  }

  // A reloaded transcript can name a connection card by its split key rather
  // than the tool itself.
  if (toolName === 'manage_connections' || toolName === CONNECTION_CARD_KEY) {
    // A directory reply has no separate user message: the receipt renders it.
    return result === undefined || Boolean(connectorText(recordOf(result).said)?.trim())
  }

  return VISIBLE_WHEN_WORK_FOLDED.has(toolName)
}

// Activity tools that render nothing at all: `todo` parts are hoisted to a
// dedicated panel above the message content, and a reaction's UI is the emoji
// landing on the bubble. Both still render when they FAIL, which is a bounded
// error row either way.
const SILENT_TOOL_NAMES = new Set(['react_to_message', 'todo', 'todo_list'])

export function isSilentTool(toolName: string): boolean {
  return SILENT_TOOL_NAMES.has(toolName)
}

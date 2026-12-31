/**
 * What `/copy code` and `/copy cmd` copy — mirrors hermes_cli/copy_targets.py.
 * Scope grammar follows Muse Code's `/copy` scope picker (full response / one
 * code block / one command), typed as an argument so CLI and TUI agree.
 */

import type { TranscriptMessage } from '@hermes/shared/gateway-events'

import { parseCodeFences } from './codeFence.js'

export interface CopyItem {
  label: string
  text: string
}

/** Shell tools whose calls `/copy cmd` can copy: Hermes' own `terminal` and Codex's projected
 *  `exec_command`. Mirrors `session_rules.shell_tool_names.SHELL_TOOL_NAMES` (parity test). */
export const SHELL_TOOL_NAMES: Readonly<Record<string, true>> = { terminal: true, exec_command: true }

/** Closed fences of the newest assistant message that has at least one. A
 *  `diff` row is a file edit's automatic patch, not the assistant's text. */
export function latestCodeBlocks(messages: readonly { kind?: string; role: string; text: string }[]): CopyItem[] {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i]!

    if (msg.role !== 'assistant' || msg.kind === 'diff') {
      continue
    }

    const fences = parseCodeFences(msg.text).filter(f => f.closed)

    if (fences.length) {
      return fences.map(f => ({ label: f.language || 'text', text: f.rawContent }))
    }
  }

  return []
}

/** Shell commands of the newest turn that ran any, from the gateway's
 *  `session.history` projection (tool rows carry the call's `args`, and
 *  `not_run` when the user denied it, a guard blocked it or Codex declined it). */
export function latestCommands(messages: readonly TranscriptMessage[]): CopyItem[] {
  const turn: CopyItem[] = []

  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i]!

    if (msg.role === 'user') {
      if (turn.length) {
        break
      }

      continue
    }

    const isShellTool = msg.role === 'tool' && typeof msg.name === 'string' && SHELL_TOOL_NAMES[msg.name] === true
    const command = isShellTool && !msg.not_run ? msg.args?.command : undefined

    if (typeof command === 'string' && command.trim()) {
      turn.push({ label: '$', text: command.trim() })
    }
  }

  return turn.reverse()
}

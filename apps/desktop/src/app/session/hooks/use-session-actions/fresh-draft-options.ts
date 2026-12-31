import { revealTreePane } from '@/components/pane-shell/tree/store'
import { frontPane } from '@/store/fronted-chat'
import type { NewChatWorkspaceTarget } from '@/store/session'

export interface FreshSessionDraftOptions {
  /** The user's own New chat: main gets the keyboard, even when it was already blank. */
  byHand?: boolean
  /** The rail already owns this draft request; do not supersede its activation. */
  preserveProfileSwitch?: boolean
  preserveRoute?: boolean
  replaceRoute?: boolean
  /** Cold reload re-attaches `/` behind a restored stacked tab without fronting `workspace`. */
  revealWorkspace?: boolean
  rotateFreshDraftKey?: boolean
  /** `/new <name>`: the title the draft's session takes on its first send. */
  title?: string
  workspaceTarget?: NewChatWorkspaceTarget
}

export function revealWorkspaceOnFreshDraft(options: FreshSessionDraftOptions): void {
  if (options.byHand) {
    frontPane('workspace')
  } else if (options.revealWorkspace !== false) {
    revealTreePane('workspace')
  }
}

export function normalizeNewChatWorkspaceTarget(target: NewChatWorkspaceTarget): NewChatWorkspaceTarget {
  return typeof target === 'string' ? target.trim() || null : target
}

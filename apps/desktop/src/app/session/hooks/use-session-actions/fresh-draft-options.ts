import { revealTreePane } from '@/components/pane-shell/tree/store'
import type { NewChatWorkspaceTarget } from '@/store/session'

export interface FreshSessionDraftOptions {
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
  if (options.revealWorkspace !== false) {
    revealTreePane('workspace')
  }
}

export function normalizeNewChatWorkspaceTarget(target: NewChatWorkspaceTarget): NewChatWorkspaceTarget {
  return typeof target === 'string' ? target.trim() || null : target
}

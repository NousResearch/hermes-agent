import { revealTreePane } from '@/components/pane-shell/tree/store'
import type { AgentProfileRoute } from '@/store/profile'
import type { NewChatWorkspaceTarget } from '@/store/session'
import type { SessionTileWorkspaceScope } from '@/store/session-states'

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

export interface NewSessionTileOptions {
  anchor?: string
  before?: null | string
  cwd?: null | string
  /** Bind the create to the armed project New chat (`$pendingPortalProjectForNewChat`). */
  claimPendingProject?: boolean
  listed?: boolean
  /** Runs with the new stored id before its tab mounts. */
  onCreated?: (storedSessionId: string) => void
  profile?: string
  route?: AgentProfileRoute | null
  workspaceScope?: SessionTileWorkspaceScope
}

export function revealWorkspaceOnFreshDraft(options: FreshSessionDraftOptions): void {
  if (options.revealWorkspace !== false) {
    revealTreePane('workspace')
  }
}

export function normalizeNewChatWorkspaceTarget(target: NewChatWorkspaceTarget): NewChatWorkspaceTarget {
  return typeof target === 'string' ? target.trim() || null : target
}

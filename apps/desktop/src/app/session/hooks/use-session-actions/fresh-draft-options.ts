import type { NewChatWorkspaceTarget } from '@/store/session'

export interface FreshSessionDraftOptions {
  /** The rail already owns this draft request; do not supersede its activation. */
  preserveProfileSwitch?: boolean
  preserveRoute?: boolean
  replaceRoute?: boolean
  rotateFreshDraftKey?: boolean
  /** `/new <name>`: the title the draft's session takes on its first send. */
  title?: string
  workspaceTarget?: NewChatWorkspaceTarget
}

export function normalizeNewChatWorkspaceTarget(target: NewChatWorkspaceTarget): NewChatWorkspaceTarget {
  return typeof target === 'string' ? target.trim() || null : target
}

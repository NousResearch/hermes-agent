import { revealTreePane } from '@/components/pane-shell/tree/store'
import { $freshDraftKey, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import type { NewChatWorkspaceTarget } from '@/store/session'

export interface FreshSessionDraftOptions {
  /** The rail already owns this draft request; do not supersede its activation. */
  preserveProfileSwitch?: boolean
  preserveRoute?: boolean
  replaceRoute?: boolean
  /** Cold reload re-attaches `/` behind a restored stacked tab without fronting `workspace`. */
  revealWorkspace?: boolean
  rotateFreshDraftKey?: boolean
  /** Words the new chat's composer opens on, saved as its own draft and never sent. */
  starter?: string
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

/** Save the request's starter as the draft of the chat this request just opened (the current fresh
 *  key, named by the request itself, never a later one), unless words are already saved there. */
export function seedFreshDraftStarter(options: FreshSessionDraftOptions): void {
  const key = $freshDraftKey.get()

  if (options.starter && !takeSessionDraft(key).text.trim()) {
    stashSessionDraft(key, options.starter, [])
  }
}

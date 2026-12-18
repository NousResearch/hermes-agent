import type { ProfileScope } from '@/hermes'
import { seedFreshChatDraft, type StarterDraftNotice } from '@/store/composer-seed'
import { $activeProfile } from '@/store/profile'

/** The agent a capability page manages: its connection and profile. */
export interface StarterAgent {
  connectionId: null | string
  profile: string
}

/** The agent a page scoped by `scope` manages; an unscoped page manages the active profile. */
export function starterAgentFor(scope: ProfileScope | undefined): StarterAgent {
  if (scope && typeof scope === 'object') {
    return {
      connectionId: scope.connectionId?.trim() || null,
      profile: scope.profile?.trim() || $activeProfile.get()
    }
  }

  return { connectionId: null, profile: (typeof scope === 'string' && scope.trim()) || $activeProfile.get() }
}

/** The one route every "Try asking" starter takes: open a new chat with `agent` and stage `prompt`
 *  there as an editable draft. Installing, enabling, connecting and sending stay the user's own
 *  steps; nothing here authorizes anything or falls back to another agent. A `notice` (the
 *  capability is turned off) is shown beside the new chat's draft until it is sent. */
export async function stageStarterDraft(agent: StarterAgent, prompt: string, notice?: StarterDraftNotice) {
  // Loaded on use: the new-chat model reaches the session shell, which imports the plugin SDK the
  // capability pages are themselves reachable from; a static import closes that cycle.
  const { startSimplifiedAgentSession } = await import('@/app/chat/sidebar/simplified-new-session-model')

  seedFreshChatDraft(prompt, notice)
  startSimplifiedAgentSession(agent)
}

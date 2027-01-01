import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { ProfileScope } from '@/api/client'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { translateNow } from '@/i18n'
import restartPhrases from '@/lib/restart-phrases.json'
import { agentPluginRestartTarget } from '@/store/agent-plugin-restart'
import { isFreshDraftScope } from '@/store/composer'
import { hasRegistryTopology } from '@/store/connection-registry-state'
import { $activeConnectionId, $connectionsRegistry } from '@/store/connections'
import { notify } from '@/store/notifications'
import { $newChatProfile, resolveNewChatOwnerRoute } from '@/store/profile'
import { primaryConnectionId } from '@/store/session-copy'
import { ambientGatewayOwnsEverySession, sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute, profileScopeForSessionOwner } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import { runGatewayRestart } from '@/store/system-actions'

const PATTERNS = ['^/restart$', ...restartPhrases].map(phrase => new RegExp(phrase, 'i'))

/** Whether the whole message asks to restart Hermes: `/restart`, or one of the phrases messaging catches. */
export const isRestartRequest = (text: string): boolean => PATTERNS.some(pattern => pattern.test(text.trim()))

const unknownMachine = () =>
  translateNow('promptNotices.desktopCommands.restartUnknownMachine', translateNow('commandCenter.restartGateway'))

/** An agent name without a machine: a new chat's pin is one of this computer, a stored chat's is one of the
 *  primary connection. Neither says anything about another machine the window shows. */
const nameIsHere = (pinned: boolean, shown?: null | string): boolean =>
  pinned
    ? (shown || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID
    : !hasRegistryTopology() || primaryConnectionId() === (shown || undefined)

interface RestartingChat {
  sessionId?: null | string
  storedSessionId: null | string
}

/** The chat's own gateway, when it runs on the machine this window is connected to: the only one the
 *  "Restart Hermes" entry restarts. Else the sentence that says why not. */
async function restartScope({
  sessionId,
  storedSessionId
}: RestartingChat): Promise<{ refused: string } | { scope: ProfileScope }> {
  const chat = storedSessionId ?? sessionId

  // A chat not started yet runs where its first message would go: the agent pinned for it, else this window.
  const fresh = !chat || isFreshDraftScope(chat)
  const pinned = fresh ? (resolveNewChatOwnerRoute() ?? $newChatProfile.get()) : null

  if (fresh && !pinned) {
    return { scope: undefined }
  }

  const known =
    pinned || [knownOwnerForSession(storedSessionId), knownOwnerForSession(sessionId)].find(sessionOwnerIsKnown)

  if (!known && ambientGatewayOwnsEverySession()) {
    return { scope: undefined }
  }

  const owner = known ?? (await resolveSessionOwner(chat!).catch(() => undefined))

  if (!sessionOwnerIsKnown(owner)) {
    return { refused: unknownMachine() }
  }

  const window = agentPluginRestartTarget()
  const shown = window.connection || $activeConnectionId.get()

  if (isSessionOwnerRoute(owner) && owner.connectionId !== (shown || LOCAL_CONNECTION_ID)) {
    const machine = $connectionsRegistry.get()?.connections.find(entry => entry.id === owner.connectionId)?.label

    return {
      refused: machine ? translateNow('promptNotices.desktopCommands.restartOtherMachine', machine) : unknownMachine()
    }
  }

  if (typeof owner === 'string' && !nameIsHere(Boolean(pinned), shown)) {
    return { refused: unknownMachine() }
  }

  const scope = profileScopeForSessionOwner(owner)

  // The agent in view: exactly the menu entry's request.
  return { scope: agentPluginRestartTarget(scope).profile === window.profile ? undefined : scope }
}

/** What the "Restart Hermes" menu entry does, for the machine this chat runs on. It asks first and
 *  reports like the entry. Resolves false when nothing can be restarted from here (and says why). */
export async function restartFromChat(chat: RestartingChat): Promise<boolean> {
  const target = await restartScope(chat)

  if ('refused' in target) {
    notify({ id: 'typed-restart', kind: 'warning', message: target.refused })

    return false
  }

  void runGatewayRestart(target.scope, { confirm: true })

  return true
}

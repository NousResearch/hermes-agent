import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { ProfileScope } from '@/api/client'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { translateNow } from '@/i18n'
import restartPhrases from '@/lib/restart-phrases.json'
import { agentPluginRestartTarget } from '@/store/agent-plugin-restart'
import { isFreshDraftScope } from '@/store/composer'
import { $activeConnectionId, $connectionsRegistry } from '@/store/connections'
import { notify } from '@/store/notifications'
import { $newChatProfile, resolveNewChatOwnerRoute } from '@/store/profile'
import { ambientGatewayOwnsEverySession, sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute, profileScopeForSessionOwner } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import { runGatewayRestart } from '@/store/system-actions'

const PATTERNS = ['^/restart$', ...restartPhrases].map(phrase => new RegExp(phrase, 'i'))

/** Whether the whole message asks to restart Hermes: `/restart`, or one of the phrases messaging catches. */
export const isRestartRequest = (text: string): boolean => PATTERNS.some(pattern => pattern.test(text.trim()))

const unknownMachine = () =>
  translateNow('promptNotices.desktopCommands.restartUnknownMachine', translateNow('commandCenter.restartGateway'))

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
  const here = window.connection || $activeConnectionId.get() || LOCAL_CONNECTION_ID

  if (isSessionOwnerRoute(owner) && owner.connectionId !== here) {
    const machine = $connectionsRegistry.get()?.connections.find(entry => entry.id === owner.connectionId)?.label

    return {
      refused: machine ? translateNow('promptNotices.desktopCommands.restartOtherMachine', machine) : unknownMachine()
    }
  }

  // A pin without a machine is an agent of this computer, never of the machine the window shows.
  if (typeof pinned === 'string' && here !== LOCAL_CONNECTION_ID) {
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

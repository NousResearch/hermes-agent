import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { reachablePreviewUrl } from '@/lib/preview-reach'
import { $previewTabs, closeAgentPreview, closeRightRailTab, openPreview, renderedHtmlTarget } from '@/store/preview'
import { roomMemberIsInFront } from '@/store/room-views'
import { previewScopeForRuntime } from '@/store/session-states'

import { type Handler, str } from './server-request-context'

async function openTab(sessionId: string, target: string, cwd: string, label: string) {
  const resolved = await normalizeOrLocalPreviewTarget(target, cwd || undefined, { sessionId })

  if (!resolved) {
    return { error: `Nothing to preview at ${target}.`, success: false }
  }

  const url = resolved.kind === 'url' ? await reachablePreviewUrl(resolved.url) : resolved.url
  const named = label || (url === resolved.url ? '' : resolved.label || target)

  openPreview(
    renderedHtmlTarget({ ...resolved, ...(named && { label: named }), url }),
    sessionId,
    // With the group chat in front this is the open the user is watching for; behind another tab it only
    // adds the page (offer, don't hijack).
    roomMemberIsInFront(sessionId) ? undefined : sessionId,
    previewScopeForRuntime(sessionId),
    undefined,
    // A group chat has no drawer of its own: a pin shows beside whichever chat is in front.
    true
  )

  return { success: true }
}

async function closeTabs(sessionId: string, target: string, cwd: string) {
  if (!target) {
    // Its pages are pinned (openTab), and the plain agent close leaves every pin to the user.
    for (const tab of $previewTabs.get().filter(tab => tab.sessionId === sessionId)) {
      closeRightRailTab(tab.id)
    }

    return { success: true }
  }

  const resolved = await normalizeOrLocalPreviewTarget(target, cwd || undefined, { sessionId })
  const candidates = [target, ...(resolved ? [resolved.source, resolved.url] : [])]

  if (resolved?.kind === 'url') {
    candidates.push(await reachablePreviewUrl(resolved.url))
  }

  closeAgentPreview(
    { ownOnly: true, profile: previewScopeForRuntime(sessionId), runtimeId: null, sessionId },
    candidates
  )

  return { success: true }
}

/** A group-chat member's open_preview / close_preview, answered so the bot knows whether it happened. */
export const previewTab: Handler = ({ request, sessionId }) => {
  const { action, cwd, label, url } = request.params
  const target = str(url).trim()

  const work =
    action === 'close'
      ? closeTabs(sessionId, target, str(cwd))
      : openTab(sessionId, target, str(cwd), str(label).trim())

  void work.then(
    result => request.respond({ value: JSON.stringify(result) }),
    error =>
      request.respond({
        value: JSON.stringify({ error: error instanceof Error ? error.message : String(error), success: false })
      })
  )
}

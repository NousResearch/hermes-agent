import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { PAGE_STAYED } from '@/lib/preview-leave'
import { reachablePreviewUrl } from '@/lib/preview-reach'
import { closeAgentPreview, closeRightRailTab, openAgentPreview, previewTabsFor, renderedHtmlTarget } from '@/store/preview'
import { closingForAgent } from '@/store/preview-page-close'
import { roomMemberIsInFront } from '@/store/room-views'
import { previewScopeForRuntime } from '@/store/session-states'

import { type Handler, str } from './server-request-context'

async function openTab(sessionId: string, target: string, cwd: string, label: string) {
  const resolved = await normalizeOrLocalPreviewTarget(target, cwd || undefined, { sessionId })

  if (!resolved) {
    return { error: `Nothing to preview at ${target}.`, success: false }
  }

  const url = resolved.kind === 'url' ? await reachablePreviewUrl(resolved.url, sessionId) : resolved.url
  const named = label || (url === resolved.url ? '' : resolved.label || target)

  openAgentPreview(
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

const closeResult = (closed: boolean) => (closed ? { success: true } : { error: PAGE_STAYED, success: false })

async function closeTabs(sessionId: string, target: string, cwd: string) {
  if (!target) {
    // Its pages are pinned (openTab), and the plain agent close leaves every pin to the user.
    return closeResult(
      await closingForAgent(() => previewTabsFor(sessionId).forEach(tab => closeRightRailTab(tab.id)))
    )
  }

  const resolved = await normalizeOrLocalPreviewTarget(target, cwd || undefined, { sessionId })
  const candidates = [target, ...(resolved ? [resolved.source, resolved.url] : [])]

  if (resolved?.kind === 'url') {
    candidates.push(await reachablePreviewUrl(resolved.url, sessionId))
  }

  return closeResult(await closeAgentPreview(sessionId, candidates))
}

const CLAIM_STEP_MS = 40

/** Several windows can have the group chat open, and the first to claim a bot's request is the only one that
 *  carries it out. So the one the user is looking at answers at once and the others hold back. */
function claimDelay(sessionId: string): number {
  const behind = roomMemberIsInFront(sessionId) ? 0 : 4
  const unfocused = document.hasFocus() ? 0 : 2
  const withoutPage = previewTabsFor(sessionId).length > 0 ? 0 : 1

  return (behind + unfocused + withoutPage) * CLAIM_STEP_MS
}

/** A group-chat member's open_preview / close_preview, answered so the bot knows whether it happened. */
export const previewTab: Handler = ({ request, sessionId }) => {
  const { action, cwd, label, url } = request.params
  const target = str(url).trim()

  if (action === 'claim') {
    setTimeout(() => request.respond({ value: 'claimed' }), claimDelay(sessionId))

    return
  }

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

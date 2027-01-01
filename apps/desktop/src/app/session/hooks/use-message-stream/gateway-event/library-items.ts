import { hostedArtifactTarget } from '@/store/hosted-artifact-list'
import { askHostedArtifacts } from '@/store/hosted-artifacts'
import { noteLibraryChanged, ownerKeyOf } from '@/store/library-items'
import { openAgentPreview } from '@/store/preview'
import { previewScopeForRuntime, runtimeSessionOwner } from '@/store/session-states'

import { previewOwnerForEvent, sessionIsOnScreen } from '../../use-preview-routing'

import type { GatewayEventContext } from './types'

/** The connector tool that publishes a hosted artifact. */
const PUBLISH_TOOL = 'ARTIFACTS_PUBLISH'

/** Whether this finished tool call published an artifact: called by name, or inside a deferred `tool_call`
 *  (one call or a batch). A wrong yes costs one request that answers "nothing changed". */
function publishedArtifact(payload: GatewayEventContext['payload']): boolean {
  const name = typeof payload?.name === 'string' ? payload.name : ''

  return (
    name.endsWith(PUBLISH_TOOL) ||
    (name === 'tool_call' && JSON.stringify(payload?.args ?? payload?.arguments ?? '').includes(PUBLISH_TOOL))
  )
}

/** The published artifact opens beside the chat that made it, if that chat is on screen: a chat out of
 *  sight opens nothing over the one being read. An address that is not this account's artifact opens nothing. */
function showPublished({ event, payload }: GatewayEventContext, owner: string | undefined): void {
  const runtimeId = event.session_id
  const url = /https?:\/\/[^\s"'\\]+\/a\/art_[a-z0-9]+/.exec(JSON.stringify(payload?.result ?? ''))?.[0]
  const target = url && hostedArtifactTarget({ kind: 'url', label: '', source: url, url }, owner)

  if (!target || event.replayed || !runtimeId || !sessionIsOnScreen(runtimeId)) {
    return
  }

  const runs = runtimeSessionOwner(runtimeId)

  openAgentPreview(
    target,
    previewOwnerForEvent(runtimeId),
    runtimeId,
    previewScopeForRuntime(runtimeId),
    runs && typeof runs === 'object' ? runs.connectionId : undefined
  )
}

/** What a chat's events mean for the Library's lists: a finished reply may have made or delivered a file, and a
 *  finished publish has made or changed an artifact. Each list this window shows is asked for again, and the
 *  artifact opens once the list names it. */
export function noteLibraryEvent(ctx: GatewayEventContext): void {
  const { event, payload } = ctx
  const owner = event.connectionId ? ownerKeyOf(event.connectionId) : undefined

  if (event.type === 'message.complete') {
    noteLibraryChanged(owner)
  } else if (event.type === 'tool.complete' && publishedArtifact(payload)) {
    void askHostedArtifacts('published', owner).then(() => showPublished(ctx, owner))
  }
}

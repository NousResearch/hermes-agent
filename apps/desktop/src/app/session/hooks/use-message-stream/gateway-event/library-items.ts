import { askHostedArtifacts } from '@/store/hosted-artifacts'
import { noteLibraryChanged, ownerKeyOf } from '@/store/library-items'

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

/** What a chat's events mean for the Library's lists: a finished reply may have made or delivered a file, and a
 *  finished publish has made or changed an artifact. Each list this window shows is asked for again. */
export function noteLibraryEvent({ event, payload }: GatewayEventContext): void {
  const owner = event.connectionId ? ownerKeyOf(event.connectionId) : undefined

  if (event.type === 'message.complete') {
    noteLibraryChanged(owner)
  } else if (event.type === 'tool.complete' && publishedArtifact(payload)) {
    void askHostedArtifacts('published', owner)
  }
}

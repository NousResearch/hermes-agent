import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { localPreviewTarget, normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { $activeConnectionId } from '@/store/connections'
import { getPreviewScope, openPreview } from '@/store/preview'

/** A stored session ID identifies a chat within its gateway and profile. The drawer can
 *  change owners while the Webapp reads an HTML file from the gateway. */
export async function openItemPreview({ sessionId, value }: ArtifactRecord) {
  const connection = $activeConnectionId.get()
  const profile = getPreviewScope()
  // A file gone from this computer resolves to nothing; its tab still says so, a dead click would not.
  const target = (await normalizeOrLocalPreviewTarget(value, undefined, { sessionId })) ?? localPreviewTarget(value)

  if (target && connection === $activeConnectionId.get() && profile === getPreviewScope()) {
    openPreview(target, sessionId)
  }
}

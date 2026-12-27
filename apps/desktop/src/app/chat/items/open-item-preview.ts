import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { $activeConnectionId } from '@/store/connections'
import { getPreviewScope, openPreview } from '@/store/preview'

/** A stored session ID identifies a chat within its gateway and profile. The drawer can
 *  change owners while the Webapp reads an HTML file from the gateway. */
export async function openItemPreview({ sessionId, value }: ArtifactRecord) {
  const connection = $activeConnectionId.get()
  const profile = getPreviewScope()
  const target = await normalizeOrLocalPreviewTarget(value, undefined, { sessionId })

  if (target && connection === $activeConnectionId.get() && profile === getPreviewScope()) {
    openPreview(target, sessionId)
  }
}

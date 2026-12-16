import type { ImagePinDraftOwner, ImagePinEditAdapter, ImagePinSourceRef } from './adapter'
import { imagePinSourcePath, routeForSession } from './api-adapter'

/**
 * Draft identity for a lightbox source: the chat's AUTHORITATIVE owner bound to one gateway
 * by the same guarded lookup the edit route uses (`routeForSession`), the stored session and
 * the gateway-side file. An untagged owner is named by the machine untagged requests reached
 * when the lookup began; a machine switch during the lookup yields no draft.
 */
export async function resolveImagePinDraftOwner(source: ImagePinSourceRef): Promise<ImagePinDraftOwner | null> {
  const sourcePath = imagePinSourcePath(source.path)
  const sessionId = source.sessionId?.trim()

  if (!sourcePath || !sessionId) {
    return null
  }

  const route = await routeForSession(sessionId)

  if (!route) {
    return null
  }

  const connectionId = route.connectionId ?? `untagged:${route.servedBy ?? ''}`

  return { connectionId, profile: route.profile, sessionId, sourcePath }
}

export function imagePinDraftOwner(
  adapter: ImagePinEditAdapter,
  source: ImagePinSourceRef
): Promise<ImagePinDraftOwner | null> {
  return (adapter.draftOwner ?? resolveImagePinDraftOwner)(source)
}

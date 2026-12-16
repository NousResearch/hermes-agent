import { ambientOwnerConnectionId, getApiRequestConnection } from '@/api/client'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { profileScopeForSessionOwner } from '@/store/session-request-router'

import type { ImagePinDraftOwner, ImagePinEditAdapter, ImagePinSourceRef } from './adapter'
import { imagePinSourcePath } from './api-adapter'

/**
 * Draft identity for a lightbox source: the chat's AUTHORITATIVE owner (the same
 * `resolveSessionOwner` ladder the edit route uses), the stored session and the
 * gateway-side file. An untagged owner is named by the machine untagged requests
 * reach right now, so the same profile name on another gateway is another draft.
 */
export async function resolveImagePinDraftOwner(source: ImagePinSourceRef): Promise<ImagePinDraftOwner | null> {
  const sourcePath = imagePinSourcePath(source.path)
  const sessionId = source.sessionId?.trim()

  if (!sourcePath || !sessionId) {
    return null
  }

  const scope = profileScopeForSessionOwner(await resolveSessionOwner(sessionId))
  const profile = (typeof scope === 'string' ? scope : scope?.profile)?.trim()

  if (!profile) {
    return null
  }

  const tagged = (typeof scope === 'object' ? scope?.connectionId : null)?.trim() || getApiRequestConnection()
  const connectionId = tagged || `untagged:${ambientOwnerConnectionId() ?? ''}`

  return { connectionId, profile, sessionId, sourcePath }
}

export function imagePinDraftOwner(adapter: ImagePinEditAdapter, source: ImagePinSourceRef): Promise<ImagePinDraftOwner | null> {
  return (adapter.draftOwner ?? resolveImagePinDraftOwner)(source)
}

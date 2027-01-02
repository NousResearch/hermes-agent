import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { hermesApi, uploadLocalFile } from '@/api/client'
import { isReadFileErrorResult } from '@/lib/desktop-fs'
import type { ComposerAttachment } from '@/store/composer'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

import { connectionAuthorityKey, type SubmissionDestination } from './submission-destination'
import { readFileDataUrlForAttach } from './utils'

async function readAttachmentDataUrl(path: string, clip: boolean, label: string): Promise<string> {
  const dataUrl = clip ? await readFileDataUrlForAttach(path) : await window.hermesDesktop?.readFileDataUrl(path)

  if (!dataUrl || isReadFileErrorResult(dataUrl)) {
    throw new Error(`Could not read ${label}`)
  }

  return dataUrl
}

/**
 * The Webapp stored a pasted or dropped image on its backend when it was attached. On the same
 * backend and profile the chat admits that file as it is; reading it back and posting it again
 * would move every byte twice more before the prompt can leave. Only the Webapp keeps this record,
 * and there a primary without a registry id is the serving gateway, which the record names with
 * the local id.
 */
function stagedOnOwner(path: string, connectionId: string | undefined, profile: null | string | undefined) {
  const staged = typeof window === 'undefined' ? undefined : window.hermesDesktop?.getStagedImage?.(path)

  return staged &&
    staged.connectionId === (connectionId ?? LOCAL_CONNECTION_ID) &&
    (staged.profile || null) === (profile || null)
    ? staged
    : undefined
}

interface OwnerTarget {
  assertUnnamedPrimaryUnchanged: () => void
  connectionId: string | undefined
  profile: null | string | undefined
}

async function storeOnOwner(
  attachment: ComposerAttachment,
  path: string,
  label: string,
  clip: boolean,
  { assertUnnamedPrimaryUnchanged, connectionId, profile }: OwnerTarget
): Promise<{ path: string; mime_type: string }> {
  const route = clip ? '/api/chat/media-upload' : '/api/chat/image-upload'
  const inHand = !clip && attachment.previewUrl?.includes(';base64,') ? attachment.previewUrl : null

  // Main streams a file on this machine itself; only bytes already here, a browser tab's file and an
  // older shell take the data-URL path below.
  const stored = inHand
    ? null
    : await uploadLocalFile<{ path: string; mime_type: string }>({
        connectionId,
        filename: label,
        filePath: path,
        path: route,
        profile
      })

  if (stored) {
    return stored
  }

  const dataUrl = inHand ?? (await readAttachmentDataUrl(path, clip, label))

  assertUnnamedPrimaryUnchanged()

  return hermesApi<{ path: string; mime_type: string }>({
    method: 'POST',
    path: route,
    connectionId,
    profile,
    body: { data_url: dataUrl, filename: label }
  })
}

/**
 * Upload an image attachment over HTTP for a server-owned composer queue.
 * Pin HTTP to the same owner before the native byte read yields. Images are
 * immutable admission payloads, never legacy agent.pending_images.
 */
export async function uploadServerOwnedImage(
  attachment: ComposerAttachment,
  destination: SubmissionDestination,
  path: string,
  label: string,
  sessionId: string,
  // Audio/video clips stage through /api/chat/media-upload (64 MiB), read by the attach reader.
  clip = false,
  /** The runtime being staged for (its stored binding is what proves the owner
   *  when only an event named the route). */
  runtimeId?: null | string
): Promise<ComposerAttachment> {
  // The HTTP route cannot infer an owner from a routed socket: resolve the
  // chat's owner first and refuse an unresolved SSH/remote one rather than
  // falling back to this machine's local pool (HADESK-1362). The runtime id
  // lets the same event-owner hint text submissions use pin this upload.
  const owner = (await destination.assertResolved(clip ? 'media.attach' : 'image.attach', runtimeId)) ?? destination.owner
  const ownerObj = typeof owner === 'object' && owner ? owner : null
  const rawConnectionId = ownerObj ? ownerObj.connectionId : destination.source.connectionId
  const mode = ownerObj?.mode ?? destination.connectionMode
  const connectionId = rawConnectionId || (mode === 'remote' ? undefined : 'local')

  // Unnamed remote primaries have no registry connectionId to pin on hermesApi;
  // validate against the submission-start authority before reading bytes and
  // before POSTing so a primary switch mid-submission never sends an image to a
  // different backend.
  const assertUnnamedPrimaryUnchanged = () => {
    if (connectionId === undefined && connectionAuthorityKey($connection.get()) !== destination.connectionAuthority) {
      throw new Error('Submission destination changed; retry from the original session')
    }
  }

  assertUnnamedPrimaryUnchanged()

  const profile =
    typeof owner === 'object' && owner ? owner.targetProfile || owner.profile : owner || destination.source.profile || $activeGatewayProfile.get()

  const staged = clip ? undefined : stagedOnOwner(path, connectionId, profile)

  if (staged) {
    return { ...attachment, mime: staged.mime, attachedSessionId: sessionId, uploadState: undefined }
  }

  const result = await storeOnOwner(attachment, path, label, clip, { assertUnnamedPrimaryUnchanged, connectionId, profile })

  return {
    ...attachment,
    path: result.path,
    mime: result.mime_type,
    attachedSessionId: sessionId,
    uploadState: undefined
  }
}

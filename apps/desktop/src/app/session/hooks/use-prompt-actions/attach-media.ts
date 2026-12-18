import type { AttachedMediaResult } from '@hermes/shared'

import { pathLabel } from '@/lib/chat-runtime'
import { gatewayRefusalDetail, isMissingRpcMethod } from '@/lib/gateway-rpc'
import type { ComposerAttachment } from '@/store/composer'
import { serverOwnsComposerQueue } from '@/store/composer-queue'

import type { SubmissionDestination } from './submission-destination'
import { uploadServerOwnedImage } from './upload-server-image'
import {
  friendlyRemoteAttachError,
  type GatewayRequest,
  isLocalFilePathReadFallbackError,
  readFileDataUrlForAttach,
  withSessionNotFoundResume
} from './utils'

/** The bytes of a clip read on this machine, for a gateway that cannot read its path. */
export interface MediaBytes {
  contentBase64: string
  filename: string
}

/** Read a clip's bytes for `media.attach_bytes` ONCE, outside any session-recovery retry. */
export async function readMediaBytes(path: string, label: string): Promise<MediaBytes> {
  let dataUrl: null | string

  try {
    dataUrl = await readFileDataUrlForAttach(path)
  } catch (err) {
    throw friendlyRemoteAttachError(err, label)
  }

  const comma = dataUrl?.indexOf(',') ?? -1

  if (!dataUrl || comma < 0) {
    throw new Error(`Could not read ${label}`)
  }

  return { contentBase64: dataUrl.slice(comma + 1), filename: label || pathLabel(path) }
}

/**
 * Queue one audio/video chip onto the live session: `media.attach` with the path the gateway can
 * read, or `media.attach_bytes` with bytes read here (remote gateway, split filesystem). A refusal
 * (`attached: false`) throws its own message, so the composer reports it and keeps the chip.
 */
export async function attachMediaForSession(
  attachment: ComposerAttachment,
  liveSessionId: string,
  requestGateway: GatewayRequest,
  bytes: MediaBytes | null
): Promise<ComposerAttachment> {
  const path = attachment.path ?? ''
  const label = attachment.label || pathLabel(path)

  const result = bytes
    ? await requestGateway<AttachedMediaResult>('media.attach_bytes', {
        content_base64: bytes.contentBase64,
        filename: bytes.filename,
        session_id: liveSessionId
      })
    : await requestGateway<AttachedMediaResult>('media.attach', { path, session_id: liveSessionId })

  if (!result?.attached) {
    throw new Error(result?.message || `Could not attach ${label}`)
  }

  return {
    ...attachment,
    attachedSessionId: liveSessionId,
    path: result.path || path,
    uploadState: undefined
  }
}

/**
 * `uploadComposerAttachment` for an audio/video chip: bytes are read once, outside the retry, and
 * only the session-scoped RPC replays when a stale runtime id recovers onto a fresh one.
 */
export async function uploadComposerMedia(
  attachment: ComposerAttachment,
  opts: {
    destination: SubmissionDestination
    label: string
    onRecovered?: (sessionId: string) => void
    onSessionRecovered?: (sessionId: string) => void
    path: string
    requestGateway: GatewayRequest
    sessionId: string
    storedSessionId?: null | string
    uploadBytes: boolean
  }
): Promise<ComposerAttachment> {
  const { label, path, requestGateway, sessionId } = opts

  const stagedMime = window.hermesDesktop?.getStagedMediaMime?.(path)

  if (stagedMime && serverOwnsComposerQueue(opts.storedSessionId ?? sessionId)) {
    // The Webapp staged this clip on the server already (up to 64 MiB): admit it as it is.
    return { ...attachment, attachedSessionId: sessionId, mime: stagedMime, uploadState: undefined }
  }

  if (serverOwnsComposerQueue(opts.storedSessionId ?? sessionId)) {
    // A server-owned queue admits clips as immutable prompt `attachments`, like images. A gateway
    // that reads this path itself copies it into its staging (`media.stage`, no byte cap); the
    // HTTP upload (64 MiB, bytes through the renderer) is for one that cannot.
    if (!opts.uploadBytes && path) {
      const staged = await stageServerOwnedMediaByPath(attachment, { ...opts, label, path, requestGateway, sessionId })

      if (staged) {
        return staged
      }
    }

    return await uploadServerOwnedImage(attachment, opts.destination, path, label, sessionId, true)
  }

  const bytes = opts.uploadBytes ? await readMediaBytes(path, label) : null

  const { result, sessionId: usedSessionId } = await withSessionNotFoundResume(
    sessionId,
    opts.storedSessionId,
    liveSessionId => attachMediaForSession(attachment, liveSessionId, requestGateway, bytes),
    { onRecovered: opts.onRecovered, requestGateway }
  )

  if (usedSessionId !== sessionId) {
    opts.onSessionRecovered?.(usedSessionId)
  }

  return result
}

/**
 * Stage a clip the local gateway can read by its host path: it lands in the owner's image staging,
 * the one directory prompt `attachments` admission accepts. Null when the gateway cannot read the
 * path (macOS TCC on ~/Desktop) or predates `media.stage`: the caller uploads the bytes instead.
 */
async function stageServerOwnedMediaByPath(
  attachment: ComposerAttachment,
  opts: {
    label: string
    onRecovered?: (sessionId: string) => void
    onSessionRecovered?: (sessionId: string) => void
    path: string
    requestGateway: GatewayRequest
    sessionId: string
    storedSessionId?: null | string
  }
): Promise<ComposerAttachment | null> {
  const { label, path, requestGateway, sessionId } = opts

  try {
    const { result, sessionId: usedSessionId } = await withSessionNotFoundResume(
      sessionId,
      opts.storedSessionId,
      liveSessionId => requestGateway<AttachedMediaResult>('media.stage', { path, session_id: liveSessionId }),
      { onRecovered: opts.onRecovered, requestGateway }
    )

    if (!result?.attached || !result.path || !result.mime) {
      throw new Error(result?.message || `Could not attach ${label}`)
    }

    if (usedSessionId !== sessionId) {
      opts.onSessionRecovered?.(usedSessionId)
    }

    return {
      ...attachment,
      attachedSessionId: usedSessionId,
      mime: result.mime,
      path: result.path,
      uploadState: undefined
    }
  } catch (err) {
    if (isMissingRpcMethod(err) || isLocalFilePathReadFallbackError(err)) {
      return null
    }

    // A bare refusal code ("invalid_params") hides the reason, e.g. a clip over
    // gateway.max_inbound_media_bytes: show the gateway's detail when it gives one.
    const detail = gatewayRefusalDetail(err)

    throw detail ? new Error(`Could not attach ${label}: ${detail}`) : err
  }
}

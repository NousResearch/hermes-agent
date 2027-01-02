import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { createContext, type CSSProperties, use, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { isUserDeviceFile, userDevicePath } from '@/lib/local-file'
import {
  gatewayImageProxyDataUrl,
  getMediaImageDimensions,
  isInlineMediaSrc,
  isKnownBrokenMediaImage,
  type MediaImageDimensions,
  mediaImageKey,
  rememberMediaImageDimensions,
  rememberMediaImageFailure,
  resolveMediaDisplaySrc
} from '@/lib/media'
import { isWebKitEngine } from '@/lib/platform'
import { $connection } from '@/store/session'

import { useTranscriptOrigin } from './use-local-file'

// Only committed reservations cross a renderer-id replacement. The incoming
// image reads the outgoing frame during render, before layout cleanup removes it.
// History may regroup the turn around a tool call, so the list owns the frames
// and each bubble supplies its own ledger key, independent of its renderer id.
export type ImageFrames = Map<string, { style: CSSProperties; users: number }>
export const ImageFramesContext = createContext<ImageFrames | null>(null)
export const ImageBubbleContext = createContext<string | null>(null)

/** The frame of a picture whose size is known: nothing empty inside it. */
function measuredFrame({ height, width }: MediaImageDimensions): CSSProperties {
  return imageFrame(width / height, `, ${width}px`)
}

function imageFrame(ratio: number, cap = ''): CSSProperties {
  return {
    aspectRatio: ratio,
    width: `min(calc(var(--image-preview-height) * ${ratio}), var(--image-preview-max-width), 100%${cap})`
  }
}

/** Whether a picture's frame can change height without moving text on screen.
 * Below the transcript's visible part it always can. Above it, the browser keeps
 * the reader's place: by clamping at the very bottom, or by scroll anchoring,
 * which styles.css turns on for a reader who scrolled up and WebKit lacks. */
function canReshapeUnseen(image: HTMLImageElement): boolean {
  const frame = image.closest('[data-slot="aui_markdown-image"]')?.getBoundingClientRect()
  const viewport = image.closest<HTMLElement>('[data-slot="aui_thread-viewport"]')

  if (!frame?.height || !viewport) {
    return false
  }

  const box = viewport.getBoundingClientRect()

  if (frame.bottom >= box.top) {
    return frame.top > box.bottom
  }

  const fromBottom = viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop

  return fromBottom <= 1 || (viewport.dataset.following === 'false' && !isWebKitEngine())
}

/** Keep a frame for one source/owner for its mounted lifetime. Hints are not
 * intrinsic dimensions: a cold image is contained in that frame, not allowed
 * to resize it at decode while it is on screen. The next mount, or a decode
 * nobody sees, can use the measured dimensions.
 *
 * `preservePendingFrame` is for a caller whose content is all absolutely
 * positioned (a generated image): it always gets a frame, since without one a
 * successful retry renders into a zero-height box, and it keeps the frame
 * shown while its tool was pending. */
export function useMediaImage(
  path: string,
  fallbackRatio: number,
  intrinsic?: MediaImageDimensions,
  { preservePendingFrame = false }: { preservePendingFrame?: boolean } = {}
) {
  const connection = useStore($connection)
  const scope = useComposerScope()
  const origin = useTranscriptOrigin()
  const { $runtimeId, $storedId } = useSessionView()
  const storedId = useStore($storedId)
  const runtimeId = useStore($runtimeId)
  const sessionId = storedId || runtimeId || undefined
  const connectionId = scope.connectionId || connection?.connectionId
  const profile = scope.profile ?? connection?.profile

  const owner = useMemo(
    () => (scope.connectionId || scope.profile ? { connectionId, profile } : undefined),
    [scope.connectionId, scope.profile, connectionId, profile]
  )

  const key = mediaImageKey(path, connection, owner, sessionId)
  const ownerKey = mediaImageKey('', connection, owner, sessionId)

  const frames = use(ImageFramesContext)
  const bubble = use(ImageBubbleContext)
  const reservations = preservePendingFrame || intrinsic || !bubble ? null : frames
  const frameKey = reservations ? JSON.stringify([bubble, key]) : ''
  const initialState = () => {
    const dimensions = intrinsic ?? getMediaImageDimensions(key)
    return {
      key,
      ownerKey,
      path,
      fallbackRatio,
      // A source that just failed gets no frame: it would only collapse again.
      frameStyle:
        !dimensions && !preservePendingFrame && isKnownBrokenMediaImage(key)
          ? undefined
          : (reservations?.get(frameKey)?.style ??
            (dimensions ? measuredFrame(dimensions) : imageFrame(fallbackRatio))),
      src: path && isInlineMediaSrc(path) ? path : '',
      loaded: false,
      failed: false
    }
  }

  const [state, setState] = useState(initialState)

  useLayoutEffect(() => {
    const frameStyle = state.frameStyle

    if (!reservations || !frameStyle || state.failed) {
      return
    }

    // A repeated URL shares one frame until the last copy leaves the bubble.
    const frame = reservations.get(frameKey) ?? { style: frameStyle, users: 0 }
    frame.users += 1
    reservations.set(frameKey, frame)
    return () => {
      frame.users -= 1
      if (frame.users === 0) {
        reservations.delete(frameKey)
      }
    }
  }, [reservations, frameKey, state.frameStyle, state.failed])

  // Source changes must not paint the previous image/geometry even for one
  // commit. React retries this component before committing its children.
  // With no source yet, nothing is painted, so a hint arriving late reshapes.
  if (state.key !== key || (!path && state.fallbackRatio !== fallbackRatio)) {
    const next = initialState()
    // A generated result fills the frame already visible while its tool was
    // pending. Media state still resets; geometry is never inherited across
    // owners or between two non-empty sources.
    const inheritsPendingFrame = preservePendingFrame && state.ownerKey === ownerKey && !state.path && Boolean(path)

    setState(inheritsPendingFrame ? { ...next, frameStyle: state.frameStyle } : next)
  }

  // One proxy retry per inline https source (#74564): when the direct load
  // fails (client blocked from the image CDN), ask the gateway — which
  // generated the image and can reach the CDN — to fetch the bytes through
  // its authenticated /api/media/proxy. Latched so a failing proxy data URL
  // (itself a data: src, which cannot fail with onError again) and a remount
  // never loop: the failed direct load is remembered via the broken-key
  // mechanism instead.
  const proxyRetriedRef = useRef(false)

  const retryThroughGatewayProxy = () => {
    if (proxyRetriedRef.current || !path || !isInlineMediaSrc(path) || !/^https?:/i.test(path)) {
      return
    }

    proxyRetriedRef.current = true

    void gatewayImageProxyDataUrl(path, owner).then(dataUrl => {
      if (dataUrl) {
        setState(current =>
          current.key === key && current.failed && !current.loaded
            ? { ...current, src: dataUrl, failed: false }
            : current
        )
      }
    })
  }

  useEffect(() => {
    let cancelled = false

    if (path && !isInlineMediaSrc(path)) {
      const read = isUserDeviceFile(path, origin)
        ? userDevicePath(path, origin).then(here =>
            here
              ? resolveMediaDisplaySrc(here, { connectionId: LOCAL_CONNECTION_ID })
              : resolveMediaDisplaySrc(path, owner, sessionId)
          )
        : resolveMediaDisplaySrc(path, owner, sessionId)

      void read.then(
        src => {
          if (!cancelled) {
            if (!src) {
              rememberMediaImageFailure(key)
            }

            setState(current => (current.key === key ? { ...current, src, failed: !src } : current))
          }
        },
        () => {
          if (!cancelled) {
            rememberMediaImageFailure(key)
            setState(current => (current.key === key ? { ...current, failed: true } : current))
          }
        }
      )
    }

    return () => {
      cancelled = true
    }
  }, [key, origin, path, owner, sessionId])

  const onLoad = (image: HTMLImageElement) => {
    rememberMediaImageDimensions(key, image.naturalWidth, image.naturalHeight)
    const measured = getMediaImageDimensions(key)
    const reshape = measured && !intrinsic && !preservePendingFrame && canReshapeUnseen(image)
    const frameStyle = reshape ? measuredFrame(measured) : undefined

    setState(current => ({ ...current, loaded: true, ...(frameStyle && current.frameStyle ? { frameStyle } : {}) }))
  }

  const onError = () => {
    rememberMediaImageFailure(key)
    setState(current => ({ ...current, failed: true, loaded: false }))
    retryThroughGatewayProxy()
  }

  return {
    ...state,
    onLoad,
    onError
  }
}

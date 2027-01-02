'use client'

import { useStore } from '@nanostores/react'
import { type FC, useEffect, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { DiffusionCanvas } from '@/components/chat/image-generation-placeholder'
import { ImageActionButton, ImageLightbox, ShowImageInFolder } from '@/components/chat/zoomable-image'
import { useImageDownload } from '@/hooks/use-image-download'
import { useMediaImage } from '@/hooks/use-media-image'
import { useI18n } from '@/i18n'
import { generatedImageDimensionsFromResult, generatedImageFromResult } from '@/lib/generated-images'
import {
  downloadGatewayMediaFile,
  type GatewayFileOrigin,
  isFileMediaPath,
  isInlineMediaSrc,
  isRemoteGateway,
  mediaExternalUrl,
  mediaName
} from '@/lib/media'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { profileScopeForSessionOwner } from '@/store/session-request-router'

// Backstop only: the canvas normally retires on its fade's `transitionend`, which
// never fires when the image lands in a hidden window. Longer than the 500ms fade.
const CANVAS_RETIRE_FALLBACK_MS = 1000

// A hint is only a placeholder shape, not a promise about the delivered image.
const ASPECT_HINTS: Record<string, number> = {
  landscape: 16 / 9,
  square: 1,
  portrait: 9 / 16
}

function hintedRatio(aspectRatio?: string): number {
  return (
    ASPECT_HINTS[
      String(aspectRatio ?? '')
        .toLowerCase()
        .trim()
    ] ?? ASPECT_HINTS.landscape
  )
}

/** A relative path names a file in the producing session's working directory, on its profile. The
 *  gateway resolves it there only for a save that names that session, and in its own cwd otherwise.
 *  A chat not stored yet names its live runtime session, as the chat's other file opens do. */
async function sessionFileOrigin(storedSessionId: null | string, runtimeId: null | string): Promise<GatewayFileOrigin> {
  if (!storedSessionId) {
    if (runtimeId) {
      return { sessionId: runtimeId }
    }

    throw new Error('No session to resolve a relative image path in')
  }

  const scope = profileScopeForSessionOwner(await resolveSessionOwner(storedSessionId))

  return {
    sessionId: storedSessionId,
    ...(typeof scope === 'string' ? { profile: scope } : scope ? { owner: scope } : {})
  }
}

export const GeneratedImage: FC<{ aspectRatio?: string; result?: unknown }> = ({ aspectRatio, result }) => {
  const { t } = useI18n()
  const copy = t.desktop
  const image = result === undefined ? null : generatedImageFromResult(result)
  const pending = result === undefined

  const media = useMediaImage(image ?? '', hintedRatio(aspectRatio), generatedImageDimensionsFromResult(result), {
    preservePendingFrame: true
  })

  const { src, loaded, failed } = media
  const [canvasGone, setCanvasGone] = useState<string | null>(null)
  const [lightboxOpen, setLightboxOpen] = useState<string | null>(null)

  useEffect(() => {
    if (!loaded) {
      return
    }

    const timer = setTimeout(() => setCanvasGone(media.key), CANVAS_RETIRE_FALLBACK_MS)

    return () => clearTimeout(timer)
  }, [loaded, media.key])

  const { download, saving } = useImageDownload(src)
  const view = useSessionView()
  const storedSessionId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)

  // Completed but no usable image (generation failed): the agent's prose carries
  // the explanation, so render nothing here.
  if (!pending && !image) {
    return null
  }

  // Nothing will fill the frame, so collapse to the link line.
  if (failed && image) {
    return (
      <a
        className="mt-2 ref inline-block wrap-anywhere"
        href="#"
        onClick={event => {
          event.preventDefault()

          // A gateway file saves through the host bridge, like every other
          // remote media open: its URL form carries the connection token,
          // which must never land in a browser's history. A relative path
          // saves through it too, from the chat's own working directory,
          // which only a save naming that session resolves it in. A data:
          // image carries its own bytes and saves them, as its download button does.
          if (/^data:/i.test(image)) {
            void download()
          } else if (isRemoteGateway() && isFileMediaPath(image)) {
            void downloadGatewayMediaFile(image).catch(error => notifyError(error, copy.imageDownloadFailed, { durationMs: 0 }))
          } else if (isRemoteGateway() && !isInlineMediaSrc(image)) {
            void sessionFileOrigin(storedSessionId, runtimeId)
              .then(origin => downloadGatewayMediaFile(image, origin))
              .catch(error => notifyError(error, copy.imageDownloadFailed, { durationMs: 0 }))
          } else {
            void window.hermesDesktop?.openExternal(mediaExternalUrl(image))
          }
        }}
      >
        {copy.openImage}: {mediaName(image)}
      </a>
    )
  }

  return (
    <>
      <span
        aria-label={pending ? t.assistant.tool.renderingImage : undefined}
        aria-live={pending ? 'polite' : undefined}
        className="group/image relative block max-w-full overflow-hidden rounded-2xl"
        data-slot="aui_generated-image"
        role={pending ? 'status' : undefined}
        style={media.frameStyle}
      >
        {canvasGone !== media.key && (
          <div
            className={cn('absolute inset-0 transition-opacity duration-500 ease-out', loaded && 'opacity-0')}
            onTransitionEnd={() => loaded && setCanvasGone(media.key)}
          >
            <DiffusionCanvas />
          </div>
        )}
        {src && (
          <button
            aria-label={copy.openImage}
            className="absolute inset-0 block size-full cursor-zoom-in"
            onClick={() => setLightboxOpen(media.key)}
            type="button"
          >
            <img
              alt="Generated image"
              className={cn(
                'absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-500 ease-out',
                loaded && 'opacity-100'
              )}
              draggable={false}
              onError={media.onError}
              onLoad={event => media.onLoad(event.currentTarget)}
              src={src}
            />
          </button>
        )}
        {loaded && src && (
          <ImageActionButton className="group-hover/image:opacity-100" copy={copy} onClick={download} saving={saving} />
        )}
        {loaded && image && <ShowImageInFolder className="group-hover/image:opacity-100" path={image} />}
      </span>
      {src && (
        <ImageLightbox
          alt="Generated image"
          copy={copy}
          filePath={image ?? undefined}
          onClick={download}
          onOpenChange={open => setLightboxOpen(open ? media.key : null)}
          open={lightboxOpen === media.key}
          saving={saving}
          src={src}
        />
      )}
    </>
  )
}

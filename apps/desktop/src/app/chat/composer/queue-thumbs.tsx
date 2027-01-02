import { useEffect, useState } from 'react'

import { readDesktopFileDataUrl, readDesktopFileDataUrlLocalFirst } from '@/lib/desktop-fs'
import { downscaleDataUrlForPreview, FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import type { ComposerAttachment } from '@/store/composer'

const MAX_QUEUE_THUMBS = 4

interface QueuedThumbProps {
  attachment: ComposerAttachment
  /** The chat whose machine holds the file, once it was sent there; else the file is still here. */
  sentTo?: string
}

/** One queued picture, from its own thumbnail or the saved file. An unreadable one shows nothing:
 *  the card's attachment count still names it. */
function QueuedThumb({ attachment, sentTo }: QueuedThumbProps) {
  const { label, path, thumbnailUrl } = attachment
  const inline = thumbnailUrl?.startsWith('data:') ? thumbnailUrl : undefined
  const [read, setRead] = useState<string>()

  useEffect(() => {
    if (inline || !path) {
      return
    }

    let alive = true

    void (sentTo ? readDesktopFileDataUrl(path, { sessionId: sentTo }) : readDesktopFileDataUrlLocalFirst(path))
      .then(url => downscaleDataUrlForPreview(url))
      .then(thumb => alive && thumb !== FALLBACK_PLACEHOLDER && setRead(thumb))
      .catch(() => undefined)

    return () => {
      alive = false
    }
  }, [inline, path, sentTo])

  const src = inline ?? read

  return src ? (
    <img
      alt={label}
      className="size-5 rounded-sm border border-border/55 object-cover"
      draggable={false}
      src={src}
    />
  ) : null
}

export function QueuedThumbs({ attachments, sentTo }: { attachments: ComposerAttachment[]; sentTo?: string }) {
  const images = attachments.filter(({ kind }) => kind === 'image').slice(0, MAX_QUEUE_THUMBS)

  return images.length > 0 ? (
    <span className="flex items-center gap-1 empty:hidden" data-slot="queue-thumbs">
      {images.map(image => (
        <QueuedThumb attachment={image} key={image.occurrenceId ?? image.id} sentTo={sentTo} />
      ))}
    </span>
  ) : null
}

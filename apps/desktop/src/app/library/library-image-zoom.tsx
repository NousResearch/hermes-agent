import { type CSSProperties, useCallback, useState } from 'react'

import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'

import { useLibraryCopy } from './library-copy'

const ZOOM_STEPS = [0.5, 0.75, 1, 1.5, 2, 3]

/** The stage's zoom: null fits the image, a number is its width against the stage's. */
export function useImageZoom() {
  const [zoom, setZoom] = useState<null | number>(null)
  const current = zoom ?? 1
  const fit = useCallback(() => setZoom(null), [])

  return {
    fit,
    style: (zoom === null ? undefined : { width: `${zoom * 100}%`, maxWidth: 'none', maxHeight: 'none' }) satisfies
      | CSSProperties
      | undefined,
    zoom,
    zoomIn: () => setZoom(ZOOM_STEPS.find(step => step > current) ?? current),
    zoomOut: () => setZoom(ZOOM_STEPS.findLast(step => step < current) ?? current)
  }
}

export type ImageZoom = ReturnType<typeof useImageZoom>

export function ZoomBar({ fit, zoom, zoomIn, zoomOut }: ImageZoom) {
  const copy = useLibraryCopy()

  return (
    <div className="library-zoom">
      <Button aria-label={copy.zoomOut} onClick={zoomOut} size="icon-sm" variant="ghost">
        <PixelIcon name="zoom-out" />
      </Button>
      <Button aria-pressed={zoom === null} onClick={fit} size="sm" variant="ghost">
        {zoom === null ? copy.fit : `${Math.round(zoom * 100)}%`}
      </Button>
      <Button aria-label={copy.zoomIn} onClick={zoomIn} size="icon-sm" variant="ghost">
        <PixelIcon name="zoom-in" />
      </Button>
    </div>
  )
}

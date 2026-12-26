import { useLayoutEffect, useMemo, useRef, useState } from 'react'

import { useThemeEpoch } from '@/hooks/use-theme-epoch'
import { svgImageSrc } from '@/lib/svg-image'

/** Model-written SVG as an <img>: no script runs, no outside URL loads, and its
 *  <style>/ids cannot reach the app (see svgImageSrc). It takes the surrounding
 *  text colour and font as defaults, re-read on every theme repaint. */
export function SvgImage({ alt, className, svg }: { alt: string; className?: string; svg: string }) {
  const ref = useRef<HTMLImageElement>(null)
  const themeEpoch = useThemeEpoch()
  const [inherited, setInherited] = useState<{ color: string; fontFamily: string }>()
  const src = useMemo(() => svgImageSrc(svg, inherited), [inherited, svg])
  const hasImage = src !== null

  // Before paint, so the image never shows in the wrong colour first.
  useLayoutEffect(() => {
    if (ref.current) {
      const { color, fontFamily } = getComputedStyle(ref.current)

      setInherited({ color, fontFamily })
    }
  }, [hasImage, themeEpoch])

  return hasImage ? <img alt={alt} className={className} ref={ref} src={inherited && src} /> : null
}

'use client'

import { useMemo } from 'react'

import { SvgImage } from '@/components/ui/svg-image'
import { svgAltText } from '@/lib/svg-image'

import type { RichFenceProps } from './types'

// Renders a ```svg fence as an image. Left-aligned, capped on both axes so a
// large intrinsic SVG scales down (preserving ratio) instead of filling the
// column or centering. `!` beats the 26px margin the chat prose gives an <img>.
export default function SvgRenderer({ code }: RichFenceProps) {
  const alt = useMemo(() => svgAltText(code), [code])

  return <SvgImage alt={alt} className="my-2! block h-auto max-h-[33dvh] w-auto max-w-full" svg={code} />
}

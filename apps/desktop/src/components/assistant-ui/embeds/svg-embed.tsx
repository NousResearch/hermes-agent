'use client'

import { SvgImage } from '@/components/ui/svg-image'

import type { RichFenceProps } from './types'

// Renders a ```svg fence as an image. Left-aligned, capped on both axes so a
// large intrinsic SVG scales down (preserving ratio) instead of filling the
// column or centering.
export default function SvgRenderer({ code }: RichFenceProps) {
  return <SvgImage alt="" className="my-2 block h-auto max-h-[33dvh] w-auto max-w-full" svg={code} />
}

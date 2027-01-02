import './notice-pill.css'

import type { ReactNode } from 'react'

import type { FreeTierNoticeTone } from '@/store/free-tier-notices'

/**
 * One free-tier status pill (Figma 660:4963: 674:1653, 674:1667, 674:1674, 666:1626). Mixed case at
 * the 12/16 semibold step inside its 6px corners; the tone pairs are color.css's --msg-chip-* roles,
 * which status-label.test.tsx's sibling guard proves at ≥ 4.5:1 in dark and light. A Classic shell,
 * where those roles are not defined, falls back to its own soft fill and primary ink.
 */
export function FreeTierNoticePill({ children, tone }: { children: ReactNode; tone: FreeTierNoticeTone }) {
  return (
    <span className="free-tier-notice-pill" data-tone={tone}>
      {children}
    </span>
  )
}

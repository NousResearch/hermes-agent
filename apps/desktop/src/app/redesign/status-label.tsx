import './status-label.css'

import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

/** The four semantic states a status label can show. */
export type StatusLabelTone = 'ok' | 'error' | 'warn' | 'neutral'

/** One uppercase status pill (CONNECTED, FAILED, WAITING, OFF), the only status label the redesign
 *  draws: one weight, one size, and token pairs proven at ≥ 4.5:1 in both modes. */
export function StatusLabel({
  children,
  className,
  tone = 'neutral'
}: {
  children: ReactNode
  className?: string
  tone?: StatusLabelTone
}) {
  return (
    <span className={cn('status-label', className)} data-tone={tone}>
      {children}
    </span>
  )
}

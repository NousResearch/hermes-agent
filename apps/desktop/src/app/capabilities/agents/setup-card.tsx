import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Check, Clock, Gateway, Link, Plug, SlidersHorizontal } from '@/lib/icons'

import type { AppPackDependency } from './app-pack-dependencies'

const TYPES = { connector: Link, plugin: Plug, mcp: Gateway, env: SlidersHorizontal, routine: Clock } as const

interface SetupCardProps {
  type: AppPackDependency['kind'] | 'routine'
  /** An approved logo, in place of the type's icon. */
  logo?: ReactNode
  title: ReactNode
  /** What stands at the end of the title line: a status chip or a switch. */
  end?: ReactNode
  children?: ReactNode
}

/** One thing to set up, or one routine, of an added copy. */
export function SetupCard({ type, logo, title, end, children }: SetupCardProps) {
  const Icon = TYPES[type]
  return (
    <li className="market-card market-setup-card">
      <span aria-hidden className="market-setup-type">
        {logo ?? <Icon />}
      </span>
      <div>
        <div className="market-setup-title">
          <strong>{title}</strong>
          {end}
        </div>
        {children}
      </div>
    </li>
  )
}

interface StatusChipProps {
  tone?: 'muted' | 'success' | 'destructive'
  children: ReactNode
}

export function StatusChip({ tone = 'muted', children }: StatusChipProps) {
  return (
    <Badge variant={tone}>
      {tone === 'success' && <Check aria-hidden />}
      {children}
    </Badge>
  )
}

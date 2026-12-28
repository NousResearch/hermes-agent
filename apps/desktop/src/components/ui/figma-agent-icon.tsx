import { cn } from '@/lib/utils'

import { AgentOrb } from './agent-orb'

interface FigmaAgentIconProps {
  color?: string | null
  className?: string
  /** Optional agent/profile name so the orb resolves its artwork, invert flag, and mask color. */
  profile?: string | null
  /** Edge in px for an orb off the 20px default. */
  size?: number
  variant?: 'solid' | 'subtle' | 'outline'
}

/** Redesign agent mark: circular cyanotype artwork orb for agent identities; line robot glyph for outline menu icons. */
export function FigmaAgentIcon({ color, className, profile, size, variant = 'solid' }: FigmaAgentIconProps) {
  if (variant === 'outline') {
    const tileColor = color || 'var(--portal-surface-brand)'

    return (
      <span
        aria-hidden
        className={cn(
          'inline-flex size-5 shrink-0 overflow-hidden rounded-(--portal-radius-control,0.125rem)',
          className
        )}
        style={{
          backgroundColor: `color-mix(in srgb, ${tileColor} 12%, transparent)`,
          ...(size
            ? { borderRadius: size > 32 ? 'var(--portal-radius-surface)' : undefined, height: size, width: size }
            : {})
        }}
      >
        <svg
          aria-hidden
          className="m-auto size-[45%]"
          fill="none"
          stroke="currentColor"
          strokeLinecap="round"
          strokeWidth="2"
          viewBox="0 0 24 24"
        >
          <rect height="15" rx="3.5" width="17" x="3.5" y="7" />
          <path d="M12 3v4" />
        </svg>
      </span>
    )
  }

  return <AgentOrb className={cn('size-5', className)} color={color} profile={profile} size={size} />
}

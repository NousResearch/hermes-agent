import type { ReactNode } from 'react'

import { usePortalShell } from '@/store/shell-variant'

import { AgentOrb } from './agent-orb'

interface AgentMarkProps {
  /** What classic draws for this agent (a plugin's own avatar). */
  fallback: ReactNode
  profile: string
  size?: number
  /** Optional synced color override (e.g. BotMeta.color). */
  color?: null | string
  /** Optional synced custom photo URL (e.g. uploaded/generated Bot avatar). */
  image?: null | string
  /** Optional synced orb shape token (`orb:<index>` / `orb:<index>:inv`). */
  shape?: null | string
  /** Optional owning connection: its appearance record wins over the bare (legacy) one. */
  connectionId?: null | string
  /** Data attributes for the tile alone, when the fallback carries its own (a plugin's row marker). */
  tileAttributes?: Record<`data-${string}`, string>
}

/** An agent wherever it is shown: the redesign draws every agent as its circular cyanotype
 *  artwork orb (or custom uploaded photo), matching the sidebar, Overview, and Bot Mode chat. */
export function AgentMark({
  color,
  connectionId,
  fallback,
  image,
  profile,
  shape,
  size,
  tileAttributes
}: AgentMarkProps) {
  const portal = usePortalShell()

  if (!portal) {
    return fallback
  }

  const orb = (
    <AgentOrb color={color} connectionId={connectionId} image={image} profile={profile} shape={shape} size={size} />
  )

  // A box-less wrapper, so the orb lays out exactly as it does without the attributes.
  return tileAttributes ? (
    <span {...tileAttributes} style={{ display: 'contents' }}>
      {orb}
    </span>
  ) : (
    orb
  )
}

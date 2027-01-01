import { useEffect, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { PORTAL_AGENT_MASKS, portalAgentSwatch } from '@/lib/portal-profile-color'
import { clampAvatarIndex, PORTAL_AVATAR_COUNT } from '@/store/portal-agent-avatar'

import { AgentOrb } from './agent-orb'

const ALL_AVATAR_INDICES = Array.from({ length: PORTAL_AVATAR_COUNT }, (_, i) => i)

export interface AgentOrbPickerProps {
  /** Currently selected artwork index (0..255). */
  index: number
  /** Whether the inverted cyanotype mask (Figma 17032:1384) is enabled. */
  inverted: boolean
  /** Currently resolved mask color (hex/hsl or mask id; null = default). */
  color: null | string
  /** Optional profile name for fallback resolution. */
  profile?: null | string
  /** Disable color changes (e.g. locked default agent if needed). */
  disableColors?: boolean
  /** Show the 256-artwork grid immediately (true in dialogs; can be toggled in inline settings). */
  showGrid?: boolean
  /** Label for the color swatch group (a11y). */
  colorLabel?: string
  /** Label for the artwork grid group (a11y). */
  artworkLabel?: string
  /** Callback when user picks an artwork index (0..255). */
  onIndex: (index: number) => void
  /** Callback when user toggles invert. */
  onInverted: (inverted: boolean) => void
  /** Callback when user picks one of the 8 theme color masks (passes Figma hue hex). */
  onColor: (hue: string) => void
}

/** Shared artwork orb + 8-color mask + invert picker for Agent Settings and Bot Mode dialogs. */
export function AgentOrbPicker({
  artworkLabel = 'Agent artwork',
  color,
  colorLabel = 'Color mask',
  disableColors = false,
  index,
  inverted,
  onColor,
  onIndex,
  onInverted,
  profile,
  showGrid = true
}: AgentOrbPickerProps) {
  const { t } = useI18n()
  const currentMask = portalAgentSwatch(color)
  const clampedIndex = clampAvatarIndex(index)
  const gridRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!showGrid || !gridRef.current) {
      return
    }

    const active = gridRef.current.querySelector<HTMLElement>('[aria-pressed="true"]')

    if (active && typeof active.scrollIntoView === 'function') {
      active.scrollIntoView({ block: 'nearest' })
    }
  }, [showGrid])

  const pickRandom = () => {
    const next = Math.floor(Math.random() * PORTAL_AVATAR_COUNT)
    onIndex(next === clampedIndex ? (next + 1) % PORTAL_AVATAR_COUNT : next)
  }

  return (
    <div className="portal-orb-picker" data-slot="agent-orb-picker">
      <div className="portal-orb-picker-controls">
        <div aria-label={colorLabel} className="portal-orb-mask-row" role="group">
          {PORTAL_AGENT_MASKS.map(mask => (
            <button
              aria-label={mask.label}
              aria-pressed={mask.id === currentMask.id}
              className="portal-orb-mask-btn"
              disabled={disableColors && mask.id !== currentMask.id}
              key={mask.id}
              onClick={() => onColor(mask.hue)}
              style={{ ['--agent-swatch-color' as string]: mask.token }}
              type="button"
            />
          ))}
        </div>

        <div className="portal-orb-picker-actions">
          <Button
            aria-pressed={inverted}
            className="text-sm"
            onClick={() => onInverted(!inverted)}
            size="sm"
            type="button"
            variant={inverted ? 'default' : 'secondary'}
          >
            {t.common.invert}
          </Button>
          <Button
            aria-label={t.common.randomArtwork}
            className="text-sm"
            onClick={pickRandom}
            size="sm"
            type="button"
            variant="secondary"
          >
            <Codicon aria-hidden name="sparkle" />
          </Button>
        </div>
      </div>

      {showGrid ? (
        <div aria-label={artworkLabel} className="portal-orb-grid" ref={gridRef} role="group">
          {ALL_AVATAR_INDICES.map(i => (
            <button
              aria-label={`Avatar ${i + 1}`}
              aria-pressed={i === clampedIndex}
              className="portal-orb-grid-item"
              key={i}
              onClick={() => onIndex(i)}
              type="button"
            >
              <AgentOrb
                className="size-full"
                color={currentMask.hue}
                image={null}
                index={i}
                inverted={inverted}
                profile={profile}
              />
            </button>
          ))}
        </div>
      ) : null}
    </div>
  )
}

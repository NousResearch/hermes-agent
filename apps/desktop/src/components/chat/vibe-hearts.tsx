import { type CSSProperties } from 'react'

import { createParticleEmitter, ParticleField, type ParticleFieldConfig } from '@/components/particles/particle-field'
import { $companionActive, flashCompanionActivity } from '@/store/companion'
import { $companionOverlayActive, forwardCompanionReaction } from '@/store/companion-overlay'
import { $portalShell } from '@/store/shell-variant'
import { $vibeHeartsEnabled } from '@/store/vibe-hearts-enabled'

/**
 * TikTok-style floating hearts — a thin skin over {@link ParticleField} (pixel
 * heart glyph + pink). Placed two ways: rising from the composer when no companion is
 * out, or from the companion when one is. Fired by the core `reaction` event (affection
 * in a user message) via {@link burstVibeHearts}. Gated by Settings → Appearance
 * → Vibe Hearts (`$vibeHeartsEnabled`), on by default.
 */

// Light pink reads on both light and dark chat surfaces.
const HEART_COLORS = ['#ff9ec4'] as const

/** Composer placement: hearts rise the thread height (rise = % of the tall lane). */
export const COMPOSER_HEART_CONFIG: Partial<ParticleFieldConfig> = {
  count: 12,
  size: [6, 13],
  rise: [6.75, 15.75],
  duration: [320, 700]
}

/** Companion placement: a compact puff off the companion. The field box spans feet→head, so
 *  rise ≥100% carries hearts from the feet to ~10-20% above the companion before fading. */
const COMPANION_HEART_CONFIG: Partial<ParticleFieldConfig> = {
  count: 10,
  spawnWindowMs: 450,
  size: [6, 12],
  rise: [98, 118],
  duration: [480, 880],
  swayAmp: [5, 14],
  bank: [6, 14]
}

// Pixel-art heart from @nous-research/ui (14×12), crisp + `currentColor`.
const HEART_GLYPH = (
  <svg fill="none" shapeRendering="crispEdges" viewBox="0 0 14 12" xmlns="http://www.w3.org/2000/svg">
    <path
      d="M13.2 0v5.65714h-1.8857v1.88572H9.42857v1.88571H7.54286v1.88573H5.65714V9.42857H3.77143V7.54286H1.88571V5.65714H0V0h5.65714v1.88571h1.88572V0z"
      fill="currentColor"
    />
  </svg>
)

const emitter = createParticleEmitter()

/** Play hearts in THIS window (whichever HeartField is mounted). The overlay
 *  window calls this directly off the mirrored vibe signal. */
export const playVibeHearts = (count?: number) => emitter.burst(count)

/**
 * Fire a vibe burst (from the core `reaction` event). Routes to where the
 * affection should land:
 *  - companion popped out  → forward to the overlay window + celebrate (mirrored)
 *  - companion in-window   → play here (on the companion) + celebrate
 *  - no companion          → play here (composer)
 */
export const burstVibeHearts = (count?: number) => {
  // The portal redesign dropped vibe hearts: no chat, stream or companion caller fires them there.
  if ($portalShell.get()) {
    return
  }

  if (!$vibeHeartsEnabled.get()) {
    return
  }

  const overlay = $companionOverlayActive.get()

  if (overlay || $companionActive.get()) {
    flashCompanionActivity({ celebrate: true })
  }

  if (overlay) {
    forwardCompanionReaction('vibe')
  } else {
    playVibeHearts(count)
  }
}

export interface HeartFieldProps {
  config?: Partial<ParticleFieldConfig>
  className?: string
  style?: CSSProperties
}

/** Heart-skinned particle field. Caller supplies placement + a config preset. */
export function HeartField({ config, className, style }: HeartFieldProps) {
  return (
    <ParticleField
      className={className}
      colors={HEART_COLORS}
      config={config}
      emitter={emitter}
      glyph={HEART_GLYPH}
      style={style}
    />
  )
}

/**
 * Companion-anchored hearts, feet→~10-20% above. One place owns the geometry so the
 * in-window companion and the popped-out overlay stay identical. `companionW`/`companionH` are the
 * rendered sprite dimensions (frame × scale).
 */
export function CompanionHeartField({ companionW, companionH }: { companionW: number; companionH: number }) {
  return (
    <HeartField
      config={COMPANION_HEART_CONFIG}
      style={{
        bottom: 0,
        height: Math.max(96, companionH),
        left: '50%',
        pointerEvents: 'none',
        position: 'absolute',
        transform: 'translateX(-50%)',
        width: Math.max(90, companionW * 1.5),
        zIndex: 2
      }}
    />
  )
}

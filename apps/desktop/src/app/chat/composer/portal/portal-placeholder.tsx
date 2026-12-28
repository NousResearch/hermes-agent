import { useStore } from '@nanostores/react'
import { memo, useEffect, useMemo, useRef, useState } from 'react'

import { useDelayedLoading } from '@/components/assistant-ui/thread/use-delayed-loading'
import { useI18n } from '@/i18n'
import { en } from '@/i18n/en'
import { $hermesStarting } from '@/store/boot'
import { DEFAULT_AGENT_DISPLAY_NAME } from '@/store/profile'
import { $remoteLaunchActive } from '@/store/remote-launch'
import { $gatewayState } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { useStartingText } from '../hooks/use-starting-text'

/** True when motion is off for this window: the OS preference OR the renderer's own pause switch. */
export function animationsDisabled(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-renderer-animations-paused')) {
    return true
  }

  return typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function useAnimationsDisabled(enabled = true): boolean {
  const [disabled, setDisabled] = useState(animationsDisabled)

  useEffect(() => {
    if (!enabled) {
      return
    }

    const read = () => setDisabled(animationsDisabled())
    read()
    const query = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null

    query?.addEventListener?.('change', read)

    const observer = typeof MutationObserver === 'undefined' ? null : new MutationObserver(read)

    observer?.observe(document.documentElement, {
      attributeFilter: ['data-renderer-animations-paused'],
      attributes: true
    })

    return () => {
      query?.removeEventListener?.('change', read)
      observer?.disconnect()
    }
  }, [enabled])

  return disabled
}

interface CyclingPlaceholderOptions {
  /** A new chat / another session restarts the rotation. */
  scopeKey: string
  /** The composer has been touched: settle on the first line, stop all motion. */
  stopped: boolean
  /** This chat's agent display name, substituted into each starter line. */
  agent: string
}

export interface CyclingPlaceholderState {
  /** The phrase fading out; drawn until its 300ms exit ends. */
  leaving: null | string
  /** The phrase entering word by word. */
  phrase: string
  animated: boolean
}

const HOLD_MS = 9_600
const EXIT_MS = 300
// A gateway already running answers sooner than this, and its launch keeps the starter line.
export const SLOW_START_MS = 1_000

/** One starter line, from the bundled catalog (a renderer) or a language pack that can only carry
 *  text (`{0}`/`{agent}` templates, or a plain line). Anything else is skipped, never thrown on. */
function renderStarter(starter: unknown, name: string): null | string {
  if (typeof starter === 'function') {
    const rendered = starter(name)

    return typeof rendered === 'string' && rendered.trim() ? rendered : null
  }

  if (typeof starter === 'string') {
    const rendered = starter.replaceAll('{agent}', name).replaceAll('{0}', name)

    return rendered.trim() ? rendered : null
  }

  return null
}

/** The starter lines to rotate: the catalog's own when it is a non-empty array, else the bundled
 *  English ones. Entries a pack left as text still render; broken shapes cannot crash the composer. */
function portalStarterLines(configured: unknown, name: string): string[] {
  const rendered = (Array.isArray(configured) ? configured : [])
    .map(starter => renderStarter(starter, name))
    .filter((line): line is string => line !== null)

  if (rendered.length) {
    return rendered
  }

  return en.composer.portalPlaceholders.map(starter => starter(name))
}

/**
 * The composer's resting headline. Three phrases hold 9.6s each; the outgoing line fades as a
 * whole while the incoming one rises word by word (260ms first-word delay, 45ms stagger), so the
 * crossfade never shows an empty composer. Any interaction pins the first phrase forever.
 */
export function useCyclingPlaceholder({
  agent,
  scopeKey,
  stopped
}: CyclingPlaceholderOptions): CyclingPlaceholderState {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const motionDisabled = useAnimationsDisabled(redesign && !stopped)
  const name = agent.trim() || DEFAULT_AGENT_DISPLAY_NAME
  const configuredPlaceholders = t.composer.portalPlaceholders as unknown
  const phrases = useMemo(() => portalStarterLines(configuredPlaceholders, name), [configuredPlaceholders, name])
  const [index, setIndex] = useState(0)
  const [leaving, setLeaving] = useState<null | string>(null)
  // Enter animations belong to an actual cycle, never the first static paint.
  const [cycled, setCycled] = useState(false)
  const indexRef = useRef(0)
  const exitTimer = useRef<number | undefined>(undefined)

  // A fresh draft starts at the first line again; another agent's chat re-rolls with its own name.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (waveform smoothing / rotation cursor / metric edge)
  useEffect(() => {
    indexRef.current = 0
    setIndex(0)
    setLeaving(null)
    setCycled(false)
  }, [name, scopeKey])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (waveform smoothing / rotation cursor / metric edge)
  useEffect(() => {
    if (!redesign || stopped || motionDisabled) {
      indexRef.current = 0
      setIndex(0)
      setLeaving(null)
      setCycled(false)

      return
    }

    const tick = () => {
      const current = phrases[indexRef.current] ?? phrases[0] ?? ''
      const next = (indexRef.current + 1) % phrases.length

      indexRef.current = next
      setLeaving(current)
      setIndex(next)
      setCycled(true)

      if (exitTimer.current !== undefined) {
        window.clearTimeout(exitTimer.current)
      }

      exitTimer.current = window.setTimeout(() => {
        exitTimer.current = undefined
        setLeaving(null)
      }, EXIT_MS)
    }

    const interval = window.setInterval(tick, HOLD_MS)

    return () => {
      window.clearInterval(interval)

      if (exitTimer.current !== undefined) {
        window.clearTimeout(exitTimer.current)
        exitTimer.current = undefined
      }
    }
  }, [motionDisabled, phrases, redesign, stopped])

  return {
    animated: !stopped && !motionDisabled && cycled,
    leaving,
    phrase: phrases[index] ?? phrases[0] ?? ''
  }
}

interface PortalPlaceholderProps {
  leaving: null | string
  phrase: string
  animated: boolean
}

/** Visual only. The editor keeps `aria-label="Message Hermes"` and its own aria placeholder. */
export function PortalPlaceholder({ animated, leaving, phrase }: PortalPlaceholderProps) {
  return (
    <div
      aria-hidden="true"
      className="portal-composer-placeholder"
      data-animated={animated ? '' : undefined}
      data-slot="portal-composer-placeholder"
    >
      {leaving && <span className="portal-composer-placeholder-phrase is-leaving">{leaving}</span>}
      <span className="portal-composer-placeholder-phrase is-entering" key={phrase}>
        {phrase.split(' ').map((word, index, words) => (
          <span
            className="portal-composer-placeholder-word"
            key={`${word}-${index}`}
            style={{ ['--word-index' as string]: index }}
          >
            {word}
            {index < words.length - 1 ? ' ' : ''}
          </span>
        ))}
      </span>
    </div>
  )
}

interface PortalCyclingPlaceholderProps extends CyclingPlaceholderOptions {
  /** The editor's hint is on screen. Hidden keeps the rotator mounted, so a
   *  returning hint continues where it left off instead of restarting. */
  visible: boolean
}

/**
 * The rotating starter line as its own leaf. A placeholder cycle is local state:
 * behind `memo`, the 108-fiber composer card above it never re-renders for it.
 */
export const PortalCyclingPlaceholder = memo(function PortalCyclingPlaceholder({
  agent,
  scopeKey,
  stopped,
  visible
}: PortalCyclingPlaceholderProps) {
  const { t } = useI18n()
  const placeholder = useCyclingPlaceholder({ agent, scopeKey, stopped })
  const startingText = useStartingText()
  const remoteActive = useStore($remoteLaunchActive)
  const gatewayState = useStore($gatewayState)
  const remoteLaunchActive = remoteActive && gatewayState !== 'open'
  const slowStart = useDelayedLoading(useStore($hermesStarting), SLOW_START_MS)

  if (!visible) {
    return null
  }

  return slowStart || remoteLaunchActive ? (
    <PortalPlaceholder
      animated={false}
      leaving={null}
      phrase={remoteLaunchActive ? t.shell.gatewayMenu.connecting : startingText}
    />
  ) : (
    <PortalPlaceholder {...placeholder} />
  )
})

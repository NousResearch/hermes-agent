import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'
import { type FC, type ReactNode, useEffect, useRef, useState } from 'react'

import { useContributions } from '@/contrib'
import { $activeOrbId, ORB_RENDERER_AREA, type OrbRenderer, type OrbState, pickOrb } from '@/lib/orb-renderers'
import { cn } from '@/lib/utils'

// The state each live renderer was last told, so a re-render never repeats it.
const told = new WeakMap<OrbRenderer, OrbState>()

/**
 * The one place the app draws an orb. `fallback` is the indicator the spot
 * always had; it renders unchanged unless a plugin registered an orb and that
 * orb mounted without throwing.
 */
export const OrbSlot: FC<{
  className?: string
  fallback: ReactNode
  /** Live 0..1 level (mic or playback). Fed straight to the renderer, no React re-render. */
  levelStore?: ReadableAtom<number>
  /** Square edge in CSS px. */
  size?: number
  state: OrbState
}> = ({ className, fallback, levelStore, size = 20, state }) => {
  const orb = pickOrb(useContributions(ORB_RENDERER_AREA), useStore($activeOrbId))
  const hostRef = useRef<HTMLSpanElement>(null)
  const [renderer, setRenderer] = useState<null | OrbRenderer>(null)
  const [failedId, setFailedId] = useState<null | string>(null)

  const orbId = orb?.id ?? null
  const mount = orb && orb.id !== failedId ? orb.data.mount : null

  useEffect(() => {
    const el = hostRef.current

    if (!el || !mount) {
      return
    }

    let mounted: OrbRenderer

    try {
      mounted = mount(el, { level: levelStore?.get() ?? 0, size, state })
    } catch (error) {
      console.warn(`orb ${orbId} failed to mount; using the built-in indicator`, error)
      setFailedId(orbId)

      return
    }

    told.set(mounted, state)
    setRenderer(mounted)

    return () => {
      try {
        mounted.destroy()
      } catch (error) {
        console.warn(`orb ${orbId} failed to clean up`, error)
      }

      el.replaceChildren()
      setRenderer(null)
    }
    // Mount, not update: state and level changes reach the renderer through the effects below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mount, orbId, size])

  useEffect(() => {
    if (renderer && told.get(renderer) !== state) {
      told.set(renderer, state)
      renderer.setState(state)
    }
  }, [renderer, state])

  useEffect(() => {
    if (!levelStore || !renderer) {
      return
    }

    return levelStore.subscribe(level => renderer.setLevel?.(level))
  }, [levelStore, renderer])

  if (!mount) {
    return <>{fallback}</>
  }

  return (
    <span
      aria-hidden="true"
      className={cn('inline-block shrink-0', className)}
      data-orb={orbId}
      data-slot="orb-slot"
      data-state={state}
      ref={hostRef}
      style={{ height: size, width: size }}
    />
  )
}

/**
 * wing-breeze.tsx — React wrapper around the wing-breeze engine.
 *
 *   import preset from '@/lib/wing-breeze/downstroke-bursts.json'
 *   import wingUrl from '@/assets/wing-engraved.png'
 *   import { WingBreeze } from '@/lib/wing-breeze/wing-breeze'
 *
 *   <WingBreeze src={wingUrl} settings={preset} className="h-full w-full" />
 *
 * The canvas fills its CSS box (size it with CSS). Settings changes are applied live, with no
 * remount, and a picture that never decodes (jsdom, a blocked asset) leaves a blank canvas instead
 * of an unhandled promise rejection.
 */
import { useEffect, useMemo, useRef } from 'react'
import type { CSSProperties } from 'react'

import { type MountedWingBreeze, mountWingBreeze } from './dom'
import type { DeepPartial, WingBreezeSettings } from './engine'

export interface WingBreezeProps {
  src: string
  settings?: DeepPartial<WingBreezeSettings>
  /** false pauses on the current frame. */
  playing?: boolean
  speed?: number
  className?: string
  style?: CSSProperties
  /**
   * The mounted handle, once the picture is decoded and the first frame is drawn — or at once, with
   * an inert handle, where no canvas is available (a test renderer, a blocked canvas).
   */
  onReady?: (api: MountedWingBreeze) => void
}

export function WingBreeze({ src, settings, playing = true, speed = 1, className, style, onReady }: WingBreezeProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const apiRef = useRef<MountedWingBreeze | null>(null)
  // settings objects are often re-created on render; compare by value (masks by identity)
  const key = useMemo(
    () => JSON.stringify(settings ?? {}, (k, v) => (k === 'mask' ? (v ? '[mask]' : null) : v)),
    [settings]
  )
  const latest = useRef(settings)
  latest.current = settings
  const ready = useRef(onReady)
  ready.current = onReady

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- holds the mounted canvas imperative handle for teardown, not an atom mirror
  useEffect(() => {
    let dead = false
    const canvas = canvasRef.current
    if (!canvas) {
      return
    }
    // The mount itself hands back an inert handle when the canvas or the picture is unusable; this
    // swallow is the last guard, so a rejected mount never reaches the renderer as an unhandled one.
    mountWingBreeze(canvas, { src, settings: latest.current, autoplay: playing, speed })
      .then(mounted => {
        if (dead) {
          mounted.destroy()
          return
        }
        apiRef.current = mounted
        ready.current?.(mounted)
      })
      .catch(() => {})
    return () => {
      dead = true
      apiRef.current?.destroy()
      apiRef.current = null
    }
    // re-mount only when the picture or speed changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, speed])

  useEffect(() => {
    apiRef.current?.update(latest.current ?? {})
  }, [key])
  useEffect(() => {
    const a = apiRef.current
    if (a) {
      playing ? a.play() : a.pause()
    }
  }, [playing])

  return <canvas aria-hidden="true" className={className} ref={canvasRef} style={{ display: 'block', ...style }} />
}

import { useCallback, useRef, useState } from 'react'
import type { ReactNode } from 'react'

interface Announcement {
  seq: number
  text: string
}

/**
 * The composer's ONE polite region. `announce` replaces the message and bumps the key so a
 * repeated state name (dictation started twice) is still read. Components call it only on a real
 * state edge, never on every render.
 */
export function usePortalAnnouncer(): { announce: (text: string) => void; region: ReactNode } {
  const [current, setCurrent] = useState<Announcement | null>(null)
  const seq = useRef(0)

  const announce = useCallback((text: string) => {
    if (!text) {
      return
    }

    seq.current += 1
    setCurrent({ seq: seq.current, text })
  }, [])

  // Pin to top-start so an align-items:end grid never places this 1px sr-only box below composer-fade.
  const region = (
    <div aria-live="polite" className="sr-only top-0 start-0" data-slot="portal-composer-live-region" role="status">
      {current && <span key={current.seq}>{current.text}</span>}
    </div>
  )

  return { announce, region }
}

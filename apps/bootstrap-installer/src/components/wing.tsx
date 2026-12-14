import { type RefObject, useEffect, useRef } from 'react'

import { cn } from '../lib/utils'

// How far the pointer can pull each fringe, as a share of the wing's width.
const PULL = 0.006

/** Ported from apps/desktop's Wing. Leans the wing's colour fringes toward the pointer: its
 *  offset from the wing's centre, over half the window, sets `--wing-pull-x/-y` for
 *  `.brand-wing` to apply. */
function usePointerPull(ref: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const wing = ref.current

    if (!wing) {
      return
    }

    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    let frame = 0

    const rest = () => {
      cancelAnimationFrame(frame)
      delete wing.dataset.pulled
      wing.style.removeProperty('--wing-pull-x')
      wing.style.removeProperty('--wing-pull-y')
    }

    const move = ({ clientX, clientY }: PointerEvent) => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        const box = wing.getBoundingClientRect()
        const reach = box.width * PULL
        const lean = (offset: number, span: number) => Math.max(-1, Math.min(1, offset / (span / 2))) * reach

        wing.dataset.pulled = ''
        wing.style.setProperty(
          '--wing-pull-x',
          `${lean(clientX - box.left - box.width / 2, window.innerWidth).toFixed(2)}px`
        )
        wing.style.setProperty(
          '--wing-pull-y',
          `${lean(clientY - box.top - box.height / 2, window.innerHeight).toFixed(2)}px`
        )
      })
    }

    // The preference can change while the wing is up, so follow it instead of reading it once.
    const follow = () => {
      if (reduced?.matches) {
        window.removeEventListener('pointermove', move)
        rest()
      } else {
        window.addEventListener('pointermove', move, { passive: true })
      }
    }

    follow()
    reduced?.addEventListener('change', follow)
    document.documentElement.addEventListener('pointerleave', rest)

    return () => {
      reduced?.removeEventListener('change', follow)
      window.removeEventListener('pointermove', move)
      document.documentElement.removeEventListener('pointerleave', rest)
      rest()
    }
  }, [ref])
}

// The brand wing every installer screen opens with: the desktop's empty-chat
// wing, drawn by `.brand-wing` in the desktop stylesheet this app imports
// (the three children are the wing and its green and red fringes).
export function Wing({ className, ...props }: React.ComponentProps<'div'>) {
  const ref = useRef<HTMLDivElement>(null)
  usePointerPull(ref)

  return (
    <div
      aria-label="Hermes Agent"
      className={cn('brand-wing', className)}
      ref={ref}
      role="img"
      {...props}
    >
      <span />
      <span />
      <span />
    </div>
  )
}

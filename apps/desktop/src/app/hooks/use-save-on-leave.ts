import { useCallback, useEffect, useLayoutEffect, useRef } from 'react'

/** Run `save` when the page is left: on unmount (navigation) and before the window reloads or closes,
 *  where React runs no cleanup. For debounced autosaves, whose timer dies with the page and would
 *  silently drop the last edit. `save` must be a no-op when nothing is pending.
 *
 *  Call it BEFORE the effect that schedules the autosave: cleanups run in declaration order, so the
 *  pending save is still there when this one runs. */
export function useSaveOnLeave(save: () => void): void {
  const latest = useRef(save)

  useLayoutEffect(() => {
    latest.current = save
  })

  useEffect(() => {
    const leave = () => latest.current()
    window.addEventListener('beforeunload', leave)

    return () => {
      window.removeEventListener('beforeunload', leave)
      leave()
    }
  }, [])
}

/** A debounce timer for autosave effects that survives leaving: `arm(save, ms)` returns the effect's
 *  cleanup (which cancels, for a newer edit), and a save still waiting when the page is left runs then. */
export function useAutosaveTimer(): (save: () => void, delayMs: number) => () => void {
  const pending = useRef<(() => void) | null>(null)
  useSaveOnLeave(() => pending.current?.())

  return useCallback((save, delayMs) => {
    const run = () => {
      cancel()
      save()
    }

    const timeout = window.setTimeout(run, delayMs)

    const cancel = () => {
      window.clearTimeout(timeout)

      if (pending.current === run) {
        pending.current = null
      }
    }

    pending.current = run

    return cancel
  }, [])
}

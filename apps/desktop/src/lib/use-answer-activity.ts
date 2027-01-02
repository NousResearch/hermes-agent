import { useCallback, useRef } from 'react'

/** At most one report per this long: far below any clarify timeout, far above a keystroke. */
const REPORT_EVERY_MS = 5_000

/** The callback to call on every pick and keystroke in an answer to the question `id`: now and then it sends
 *  `report` (`clarify.activity`), so the question is not skipped under the user's hands. */
export function useAnswerActivity(id: null | string | undefined, report: () => Promise<unknown> | undefined): () => void {
  const last = useRef({ at: 0, id: '' })

  return useCallback(() => {
    const now = Date.now()

    if (!id || (last.current.id === id && now - last.current.at < REPORT_EVERY_MS)) {
      return
    }

    last.current = { at: now, id }
    report()?.catch(() => undefined)
  }, [id, report])
}

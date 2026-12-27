import { useCallback, useEffect, useRef, useState } from 'react'

import type { LightRipgrepAction } from '../../../electron/user-device/bridge-types'

/** One optional Light download as main reports it: undefined while loading, null when main could not be read.
 *  Read again when *trigger* changes. */
export function useLightDownload<S extends { status: string }>(
  act: ((action: LightRipgrepAction) => Promise<S>) | undefined,
  trigger?: boolean
) {
  const [state, setState] = useState<S | null>()
  const serial = useRef(0)
  const request = useCallback(
    async (action: LightRipgrepAction) => {
      if (!act) {
        return
      }
      const id = ++serial.current
      if (action === 'install' || action === 'remove') {
        setState(current => current && { ...current, status: action === 'install' ? 'installing' : 'removing' })
      }
      const result = await act(action).catch(() => null)
      if (serial.current === id) {
        setState(result)
      }
    },
    [act]
  )

  useEffect(() => {
    if (!act) {
      return
    }
    const refresh = () => void request('state')
    refresh()
    window.addEventListener('focus', refresh)
    return () => {
      window.removeEventListener('focus', refresh)
    }
  }, [act, request, trigger])

  useEffect(() => {
    if (state?.status !== 'installing' && state?.status !== 'removing') {
      return
    }
    const timer = window.setTimeout(() => void request('state'), 500)
    return () => window.clearTimeout(timer)
  }, [state, request])

  return { request, state }
}

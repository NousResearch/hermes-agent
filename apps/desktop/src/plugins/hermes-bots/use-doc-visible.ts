import { useEffect, useState } from 'react'

/** Plugin-local reactive visibility hook so TanStack Query pollers pause when
 *  hidden and cleanly resume when the window returns (`refetchOnWindowFocus` is
 *  disabled globally on the shared QueryClient, #173870). */
export function useDocVisible(): boolean {
  const [visible, setVisible] = useState(
    () => typeof document === 'undefined' || document.visibilityState !== 'hidden'
  )

  useEffect(() => {
    if (typeof document === 'undefined') {
      return
    }

    const sync = () => setVisible(document.visibilityState !== 'hidden')

    document.addEventListener('visibilitychange', sync)

    return () => document.removeEventListener('visibilitychange', sync)
  }, [])

  return visible
}

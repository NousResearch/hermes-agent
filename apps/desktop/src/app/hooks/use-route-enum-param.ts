import { useCallback, useMemo } from 'react'
import { useLocation, useNavigate } from 'react-router'

// Read/write an enum-shaped URL search param (e.g. ?tab=foo). Used to make
// tabbed views survive a refresh. Always navigates with replace so tab clicks
// don't pile up in history. `aliases` resolves retired values (e.g. the old
// `?tab=hub`) to the tab that replaced them.
export function useRouteEnumParam<T extends string>(
  key: string,
  values: readonly T[],
  fallback: T,
  aliases?: Readonly<Record<string, T>>
): [T, (next: T) => void] {
  const { hash, pathname, search } = useLocation()
  const navigate = useNavigate()

  const value = useMemo<T>(() => {
    const raw = new URLSearchParams(search).get(key)

    if (!raw) {
      return fallback
    }

    return values.includes(raw as T) ? (raw as T) : (aliases?.[raw] ?? fallback)
  }, [aliases, fallback, key, search, values])

  const setValue = useCallback(
    (next: T) => {
      const params = new URLSearchParams(search)

      if (next === fallback) {
        params.delete(key)
      } else {
        params.set(key, next)
      }

      const qs = params.toString()
      navigate({ hash, pathname, search: qs ? `?${qs}` : '' }, { replace: true })
    },
    [fallback, hash, key, navigate, pathname, search]
  )

  return [value, setValue]
}

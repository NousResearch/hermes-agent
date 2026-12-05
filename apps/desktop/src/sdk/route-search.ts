import { useCallback, useMemo } from 'react'
import { useLocation, useNavigate } from 'react-router'

type RouteSearchUpdate = (params: URLSearchParams) => void

const EMPTY = new URLSearchParams()
const NOOP: (update: RouteSearchUpdate) => void = () => undefined

// useLocation/useNavigate throw with no router context (a page rendered bare
// in a test, or embedded outside the router). Router presence is stable for a
// mounted instance's lifetime, so the try/catch never changes the hook count
// between renders — same contract as settings' useOptionalSearchParams.
function useOptionalLocation() {
  try {
    return useLocation()
  } catch {
    return null
  }
}

function useOptionalNavigate() {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

/**
 * The query string of the app route, but only while that route IS `path`
 * (e.g. `'/kanban'`). A plugin page can also be mounted as a side tile while
 * the main route is some other page; scoping to the page's own path keeps it
 * from reading — or clearing — another page's params.
 *
 * Returns `[params, update]`. `update` edits a copy of the params and replaces
 * the current history entry (deep-link params are consumed, not stacked), and
 * is a no-op while the route is elsewhere.
 */
export function useRouteSearchParams(path: string): readonly [URLSearchParams, (update: RouteSearchUpdate) => void] {
  const location = useOptionalLocation()
  const navigate = useOptionalNavigate()
  const active = location?.pathname === path
  const search = active ? location.search : ''
  const hash = location?.hash ?? ''

  const params = useMemo(() => (search ? new URLSearchParams(search) : EMPTY), [search])

  const update = useCallback(
    (edit: RouteSearchUpdate) => {
      if (!active || !navigate) {
        return
      }

      const next = new URLSearchParams(search)
      edit(next)
      const qs = next.toString()
      navigate({ hash, pathname: path, search: qs ? `?${qs}` : '' }, { replace: true })
    },
    [active, hash, navigate, path, search]
  )

  return [params, active ? update : NOOP] as const
}

import { useLocation, useNavigationType } from 'react-router'

/** The router's half of useRouteResume's options. The router updates the location and how it was reached together. */
export function useRouteResumeLocation() {
  const { pathname, search } = useLocation()

  return { historyTraversal: useNavigationType() === 'POP', locationPathname: pathname, locationSearch: search }
}

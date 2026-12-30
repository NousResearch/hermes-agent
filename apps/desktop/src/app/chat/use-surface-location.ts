import { use } from 'react'
import { type Location, UNSAFE_LocationContext as LocationContext } from 'react-router'

const NO_ROUTE: Location = { hash: '', key: 'default', pathname: '/', search: '', state: null }

/**
 * The route as a chat surface sees it: the primary chat follows the URL, a tab's chat has none.
 *
 * Every opened tab keeps its chat mounted, so subscribing them all to the router redrew each hidden
 * chat, composer and all, on every switch. `use` is what lets a tab skip the subscription. A
 * surface never changes kind while mounted.
 */
export function useSurfaceLocation(isPrimary: boolean): Location {
  return isPrimary ? use(LocationContext).location : NO_ROUTE
}

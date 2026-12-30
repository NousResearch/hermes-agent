import { isValidElement, type ReactNode } from 'react'

/** Two plain objects holding the same values. */
export function sameShallow(a: object, b: object): boolean {
  if (a === b) {
    return true
  }

  const left = a as Record<string, unknown>
  const right = b as Record<string, unknown>
  const keys = Object.keys(left)

  return (
    keys.length === Object.keys(right).length && keys.every(key => key in right && Object.is(left[key], right[key]))
  )
}

/** Two lists holding the same items in the same order. */
export function sameList(a: readonly unknown[], b: readonly unknown[]): boolean {
  return a === b || (a.length === b.length && a.every((item, index) => Object.is(item, b[index])))
}

/** Whether two nodes would draw the same thing: one component with equal props. A row handed a
 *  freshly made `<Dot id={id} />` has nothing new to draw; another component or prop does. */
export function sameNode(a: ReactNode, b: ReactNode): boolean {
  return (
    Object.is(a, b) ||
    (isValidElement(a) &&
      isValidElement(b) &&
      a.type === b.type &&
      a.key === b.key &&
      sameShallow(a.props as object, b.props as object))
  )
}

/** A `memo` comparison for a list's row: every prop by identity, except those named here, which
 *  the list rebuilds on each render with (usually) the same content. */
export function samePropsBy<P extends object>(rules: { [K in keyof P]?: (a: P[K], b: P[K]) => boolean }) {
  return (prev: P, next: P): boolean => {
    const names = Object.keys(next) as (keyof P)[]

    return (
      names.length === Object.keys(prev).length &&
      names.every(name => {
        const same = rules[name]

        return same ? same(prev[name], next[name]) : Object.is(prev[name], next[name])
      })
    )
  }
}

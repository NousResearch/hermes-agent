import { useInsertionEffect, useRef, useState } from 'react'

/**
 * One set of handlers for every row of a list, the same object on every render.
 *
 * A list that draws its rows in a loop and hands each a fresh `() => act(id)` makes every row's
 * props new whenever the list renders for ANY reason, so `memo` on the row can never bail out:
 * one selected tab redraws every tab. Give the rows these handlers (they take the row's id as an
 * argument) and each call still reaches the list's latest closure.
 *
 * For events only: a handler called while rendering would read the previous render's values.
 */
export function useRowHandlers<T extends { [K in keyof T]: (...args: never[]) => unknown }>(handlers: T): T {
  const latest = useRef(handlers)

  // Before any layout effect or event can run, so no row ever reaches an older closure.
  useInsertionEffect(() => {
    latest.current = handlers
  })

  const [stable] = useState(
    () =>
      Object.fromEntries(
        (Object.keys(handlers) as (keyof T)[]).map(name => [name, (...args: never[]) => latest.current[name](...args)])
      ) as T
  )

  return stable
}

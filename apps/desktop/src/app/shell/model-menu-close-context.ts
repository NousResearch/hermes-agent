import { createContext } from 'react'

/** Closes the enclosing composer model/reasoning dropdown when an item commits. */
export const ModelMenuCloseContext = createContext<() => void>(() => {})

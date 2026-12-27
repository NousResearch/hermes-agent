import { createContext, type ReactNode } from 'react'

/** The statusbar readouts the wiring computes for the Status section. Settings renders them without
 *  owning the statusbar's actions bag. */
export const SystemStatusItemsContext = createContext<ReactNode>(null)

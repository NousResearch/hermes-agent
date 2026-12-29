import { atom } from 'nanostores'

/** True while the disk door's FIRST scan is in flight. Boot code that must
 *  not mistake a not-yet-registered plugin route for a stale one
 *  (remembered-route restore) waits on this instead of on timing. */
export const $diskPluginsScanPending = atom(false)

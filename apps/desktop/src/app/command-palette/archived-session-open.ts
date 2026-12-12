import { noteOpenedArchivedSession } from '@/store/opened-archived-sessions'
import type { SessionInfo } from '@/types/hermes'

import { openSessionFromPicker, openSessionIntentFromModifiers, type OpenSessionNavigate } from '../open-session'

type ModifierEvent = { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }

/**
 * ⌘K on an archived chat opens the chat itself, through the same door as a
 * live row (and as the sidebar's Archived view), instead of the Settings list.
 * The row is noted first so the opened chat shows «Archived · Unarchive».
 */
export function openArchivedSessionFromPalette(
  row: SessionInfo,
  navigate: OpenSessionNavigate,
  event?: ModifierEvent | null
): void {
  noteOpenedArchivedSession(row)
  openSessionFromPicker(row.id, navigate, openSessionIntentFromModifiers(event, 'stack'))
}

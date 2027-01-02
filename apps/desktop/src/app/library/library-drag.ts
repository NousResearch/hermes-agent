import type { LibraryPick } from './library-attach'

/** Marks a Library drag. Not the in-app paths type: those become plain refs with no owner or
 *  revision check, so only drop targets that run the Library's checks accept this one. */
const LIBRARY_MIME = 'application/x-hermes-library'

/** The items in flight. A drop reads them from here, never from the transfer, so nothing outside
 *  this window can name a file. */
let dragged: null | readonly LibraryPick[] = null

export function startLibraryDrag(transfer: DataTransfer, picks: readonly LibraryPick[]): void {
  dragged = picks
  transfer.clearData()
  transfer.setData(LIBRARY_MIME, String(picks.length))
  transfer.effectAllowed = 'copy'
}

export function endLibraryDrag(): void {
  dragged = null
}

export const libraryDrag = (transfer: DataTransfer | null): null | readonly LibraryPick[] =>
  dragged && transfer && Array.from(transfer.types).includes(LIBRARY_MIME) ? dragged : null

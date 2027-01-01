import { hermesApi, hermesApiFresh } from './client'

/** One thing Hermes made, as the gateway lists it (`hermes_cli/library_items.py` holds what counts). */
export interface LibraryItemRow {
  kind: 'document' | 'file' | 'image' | 'video'
  value: string
  /** The transcript row that made or delivered it. */
  message_id: number
  timestamp: number
  session_id: string
  session_title: string
  last_active: number
  profile: string
  on_user_device?: boolean
  /** Not on the gateway's disk: deleted, or made in a container or on another machine. */
  missing?: boolean
}

export interface LibraryItemsResponse {
  items: LibraryItemRow[]
  /** Profiles whose chats could not be read. */
  errors?: Array<{ error: string; profile: string }>
}

/** Everything Hermes made in the listed chats of every profile on one gateway, newest first. */
export function getLibraryItems(connectionId: string): Promise<LibraryItemsResponse> {
  return hermesApi<LibraryItemsResponse>({
    connectionId,
    path: '/api/profiles/library-items?profile=all'
  })
}

/** The same list by a request of its own, never one already under way: that one may be of a backend this
 *  connection no longer points at. */
export function getLibraryItemsFresh(connectionId: string): Promise<LibraryItemsResponse> {
  return hermesApiFresh<LibraryItemsResponse>({
    connectionId,
    path: '/api/profiles/library-items?profile=all'
  })
}

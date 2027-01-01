/**
 * Reads one chat's items for the item index: the list its gateway already keeps when the transcript has not
 * changed since, else the transcript itself. A full transcript read is then left with the gateway, so another
 * browser or computer lists the chat without its messages. The kept list is a shortcut only: a gateway without
 * the route, a failed request or a malformed answer all lead to the transcript.
 */
import { artifactHref, artifactIdentity, type ArtifactRecord, artifactSessionTitle, readSessionArtifacts, type SessionArtifactReadResult } from '@/app/artifacts/artifact-utils'
import { capChatItems, type IndexedChat, ITEM_INDEX_VERSION, MAX_STORED_VALUE_CHARS } from '@/app/artifacts/item-index-snapshot'
import { getLibraryItems, getSessionMessages, putLibraryItems, type StoredLibraryItem, type StoredLibraryItems } from '@/hermes'
import type { SessionInfo } from '@/types/hermes'

const KINDS: readonly unknown[] = ['image', 'file', 'link']

const isStoredItem = (item: null | Partial<StoredLibraryItem> | undefined): item is StoredLibraryItem =>
  Boolean(item) &&
  KINDS.includes(item?.kind) &&
  typeof item?.value === 'string' &&
  item.value !== '' &&
  typeof item.label === 'string' &&
  Number.isFinite(item.timestamp)

function toRecord(row: SessionInfo, item: StoredLibraryItem): ArtifactRecord {
  return {
    id: `${row.id}:${artifactIdentity(item.value)}`,
    kind: item.kind,
    value: item.value,
    href: artifactHref(item.value, row.profile, row.id),
    label: item.label,
    sessionId: row.id,
    profile: row.profile,
    sessionTitle: artifactSessionTitle(row),
    timestamp: item.timestamp,
    ...(item.on_user_device ? { onUserDevice: true } : {}),
    ...(item.explicit ? { explicit: true } : {})
  }
}

function keptRead(row: SessionInfo, kept: StoredLibraryItems): null | SessionArtifactReadResult {
  if (!Array.isArray(kept.items) || !kept.items.every(isStoredItem)) {
    return null
  }

  return {
    artifacts: kept.items.map(item => toRecord(row, item)),
    failures: [],
    incremental: false,
    ...(typeof kept.indexed_count === 'number' && typeof kept.last_row_id === 'number'
      ? { indexedCount: kept.indexed_count, lastRowId: kept.last_row_id }
      : {})
  }
}

/** The list to leave with the gateway, or null when it would lose an item (an inline image is too long). */
function toStored(items: readonly ArtifactRecord[]): null | StoredLibraryItem[] {
  if (items.some(item => item.value.length > MAX_STORED_VALUE_CHARS || item.label.length > MAX_STORED_VALUE_CHARS)) {
    return null
  }

  return capChatItems(items).map(item => ({
    explicit: Boolean(item.explicit),
    kind: item.kind,
    label: item.label,
    on_user_device: Boolean(item.onUserDevice),
    timestamp: item.timestamp,
    value: item.value
  }))
}

/** Pinned to the row's own connection and profile. `isCurrent` turns false when the machine a row without its own
 *  connection came from is no longer the active one: nothing more is requested then, since it would dial the new
 *  machine, and the caller discards the empty result. `previous` allows a tail read of a long chat that grew. */
export async function readChatItems(
  row: SessionInfo,
  isCurrent: () => boolean,
  previous?: Pick<IndexedChat, 'indexedCount' | 'lastRowId'>
): Promise<SessionArtifactReadResult> {
  const profile = row.profile || 'default'
  const scope = row.connection_id ? { connectionId: row.connection_id, profile } : profile
  // Asked before the transcript is read: the revision then names a state no newer than what is read.
  const kept = await getLibraryItems(row.id, scope, ITEM_INDEX_VERSION).catch(() => null)
  const revision = typeof kept?.revision === 'string' ? kept.revision : ''
  const shortcut = kept && revision ? keptRead(row, kept) : null

  if (shortcut) {
    return shortcut
  }

  if (!isCurrent()) {
    return { artifacts: [], failures: [], incremental: false }
  }

  const read = await readSessionArtifacts(
    row,
    (session, page) => getSessionMessages(session.id, scope, { ...page, includeCompacted: true, order: 'oldest' }),
    { cursor: previous }
  )

  const items = isCurrent() && revision && !read.failures.length && !read.incremental ? toStored(read.artifacts) : null

  if (items) {
    // Not awaited: the list paints either way, and a refused write only costs the next client a read.
    void putLibraryItems(row.id, scope, {
      items,
      revision,
      version: ITEM_INDEX_VERSION,
      ...(read.indexedCount !== undefined ? { indexed_count: read.indexedCount } : {}),
      ...(read.lastRowId !== undefined ? { last_row_id: read.lastRowId } : {})
    }).catch(() => undefined)
  }

  return read
}

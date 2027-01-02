import { atom } from 'nanostores'

import { persistStringArray, readKey, storedStringArray } from '@/lib/storage'

import { $pinnedSessionIds, savedPinLists } from './pinned-sessions'

/**
 * The order the user gave their pinned chats: durable pin ids, over every machine and agent.
 *
 * The server only holds WHICH chats are pinned, and `$pinnedSessionIds` caches that for one gateway
 * per window, so neither can say where a row belongs. An order read off that cache moved whenever the
 * window changed gateway, ignored a drag of another machine's row, and was written over by a second
 * window still holding the older list (#169317). This list is the only place an order is kept: a chat
 * gets its slot when it is first seen pinned and leaves it only when the user moves or re-pins it. Ids
 * of chats that are no longer pinned may stay; they rank nothing.
 */
const PINNED_ORDER_KEY = 'hermes.desktop.pinnedOrder.v1'

export const $pinnedOrder = atom<readonly string[]>(storedStringArray(PINNED_ORDER_KEY))

if (typeof window !== 'undefined') {
  window.addEventListener?.('storage', event => {
    if (event.key === PINNED_ORDER_KEY) {
      $pinnedOrder.set(storedStringArray(PINNED_ORDER_KEY))
    }
  })
}

/** Change what storage holds now, never this window's copy: another window may have moved a pin since. */
function update(change: (order: string[]) => string[]): void {
  const first = readKey(PINNED_ORDER_KEY) === null

  // Nothing stored: the update that brought this list, or storage is blocked. Each gateway's own list held its
  // order until then, so all of them get their slots before any pin seen on screen, this gateway's first.
  const stored = first
    ? withUnplaced([...$pinnedOrder.get()], [...$pinnedSessionIds.get(), ...savedPinLists().flat()])
    : storedStringArray(PINNED_ORDER_KEY)

  const next = change(stored)

  if (next !== stored || (first && next.length)) {
    persistStringArray(PINNED_ORDER_KEY, next)
    $pinnedOrder.set(next)
  }
}

const withUnplaced = (order: string[], ids: readonly string[]): string[] => {
  const placed = new Set(order)
  const unplaced = [...new Set(ids)].filter(id => !placed.has(id))

  return unplaced.length ? [...order, ...unplaced] : order
}

/** Give chats seen pinned for the first time the next free slots. */
export function rememberPinnedOrder(ids: readonly string[]): void {
  update(order => withUnplaced(order, ids))
}

/** Slots for the pins on screen. A compressed chat can still be saved under an id from before the compression:
 *  its slots become one, the earliest, under the id every drag and pin uses. */
export function rememberPinnedRows(ids: readonly string[], rows: readonly PinnedRow[]): void {
  const pinIds = rows.map(row => row._lineage_root_id ?? row.id)
  const own = new Set(pinIds)
  const current = new Map<string, string>()

  rows.forEach((row, index) => {
    for (const id of [row.id, ...(row._lineage_ids ?? [])]) {
      if (!own.has(id)) {
        current.set(id, pinIds[index])
      }
    }
  })

  const rename = (id: string) => current.get(id) ?? id

  update(order => {
    const renamed = order.some(id => current.has(id)) ? [...new Set(order.map(rename))] : order

    return withUnplaced(renamed, [...ids.map(rename), ...pinIds])
  })
}

/** The user pinned this chat now: it goes last, or right before `beforeId`. `olderIds` are ids the chat had
 *  before a compression; a slot left under one would pull it back to its old place. */
export function placePinnedChat(id: string, beforeId?: string, olderIds: readonly string[] = []): void {
  update(order => {
    const rest = order.filter(other => other !== id && !olderIds.includes(other))
    const at = beforeId === undefined ? -1 : rest.indexOf(beforeId)

    rest.splice(at < 0 ? rest.length : at, 0, id)

    return rest
  })
}

/** Re-slot `ids`, in their new order, into the places they already hold in `order`. A chat the drag did
 *  not show (its row not loaded, filtered out) keeps its place. */
export function reslotPins(order: readonly string[], ids: readonly string[]): string[] {
  const known = new Set(order)
  const moving = [...new Set(ids)].filter(id => known.has(id))
  const movingSet = new Set(moving)
  let cursor = 0

  return order.map(id => (movingSet.has(id) ? moving[cursor++] : id))
}

/** The user dragged the pins into this order. */
export function arrangePinnedChats(ids: readonly string[]): void {
  update(order => reslotPins(withUnplaced(order, ids), ids))
}

/** Pin ids in the user's order, the unplaced ones last. */
export function inPinnedOrderIds(ids: readonly string[]): string[] {
  return inPinnedOrder(
    ids.map(id => ({ id })),
    $pinnedOrder.get()
  ).map(row => row.id)
}

interface PinnedRow {
  _lineage_ids?: null | string[]
  _lineage_root_id?: null | string
  id: string
}

/** Rows in the user's order. A chat can surface under any id of its compression lineage; one with no
 *  slot yet stays behind the placed ones, in the order given. */
export function inPinnedOrder<Row extends PinnedRow>(rows: readonly Row[], order: readonly string[]): Row[] {
  const slots = new Map(order.map((id, index) => [id, index]))

  const slot = (row: Row) =>
    Math.min(
      ...[row._lineage_root_id, row.id, ...(row._lineage_ids ?? [])].map(id => slots.get(id ?? '') ?? order.length)
    )

  return rows
    .map(row => ({ at: slot(row), row }))
    .sort((a, b) => a.at - b.at)
    .map(entry => entry.row)
}

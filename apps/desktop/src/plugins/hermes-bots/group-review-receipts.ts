/** Read only display receipts for a Desktop-owned room's existing hidden sessions.
 *  Gateway rooms own their timeline on the backend; this hook never reads them.
 */
import { host } from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'

import { $groupChats } from './group-chat'
import { gatewayGroupEngine } from './group-engine'
import { groupMemberKey, groupSessionMemberKey, groupSessionThread } from './group-membership'
import { withLegacyLocalRoute } from './session-sweep'
import type { GroupChat, GroupMember, ProfileRoute } from './types'

export interface GroupReviewReceipt { id: string; member: string; thread: string; at: number; text: string }
interface ReceiptOwner { key: string; stored: string; member: string; thread: string; route: ProfileRoute }

export function groupReceiptOwners(room: GroupChat | undefined, members: GroupMember[]): ReceiptOwner[] {
  if (!room || room.tombstone || gatewayGroupEngine(room).engine) return []
  const shown = new Set(['legacy', ...(room.log || []).map(entry => entry.thread || 'legacy')])
  const active = new Map(members.map(member => [groupMemberKey(member), member]))
  return Object.entries(room.sessions || {}).flatMap(([key, stored]) => {
    const memberKey = groupSessionMemberKey(key)
    const thread = groupSessionThread(key)
    const member = active.get(memberKey)
    if (typeof stored !== 'string' || !stored || !member || !shown.has(thread)) return []
    const captured = room.sessionOwners?.[key]
    // A qualified member without its recorded session owner cannot be trusted to select a profile.
    if (!captured && memberKey.includes('::')) return []
    try {
      const pin = withLegacyLocalRoute(captured || { name: memberKey }, memberKey)
      const route = pin.route
      if (!route?.connectionId || !route.profile || !route.targetProfile) return []
      if (memberKey.includes('::')) {
        if (!captured?.route?.targetProfile || `${route.connectionId}::${route.profile}` !== memberKey) return []
      } else if (route.connectionId !== 'local' || route.profile !== memberKey) return []
      return [{ key, stored, member: member.name, thread, route: { ...route } }]
    } catch {
      return []
    }
  })
}

export function reviewRowsForOwner(rows: unknown, owner: ReceiptOwner): GroupReviewReceipt[] {
  if (!Array.isArray(rows)) return []
  return rows.flatMap(row => {
    const id = row?.display_metadata?.review_id
    const text = row?.content
    const at = row?.timestamp
    return row?.role === 'system' && row?.display_kind === 'review_summary' &&
      typeof id === 'string' && id && typeof text === 'string' && text.trim() &&
      typeof at === 'number' && Number.isFinite(at) && at > 0
      ? [{ id: JSON.stringify([owner.route.connectionId, owner.route.targetProfile, owner.stored, id]),
          member: owner.member, thread: owner.thread, text, at: at * 1000 }]
      : []
  })
}

/** Receipts are derived data, never room-log prompts or synced room storage. */
export function useGroupReviewReceipts(group: string, members: GroupMember[], visible: boolean): GroupReviewReceipt[] {
  const [result, setResult] = useState<{ key: string; receipts: GroupReviewReceipt[] }>({ key: '', receipts: [] })
  const owners = groupReceiptOwners($groupChats.get()[group], members)
  const key = JSON.stringify([group, owners])
  useEffect(() => {
    if (!visible || !owners.length || typeof host.listReviewSummaries !== 'function') return
    let disposed = false
    let running = false
    let dirty = false
    const refresh = async () => {
      dirty = true
      if (running || disposed) return
      running = true
      try {
        while (dirty && !disposed) {
          dirty = false
          const pieces = await Promise.all(owners.map(async owner => {
            try {
              const page = await host.listReviewSummaries(owner.route, owner.stored)
              return page.session_id === owner.stored ? reviewRowsForOwner(page.messages, owner) : []
            } catch {
              return []
            }
          }))
          // Changing/removing membership, room, session, or owner invalidates the entire read.
          if (!disposed && key === JSON.stringify([group, groupReceiptOwners($groupChats.get()[group], members)])) {
            const unique = new Map(pieces.flat().map(receipt => [receipt.id, receipt]))
            setResult({ key, receipts: [...unique.values()].sort((a,b) => a.at-b.at || a.id.localeCompare(b.id)).slice(-50) })
          }
        }
      } finally { running = false }
    }
    const release = typeof host.onEvent === 'function' ? host.onEvent('review.summary', event => {
      if (event.connectionId && owners.some(owner => owner.route.connectionId === event.connectionId && owner.route.targetProfile === event.profile)) void refresh()
    }) : undefined
    void refresh()
    // A remote pooled gateway can have no event socket while the room is idle.
    // Re-read the same explicit source periodically; never dial a different profile.
    const timer = setInterval(() => { void refresh() }, 30_000)
    return () => { disposed = true; clearInterval(timer); release?.() }
  }, [key, visible])
  return visible && result.key === key ? result.receipts : []
}

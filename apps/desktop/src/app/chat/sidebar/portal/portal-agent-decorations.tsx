import { useLayoutEffect, useRef, useState } from 'react'

import { type AgentDecoration, type AgentDecorationContribution, SIDEBAR_AGENT_DECORATION_AREA } from '@/app/routes'
import { useContributions } from '@/contrib/react/use-contributions'
import { contributionById, registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import { useStoreSelector } from '@/lib/use-session-slice'
import { machineLinkLiveNow, useMachineLinkCheck } from '@/store/machine-status'
import { $botChatUnreadOwners, ownerUnreadId } from '@/store/session-unread'

interface Owner {
  connectionId: string
  profile: string
  marker: string
  unread: boolean
}

// Only a unique roster binding counts. Never infer a Bot Chat from a recent session, a
// profile alias or the focused gateway. Compression rotates the tip, not this root.
function markerFor(connectionId: string, profile: string) {
  const matches = $botChatUnreadOwners
    .get()
    .filter(chat => chat.connectionId === connectionId && chat.profile === profile)
  const root = matches.length === 1 ? matches[0].id : null
  return typeof root === 'string' && root.trim() && profile.trim() && connectionId.trim()
    ? ownerUnreadId(root, profile, connectionId)
    : null
}

function normalize(value: AgentDecoration | null): AgentDecoration | null {
  if (!value) {
    return null
  }
  const { target, tint, intensity = 1, pulseMs } = value
  if (target !== 'fill' && target !== 'border' && target !== 'avatar') {
    return null
  }
  if (typeof tint !== 'string' || !/^#[\da-f]{6}$/i.test(tint) || !Number.isFinite(intensity)) {
    return null
  }
  return {
    target,
    tint,
    intensity: Math.min(1, Math.max(0, intensity)),
    pulseMs: pulseMs && Number.isFinite(pulseMs) && pulseMs > 0 ? Math.max(750, Math.min(10000, pulseMs)) : undefined
  }
}

function Decoration({ connectionId, profile, marker, unread, item }: Owner & { item: Contribution }) {
  const [paint, setPaint] = useState<AgentDecoration | null>(null)
  // Reuse the heading's confirmed Bot Chat state. A bare finish marker can be a stopped turn.
  const last = useRef(unread)
  const notify = useRef<((next: boolean) => void) | undefined>(undefined)
  useLayoutEffect(() => {
    let active = true
    // Unregister can precede React cleanup in the same batch. Never deliver an
    // edge to a retired plugin, even if it immediately reuses the same id.
    const key = registry.registrationKey(item)
    const current = () =>
      active &&
      machineLinkLiveNow(connectionId) &&
      contributionById(registry.getArea(SIDEBAR_AGENT_DECORATION_AREA), item.id) === item &&
      registry.registrationKey(item) === key &&
      markerFor(connectionId, profile) === marker
    let handle: ReturnType<AgentDecorationContribution['attach']> | undefined
    const dispose = () => {
      if (!active) {
        return
      }
      active = false
      notify.current = undefined
      try {
        handle?.dispose()
      } catch {
        console.error('Agent decoration disposal failed', item.id)
      }
    }
    const fail = () => {
      dispose()
      setPaint(null)
      console.error('Agent decoration failed', item.id)
    }
    try {
      const data = item.data as AgentDecorationContribution
      handle = data.attach(Object.freeze({ connectionId, profile, unread: last.current }), value => {
        if (current()) {
          const next = normalize(value)
          setPaint(previous =>
            previous &&
            next &&
            previous.target === next.target &&
            previous.tint === next.tint &&
            previous.intensity === next.intensity &&
            previous.pulseMs === next.pulseMs
              ? previous
              : next
          )
        }
      })
      if (typeof handle?.onChange !== 'function' || typeof handle.dispose !== 'function') {
        fail()
      }
    } catch {
      fail()
    }
    if (!active) {
      return
    }
    notify.current = next => {
      if (!current()) {
        return
      }
      try {
        handle?.onChange(next)
      } catch {
        fail()
      }
    }
    return dispose
  }, [connectionId, profile, marker, item])
  useLayoutEffect(() => {
    if (last.current !== unread) {
      last.current = unread
      notify.current?.(unread)
    }
  }, [unread])

  if (!paint) {
    return null
  }
  return (
    <span
      aria-hidden="true"
      className="portal-agent-decoration"
      data-pulse={paint.pulseMs ? '' : undefined}
      data-target={paint.target}
      style={{
        color: paint.tint,
        opacity: paint.intensity,
        animationDuration: paint.pulseMs ? `${paint.pulseMs}ms` : undefined
      }}
    />
  )
}

function ConnectedDecorations({
  connectionId,
  profile,
  items,
  marker,
  unread
}: Owner & { items: readonly Contribution[] }) {
  const live = useMachineLinkCheck({ liveOnly: true })
  const bound = useStoreSelector($botChatUnreadOwners, () => markerFor(connectionId, profile))
  if (!bound || bound !== marker || !live(connectionId)) {
    return null
  }
  return items.map(item => (
    <Decoration
      connectionId={connectionId}
      item={item}
      key={`${registry.registrationKey(item)}:${marker}`}
      marker={marker}
      profile={profile}
      unread={unread}
    />
  ))
}

export function AgentDecorations(owner: Owner) {
  const items = useContributions(SIDEBAR_AGENT_DECORATION_AREA)
  return items.length ? <ConnectedDecorations {...owner} items={items} /> : null
}

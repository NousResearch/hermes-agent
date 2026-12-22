import { type RefObject, useCallback, useLayoutEffect, useMemo, useState } from 'react'

import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { CHAT_OVERLAY_AREA, ChatOverlayContext, type ChatOverlaySession } from '@/lib/chat-overlay'

import { overlayActions, overlayClearance, type OverlayElements } from './actions'
import { measureOverlay } from './geometry'

interface SlotProps {
  anchor: RefObject<HTMLElement | null>
  host: HTMLElement
  session: ChatOverlaySession
}

interface LayerProps extends SlotProps {
  items: readonly Contribution[]
}

type Geometry = NonNullable<ReturnType<typeof measureOverlay>>

interface EntryProps {
  createOwner: ReturnType<typeof overlayActions>
  render: NonNullable<Contribution['render']>
  reserve: ReturnType<typeof overlayClearance>
  state: ChatOverlaySession & Geometry
}

function Entry({ createOwner, render, reserve, state }: EntryProps) {
  const owner = useMemo(createOwner, [createOwner])
  useLayoutEffect(() => owner.mount(), [owner])
  // A pane split or drawer transition moves the floor without a window resize.
  useLayoutEffect(() => owner.cancelScatter, [owner, state.width, state.height, state.composer.top])
  const value = useMemo(() => ({ chat: { ...state, ...owner.actions }, reserve }), [state, owner, reserve])
  return (
    <ChatOverlayContext value={value}>
      <ContribRender render={render} />
    </ChatOverlayContext>
  )
}

function Layer({ elements, items, session }: Omit<LayerProps, 'host' | 'anchor'> & { elements: OverlayElements }) {
  const { bounds, dock, input } = elements
  const [geometry, setGeometry] = useState<Geometry | null>(null)
  const createOwner = useMemo(() => overlayActions(elements), [elements])
  const reserve = useMemo(() => overlayClearance(bounds), [bounds])
  const measure = useCallback(() => setGeometry(measureOverlay(bounds, dock, input)), [bounds, dock, input])
  useResizeObserver(measure, { current: bounds }, { current: dock }, { current: input })
  useLayoutEffect(() => {
    const observer = new MutationObserver(measure)
    observer.observe(dock, { attributeFilter: ['data-thread-scrolled-up'] })
    observer.observe(elements.surface, { attributeFilter: ['data-chat-empty-owned', 'data-chat-landing'] })
    return () => observer.disconnect()
  }, [dock, elements.surface, measure])
  if (!geometry) {
    return null
  }
  const state = { ...session, ...geometry }
  return (
    <div
      className="pointer-events-none absolute z-31 overflow-hidden contain-[layout_paint]"
      data-slot="chat-overlay"
      style={{ top: bounds.offsetTop, left: bounds.offsetLeft, width: geometry.width, height: geometry.height }}
    >
      {items.map(
        item =>
          item.render && (
            <ContribBoundary id={item.id} key={registry.registrationKey(item)} variant="chip">
              <Entry createOwner={createOwner} render={item.render} reserve={reserve} state={state} />
            </ContribBoundary>
          )
      )}
    </div>
  )
}

/** The portal host belongs to this pane. Suspense may initially show only the
 * fallback. Watch its direct children, never streaming messages or draft edits. */
function DockedLayer({ anchor, host, items, session }: LayerProps) {
  const [elements, setElements] = useState<OverlayElements | null>(null)
  useLayoutEffect(() => {
    const surface = anchor.current?.closest<HTMLElement>('[data-chat-surface]')
    const bounds = surface?.querySelector<HTMLElement>('[data-slot="composer-bounds"]')
    if (!surface || !bounds) {
      return
    }
    const attach = () => {
      const dock = host.querySelector<HTMLElement>('[data-slot="composer-dock"]')
      const input = dock?.querySelector<HTMLElement>('[data-slot="composer-surface"]')
      if (!dock || !input) {
        setElements(null)
        return
      }
      setElements(previous =>
        previous?.input === input && previous.dock === dock ? previous : { bounds, dock, input, surface }
      )
    }
    attach()
    const observer = new MutationObserver(attach)
    observer.observe(host, { childList: true })
    return () => observer.disconnect()
  }, [anchor, host])
  return elements && <Layer elements={elements} items={items} session={session} />
}

export function ChatOverlaySlot(props: SlotProps) {
  const items = useContributions(CHAT_OVERLAY_AREA)
  return items.length ? <DockedLayer {...props} items={items} /> : null
}

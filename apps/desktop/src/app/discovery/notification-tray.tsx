import './discovery.css'

import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { $firstTimeSplashReopenable, reopenFirstTimeSplash } from '@/store/first-time-splash'
import {
  $pendingTrayNoticeExperiment,
  clearFailedFreeTierNoticeExperiments,
  evaluateFreeTierNoticeExperiments
} from '@/store/free-tier-notices'
import { $globalNavEffectiveWidth, globalNavProgress } from '@/store/global-nav'
import { $renameSplashReopenable, reopenRenameSplash } from '@/store/rename-splash'

import { $widthClass } from '../redesign/breakpoints'
import { useRailMenuCollisionPadding } from '../redesign/portal-status-menu'
import { NEW_CHAT_ROUTE } from '../routes'

import { useDiscoveryCopy } from './discovery-copy'
import { notificationTray, TrayItemClearContext } from './tray-items'

const NOTHING_UNSEEN: ReadonlySet<string> = new Set()

/**
 * The rail's bell and its tray (Figma E6 18677:29931, as a popover): what the app has to tell you,
 * one row per item of the registry (tray-items.tsx) in one card, then the introduction's way back
 * and Mark all read. A dot on the bell while an item has news you have not seen; opening the tray
 * sees it, and the rows that were new say so until it closes or Mark all read clears them.
 */
export function NotificationBell() {
  const copy = useDiscoveryCopy()
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const listed = useStore(notificationTray.$listed)
  const unseen = useStore(notificationTray.$unseen)
  const renameReopenable = useStore($renameSplashReopenable)
  const firstTimeReopenable = useStore($firstTimeSplashReopenable)
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact
  const [open, setOpen] = useState(false)
  const [newOnOpen, setNewOnOpen] = useState(NOTHING_UNSEEN)
  const collisionPadding = useRailMenuCollisionPadding()
  useEffect(() => setOpen(false), [pathname, search])
  const pendingTrayExperiment = useStore($pendingTrayNoticeExperiment)
  useEffect(() => {
    if (open && pendingTrayExperiment) {
      void evaluateFreeTierNoticeExperiments('tray')
    }
  }, [open, pendingTrayExperiment])
  // Gated tray notices can resolve while the popover is already open: mark them seen
  // and keep their "New" badge visible until the popover closes.
  useEffect(() => {
    if (!open || unseen.size === 0) {
      return
    }

    setNewOnOpen(prev => {
      const merged = new Set(prev)

      for (const id of unseen) {
        merged.add(id)
      }

      return merged
    })
    notificationTray.markAllSeen()
  }, [open, unseen])
  // A card that takes the person elsewhere (the splash, an update) keeps focus there on close.
  const handedOff = useRef(false)
  const trayRef = useRef<HTMLDivElement>(null)

  const handOff = () => {
    handedOff.current = true
    setOpen(false)
  }

  const onOpenChange = (next: boolean) => {
    if (next) {
      clearFailedFreeTierNoticeExperiments()
      setNewOnOpen(notificationTray.$unseen.get())
      notificationTray.markAllSeen()
    }

    setOpen(next)
  }
  // The row leaves with its ×, which held focus: the tray takes it, so the keyboard stays inside.
  const clearItem = (id: string) => {
    notificationTray.clear(id)
    trayRef.current?.focus({ preventScroll: true })
  }

  const hasNews = unseen.size > 0
  const hasUnseenListed = listed.some(({ id }) => newOnOpen.has(id))
  // leaves this button, so a dismissal never strands the person without the introduction. A
  // returning user gets the rename splash, a newcomer the first-time one; the two are mutually
  // exclusive, so whichever the ledger can reopen is the one this opens.
  const openIntroduction = renameReopenable
    ? reopenRenameSplash
    : firstTimeReopenable
      ? reopenFirstTimeSplash
      : null

  const trigger = (
    <button
      aria-description={hasNews ? copy.tray.unseen : undefined}
      aria-label={copy.tray.title}
      className="portal-nav-row"
      data-nav-spot="notifications"
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        <Codicon name="bell" />
        {hasNews && <span aria-hidden data-slot="rail-alert" data-tone="news" />}
      </span>
      <span className="portal-nav-row-label">{copy.tray.title}</span>
      {unseen.size > 0 && (
        <span aria-hidden className="portal-nav-row-count" data-slot="nav-unread-count">
          {unseen.size}
        </span>
      )}
    </button>
  )

  return (
    <Popover onOpenChange={onOpenChange} open={open}>
      <Tip disabled={!collapsed} label={copy.tray.title} placement="left-rail">
        <PopoverTrigger asChild>{trigger}</PopoverTrigger>
      </Tip>
      <PopoverContent
        align="end"
        aria-label={copy.tray.title}
        className="portal-rail-popover discovery-tray"
        collisionPadding={collisionPadding}
        data-slot="notification-tray"
        onCloseAutoFocus={event => {
          if (handedOff.current) {
            handedOff.current = false
            event.preventDefault()
          }
        }}
        ref={trayRef}
        side="right"
        sideOffset={0}
        tabIndex={-1}
        variant="menu"
      >
        <h2 className="discovery-tray-title">{copy.tray.heading}</h2>
        {listed.length === 0 ? (
          <p className="discovery-tray-empty">{copy.tray.empty}</p>
        ) : (
          <ul className="discovery-welcome-card discovery-tray-items">
            {listed.map(({ Card, id }) => (
              <li key={id}>
                <TrayItemClearContext value={() => clearItem(id)}>
                  <Card close={handOff} dismiss={() => setOpen(false)} unseen={newOnOpen.has(id)} />
                </TrayItemClearContext>
              </li>
            ))}
          </ul>
        )}
        {(openIntroduction || hasUnseenListed) && (
          <div className="discovery-welcome-actions">
            {hasUnseenListed && (
              <Button
                onClick={() => setNewOnOpen(NOTHING_UNSEEN)}
                variant="secondary"
              >
                {copy.tray.markAllRead}
              </Button>
            )}
            {openIntroduction && (
              <Button
                className="discovery-welcome-action"
                onClick={() => {
                  handOff()
                  openIntroduction()
                  navigate(NEW_CHAT_ROUTE)
                }}
              >
                {copy.tray.openIntroduction}
              </Button>
            )}
          </div>
        )}
        <p className="discovery-welcome-footnote">{copy.tray.footnote}</p>
      </PopoverContent>
    </Popover>
  )
}

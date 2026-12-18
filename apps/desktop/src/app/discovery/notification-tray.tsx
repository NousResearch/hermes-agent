import './discovery.css'

import { useStore } from '@nanostores/react'
import { type UIEvent, useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { HOVERABLE_TIP_DELAY_MS, Tip } from '@/components/ui/tooltip'
import { X } from '@/lib/icons'
import { $editorialListed, $editorialUnseen, markAllEditorialSeen } from '@/store/editorial-notices'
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
import { EditorialTrayCard, notificationTray, TrayItemClearContext, TrayItemReadContext, TrayTipContext } from './tray-items'

const NOTHING_UNSEEN: ReadonlySet<string> = new Set()

/** The header ×'s tooltip, in the one-open-tip ledger the tray shares with its cards. */
const CLOSE_TRAY_TIP = 'close-tray'

/** The header's unread count: a 12px rounded rectangle beside the title, hidden at zero. */
const unreadCount = (ids: readonly string[], unseen: ReadonlySet<string>) =>
  ids.reduce((count, id) => (unseen.has(id) ? count + 1 : count), 0)

/**
 * The rail's bell and its tray (Figma E6 18677:29931, as a popover): what the app has to tell you,
 * grouped under App updates and From Hermes, then the undismissed count and Mark all read. A dot on
 * the bell while something is unread. Opening the tray does not mark anything read: an entry is
 * read only when its action runs or Mark all read is pressed.
 */
export function NotificationBell() {
  const copy = useDiscoveryCopy()
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const listed = useStore(notificationTray.$listed)
  const unseen = useStore(notificationTray.$unseen)
  const editorial = useStore($editorialListed)
  const editorialUnseen = useStore($editorialUnseen)
  const renameReopenable = useStore($renameSplashReopenable)
  const firstTimeReopenable = useStore($firstTimeSplashReopenable)
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact
  const [open, setOpen] = useState(false)
  const [newOnOpen, setNewOnOpen] = useState<ReadonlySet<string>>(NOTHING_UNSEEN)
  const [veil, setVeil] = useState(0)
  const [announcement, setAnnouncement] = useState('')
  // One tooltip at a time across the whole tray: the header's × and every card's × share this
  // ledger, so Escape can close whichever is open before the popover sees the key.
  const [openTip, setOpenTip] = useState<null | string>(null)
  const collisionPadding = useRailMenuCollisionPadding()
  useEffect(() => setOpen(false), [pathname, search])
  const pendingTrayExperiment = useStore($pendingTrayNoticeExperiment)
  useEffect(() => {
    if (open && pendingTrayExperiment) {
      void evaluateFreeTierNoticeExperiments('tray')
    }
  }, [open, pendingTrayExperiment])
  // Notices can resolve while the popover is already open: they join this opening's unread snapshot
  // so a card never dims under the pointer just because the tray re-rendered. Nothing is marked seen.
  useEffect(() => {
    if (!open) {
      return
    }

    setNewOnOpen(prev => {
      const merged = new Set(prev)

      for (const id of unseen) {
        merged.add(id)
      }

      for (const id of editorialUnseen) {
        merged.add(id)
      }

      return merged.size === prev.size ? prev : merged
    })
  }, [open, unseen, editorialUnseen])
  // Escape closes whichever tip is open (the header's or a card's) before the tray. Radix
  // dismisses only the highest layer, but its listener sits on the document capture phase; this
  // one runs on window first, so a tip-open Escape never reaches the popover underneath.
  useEffect(() => {
    if (!open || openTip === null) {
      return
    }

    const closeTipFirst = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      setOpenTip(null)
    }

    window.addEventListener('keydown', closeTipFirst, { capture: true })

    return () => window.removeEventListener('keydown', closeTipFirst, { capture: true })
  }, [open, openTip])
  // A card that takes the person elsewhere (the splash, an update) keeps focus there on close.
  const handedOff = useRef(false)
  const trayRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLDivElement>(null)

  const closeTray = () => {
    setOpenTip(null)
    setOpen(false)
  }

  const handOff = () => {
    handedOff.current = true
    closeTray()
  }

  const onOpenChange = (next: boolean) => {
    if (next) {
      clearFailedFreeTierNoticeExperiments()
      setNewOnOpen(new Set([...notificationTray.$unseen.get(), ...$editorialUnseen.get()]))
      // Every opening starts with a clean slate, so the same count reached again is announced
      // again by the live region instead of reading as unchanged text.
      setAnnouncement('')
      setVeil(0)
    } else {
      setOpenTip(null)
    }

    setOpen(next)
  }

  const afterDismiss = (remaining: number) => {
    setAnnouncement(copy.tray.notifications(remaining))
    // The × left with its card: the list takes focus so the keyboard stays inside the tray.
    listRef.current?.focus({ preventScroll: true })
  }

  // A row's action reads only that row: it leaves this opening's unread snapshot so the card
  // demotes where it stands, while its neighbours keep whatever they had.
  const readOnOpen = (id: string) => {
    setNewOnOpen(prev => {
      if (!prev.has(id)) {
        return prev
      }

      const next = new Set(prev)
      next.delete(id)

      return next
    })
  }

  const hasNews = unseen.size > 0 || editorialUnseen.size > 0
  const total = listed.length + editorial.length

  // The row leaves with its ×, which held focus: the tray takes it, so the keyboard stays inside.
  const clearItem = (id: string) => {
    notificationTray.clear(id)
    afterDismiss(Math.max(0, total - 1))
  }

  const markAllRead = () => {
    notificationTray.markAllSeen()
    markAllEditorialSeen()
    setNewOnOpen(NOTHING_UNSEEN)
  }

  const onScroll = (event: UIEvent<HTMLDivElement>) => {
    setVeil(Math.min(1, event.currentTarget.scrollTop / 24))
  }

  const unread = unreadCount(
    listed.map(({ id }) => id),
    newOnOpen
  ) + unreadCount(
    editorial.map(({ id }) => id),
    newOnOpen
  )
  // The introduction stays one click away even after its row is cleared: the way back must never
  // leave this button. A returning user gets the rename splash, a newcomer the first-time one; the
  // two are mutually exclusive, so whichever the ledger can reopen is the one this opens.
  const openIntroduction = renameReopenable
    ? reopenRenameSplash
    : firstTimeReopenable
      ? reopenFirstTimeSplash
      : null

  const groups = (['app-updates', 'from-hermes'] as const).flatMap(section => {
    const native = listed.filter(item => item.section === section)
    const editorialCards = editorial.filter(notice => (notice.section ?? 'from-hermes') === section)

    return native.length > 0 || editorialCards.length > 0 ? [{ editorial: editorialCards, native, section }] : []
  })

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
      {hasNews && (
        <span aria-hidden className="portal-nav-row-count" data-slot="nav-unread-count">
          {unseen.size + editorialUnseen.size}
        </span>
      )}
    </button>
  )

  return (
    <TrayTipContext value={{ openId: openTip, setOpenId: setOpenTip }}>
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
          <div aria-hidden className="discovery-tray-wing" data-slot="tray-wing" />
          <div aria-hidden className="discovery-tray-grain" data-slot="tray-grain" />
          <header className="discovery-tray-header">
            <div className="discovery-tray-heading">
              <h2 className="discovery-tray-title">{copy.tray.title}</h2>
              {unread > 0 && (
                <span className="discovery-tray-count" data-slot="tray-unread-count">
                  {unread}
                </span>
              )}
            </div>
            <Tip
              delayDuration={HOVERABLE_TIP_DELAY_MS}
              label={copy.tray.closeTray}
              onOpenChange={next => setOpenTip(next ? CLOSE_TRAY_TIP : null)}
              open={openTip === CLOSE_TRAY_TIP}
              placement="control"
            >
              <Button
                aria-label={copy.tray.closeTray}
                className="discovery-tray-close"
                onClick={closeTray}
                size="icon-compact"
                variant="ghost"
              >
                <X />
              </Button>
            </Tip>
          </header>
          <div className="discovery-tray-body">
            <div aria-hidden className="discovery-tray-veil" data-slot="tray-scroll-veil" style={{ opacity: veil }} />
            <div
              className="discovery-tray-scroll"
              data-slot="tray-scroll"
              onScroll={onScroll}
              ref={listRef}
              tabIndex={-1}
            >
              {total === 0 ? (
                <p className="discovery-tray-empty">{copy.tray.empty}</p>
              ) : (
                groups.map(({ editorial: editorialCards, native, section }) => (
                  <section className="discovery-tray-section" data-section={section} key={section}>
                    <h3 className="discovery-tray-section-title">
                      {section === 'app-updates' ? copy.tray.appUpdates : copy.tray.fromHermes}
                    </h3>
                    <ul className="discovery-tray-items">
                      {native.map(({ Card, id }) => (
                        <li key={id}>
                          <TrayItemClearContext value={() => clearItem(id)}>
                            <TrayItemReadContext
                              value={() => {
                                notificationTray.markItemSeen(id)
                                readOnOpen(id)
                              }}
                            >
                              <Card close={handOff} dismiss={closeTray} unseen={newOnOpen.has(id)} />
                            </TrayItemReadContext>
                          </TrayItemClearContext>
                        </li>
                      ))}
                      {editorialCards.map(notice => (
                        <li key={notice.id}>
                          <EditorialTrayCard
                            notice={notice}
                            onDismiss={() => afterDismiss(Math.max(0, total - 1))}
                            onRead={() => readOnOpen(notice.id)}
                            unseen={newOnOpen.has(notice.id)}
                          />
                        </li>
                      ))}
                    </ul>
                  </section>
                ))
              )}
            </div>
          </div>
          {openIntroduction && (
            <div className="discovery-tray-recovery">
              <Button
                onClick={() => {
                  handOff()
                  openIntroduction()
                  void navigate(NEW_CHAT_ROUTE)
                }}
                size="inline"
                variant="text"
              >
                {copy.tray.openIntroduction}
              </Button>
            </div>
          )}
          <footer className="discovery-tray-footer">
            <span className="discovery-tray-total">{copy.tray.notifications(total)}</span>
            <Button
              className="discovery-tray-mark-all"
              disabled={unread === 0}
              onClick={markAllRead}
              size="inline"
              variant="text"
            >
              {copy.tray.markAllRead}
            </Button>
          </footer>
          <p aria-live="polite" className="sr-only" data-slot="tray-announcer">
            {announcement}
          </p>
        </PopoverContent>
      </Popover>
    </TrayTipContext>
  )
}

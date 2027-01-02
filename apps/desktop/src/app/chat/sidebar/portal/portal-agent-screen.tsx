import { Codicon, host } from '@hermes/plugin-sdk'
import { useEffect, useMemo, useRef, useState } from 'react'

import { togglePaneReveal } from '@/components/pane-shell'
import { Button } from '@/components/ui/button'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { RowButton } from '@/components/ui/row-button'
import { useStoreSelector } from '@/lib/use-session-slice'
import { withTimeout } from '@/lib/with-timeout'
import { $lastRoster, botSelectionKey } from '@/plugins/hermes-bots/data'
import { botsText, useBots } from '@/plugins/hermes-bots/i18n'
import { displayRequest, type DisplayThumbnail } from '@/plugins/hermes-bots/screen-connection'
import { ScreenHero } from '@/plugins/hermes-bots/screen-hero'
import { openBotScreen, startBotScreen } from '@/plugins/hermes-bots/screen-open'
import {
  type PortalTone,
  screenBotOwnFirst,
  screenTonePhrase,
  useScreenPortalState
} from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { notifyError } from '@/store/notifications'

import { useBotModeLoaded } from '../simplified-bot-chat-row'
import { useRestingHover } from '../use-resting-hover'
import type { SimplifiedAgent } from '../use-simplified-agents'
interface AgentScreen {
  /** The roster row the screen's state is read for, and the one opening it opens. */
  bot: RosterRow
  tone: PortalTone
  /** Where the screen stands, in the plugin's own words; none where it cannot exist. */
  says?: string
  /** For a running screen, the short word for who holds it. */
  holder?: string
  /** Installed, off, and nothing for the person to settle first (a blocker, a pending image switch). */
  canStart: boolean
  /** Opens the Screen; resolves to whether it did (a failure is reported, not thrown). */
  open: () => Promise<boolean>
}

/** Whether this app can open a Screen at all (an older Desktop cannot; the plugin then says so). */
const screenOpens = () => typeof host.openWorkspace === 'function'

/** Open an agent's Screen: the plugin's Open Screen for that agent's own row, under the profile its
 *  machine serves it from. Looking that up can fail (an agent that is gone, a machine that does not
 *  answer): the failure is said, and the caller learns nothing opened. */
export async function openAgentScreen(connectionId: null | string, profile: string): Promise<boolean> {
  try {
    const machine = connectionId ?? 'local'
    const served = (await host.profileRoutes()).find(route => route.connectionId === machine && route.profile === profile)
    const bot = screenBotOwnFirst({ connectionId, profile }, $lastRoster.get())

    openBotScreen(served ? { ...bot, targetProfile: served.targetProfile || served.profile } : bot, null)

    return screenOpens()
  } catch (error) {
    notifyError(error, botsText().screen.menu)

    return false
  }
}

/** The roster row an agent's Screen stands on (the plugin's own-row-first resolver, which its
 *  palette action uses too). The same object while the agent's own row is: every other agent's news
 *  replaces the roster too. */
export function useScreenBot(connectionId: null | string, profile: string): RosterRow {
  const listed = useStoreSelector($lastRoster, roster => {
    const bot = screenBotOwnFirst({ connectionId, profile }, roster)

    return roster.includes(bot) ? bot : null
  })

  return useMemo(() => listed ?? screenBotOwnFirst({ connectionId, profile }, []), [connectionId, listed, profile])
}

/** One agent's Screen (Bot Mode: its own desktop), from the plugin's state for it. Mounting this
 *  reads that agent's screen status once, then follows pushed events: call it only for an agent of
 *  the window's own machine, and only while Bot Mode is loaded. */
export function useAgentScreen(connectionId: null | string, profile: string): AgentScreen {
  const b = useBots()
  const bot = useScreenBot(connectionId, profile)
  const { status, tone } = useScreenPortalState(bot)
  const { phrase, holder } = screenTonePhrase(b, tone)
  const canStart = tone === 'off' && !status?.blocker && !status?.image_switch

  return { bot, tone, says: phrase, holder, canStart, open: () => openAgentScreen(connectionId, profile) }
}

/** The row's mark, in a chat row's own states: the agent at work on its screen, or someone holding it. */
const MARK: Partial<Record<PortalTone, 'needs-input' | 'working'>> = {
  live: 'working',
  human: 'needs-input',
  other: 'needs-input'
}

/** An agent's live Screen as a row under its card while the screen is running: who holds it, and a
 *  click opens it. No row otherwise; the agent's menu opens a Screen that is stopped or not
 *  installed. */
export function AgentScreenRow({ agent }: { agent: SimplifiedAgent }) {
  const screen = useAgentScreen(agent.connectionId, agent.profile)
  const mark = MARK[screen.tone]

  // The row and its preview card are one component that exists only while the screen runs, so a
  // card left open when the screen stops is gone with it, not waiting for the next run.
  return mark ? <LiveScreenRow mark={mark} screen={screen} /> : null
}

function LiveScreenRow({ mark, screen }: { mark: 'needs-input' | 'working'; screen: AgentScreen }) {
  const b = useBots()
  const { bot, says, holder, open } = screen
  const preview = useRestingHover()
  const row = useRef<HTMLDivElement>(null)
  const card = useRef<HTMLDivElement>(null)

  return (
    <div className="portal-agent-sessions portal-agent-screen">
      <div className="portal-session-item">
        {/* The row opens the Screen; resting on it, or reaching it by keyboard, shows the screen
            itself beside it. The picture is mounted, and asked for, only while that card is up. */}
        <Popover onOpenChange={next => !next && preview.close()} open={preview.open !== null}>
          <PopoverAnchor asChild>
            <div className="portal-session-row" ref={row} {...preview.hoverHandlers}>
              <span aria-hidden className="portal-row-mark" data-state={mark}>
                <span>
                  <span />
                </span>
              </span>
              {/* The mark says agent or person; the meta names which, in a word. The phrase is the name. */}
              <RowButton
                aria-label={`${b.screen.portalTitle}: ${says}`}
                className="portal-session-open"
                // Focus going into the card (a press on its picture) is not leaving it.
                onBlur={event => !card.current?.contains(event.relatedTarget) && preview.close()}
                onClick={() => {
                  preview.close()
                  togglePaneReveal('sessions', 'close')
                  void open()
                }}
                // Only focus the keyboard brought: a click, or the window coming back to the front,
                // also focuses the row and is not a request to look.
                onFocus={event => event.target.matches(':focus-visible') && preview.setOpen('click')}
                onKeyDown={event => event.key === 'Escape' && preview.close()}
              >
                <span className="portal-session-title">{b.screen.portalTitle}</span>
              </RowButton>
              <span aria-hidden className="portal-session-meta">
                {holder}
              </span>
            </div>
          </PopoverAnchor>
          <PopoverContent
            align="start"
            aria-label={`${b.screen.portalTitle}: ${says}`}
            className="portal-screen-preview"
            // A press on the picture opens the Screen: the look is over, however the card was opened.
            onClick={preview.close}
            // Looking is not moving: focus stays on the row, opening and closing.
            onCloseAutoFocus={event => event.preventDefault()}
            // The row is the card's own anchor, not somewhere else: it decides when the card goes.
            onInteractOutside={event => row.current?.contains(event.target as Node) && event.preventDefault()}
            onOpenAutoFocus={event => event.preventDefault()}
            ref={card}
            side="right"
            {...preview.hoverHandlers}
          >
            <ScreenHero bot={bot} />
          </PopoverContent>
        </Popover>
      </div>
    </div>
  )
}

/** The agent's screen itself: the plugin's live thumbnail (a frame every few seconds while it is on
 *  screen, none once it is gone), for a screen that is running. Mount it only then: it draws its own
 *  placeholders otherwise. Its click opens the Screen over the window; `onOpened` hears that click,
 *  and only when a Screen could open. */
export function AgentScreenThumbnail({ bot, onOpened }: { bot: RosterRow; onOpened: () => void }) {
  return (
    // The thumbnail is the control; this only hears its click on the way up.
    <div className="portal-agent-screen-thumbnail" onClick={() => screenOpens() && onOpened()} role="presentation">
      <ScreenHero bot={bot} />
    </div>
  )
}

/** The last screengrab each bot's Overview has shown, keyed by roster identity. A stopped screen
 *  cannot be grabbed (the gateway answers null), so the picture the pane already had stays up,
 *  dimmed, as the bot's last seen desktop. Bounded: a long session visits a handful of bots, not
 *  every bot it ever opened. */
const lastScreengrabs = new Map<string, string>()
const LAST_SCREENGRABS = 8
interface Screengrab {
  key: string
  url: null | string
}

/** Forget every cached frame. Tests and a profile switch call this; the cache is per window. */
export function resetLastScreengrabs(): void {
  lastScreengrabs.clear()
}

function rememberScreengrab(key: string, dataUrl: string) {
  lastScreengrabs.delete(key)
  lastScreengrabs.set(key, dataUrl)

  while (lastScreengrabs.size > LAST_SCREENGRABS) {
    const oldest = lastScreengrabs.keys().next().value

    if (oldest !== undefined) {
      lastScreengrabs.delete(oldest)
    } else {
      break
    }
  }
}

/** The bot's most recent screengrab. A running screen is grabbed once per state change, not on a
 *  timer: the Overview is a still preview, and the interactive Screen tab beside it is where the
 *  live desktop belongs. A screen that stops keeps the frame it had. The rendered frame is looked
 *  up by the CURRENT key, so a bot switch never paints the previous bot's desktop for a frame. */
function useLastScreengrab(bot: RosterRow, running: boolean): null | string {
  const key = botSelectionKey(bot)
  const [grab, setGrab] = useState<Screengrab>(() => ({ key, url: lastScreengrabs.get(key) ?? null }))

  useEffect(() => {
    const cached = lastScreengrabs.get(key) ?? null

    setGrab(current => (current.key === key && current.url === cached ? current : { key, url: cached }))

    if (!running) {
      return
    }

    let cancel = false

    void displayRequest<DisplayThumbnail>(bot, 'display.thumbnail')
      .then(result => {
        if (cancel || !result.data_url) {
          return
        }

        rememberScreengrab(key, result.data_url)
        setGrab({ key, url: result.data_url })
      })
      .catch(() => {
        // A frame that cannot be read leaves the last seen picture up, exactly as the tile did.
      })

    return () => {
      cancel = true
    }
  }, [bot, key, running])

  return grab.key === key ? grab.url : (lastScreengrabs.get(key) ?? null)
}

/** Starting a desktop session can take a while on a cold machine; past this it is not coming. */
const START_SCREEN_TIMEOUT_MS = 60_000

/** Start an agent's screen from a page: one request at a time (a press after the wait ran out waits on the one still
 *  out), its failure said, under `label`, only while the page is still shown. */
export function useStartScreen(bot: RosterRow, profile: string, label: string) {
  const b = useBots()
  const page = useRef({ shown: true })
  const request = useRef<Promise<void> | null>(null)
  const [starting, setStarting] = useState(false)

  useEffect(() => {
    const state = page.current

    state.shown = true

    return () => {
      state.shown = false
    }
  }, [])

  const start = async () => {
    setStarting(true)
    request.current ??= startBotScreen(bot).finally(() => {
      request.current = null
    })

    try {
      await withTimeout(request.current, START_SCREEN_TIMEOUT_MS, b.bot.openReasonTimeout(profile))
    } catch (error) {
      if (page.current.shown) {
        notifyError(error, label)
      }
    } finally {
      setStarting(false)
    }
  }

  return { start, starting }
}

/** The still last-screengrab preview for the right-hand Overview pane (HADESK-442): as long as this
 *  agent has a screen (running or not), the pane shows the last picture it saw and says where the
 *  screen stands. Clicking the preview, or its heading, opens or focuses `<Bot> · Screen` over the
 *  window, where the desktop itself is interactive. */
export function OverviewAgentScreen({ connectionId, profile }: { connectionId: null | string; profile: string }) {
  const botMode = useBotModeLoaded()

  if (!botMode) {
    return null
  }

  // Keyed by agent: a Start still going for one agent never shows on the next one's picture.
  return <OverviewAgentScreenPreview connectionId={connectionId} key={`${connectionId}:${profile}`} profile={profile} />
}

function OverviewAgentScreenPreview({ connectionId, profile }: { connectionId: null | string; profile: string }) {
  const b = useBots()
  const screen = useAgentScreen(connectionId, profile)
  const running = screen.tone === 'live' || screen.tone === 'human' || screen.tone === 'other'
  const frame = useLastScreengrab(screen.bot, running)
  // A screen that is installed and off starts right here, the same way its Screen's card starts it; one with
  // something to settle first opens its Screen's card from the picture instead.
  const { start, starting } = useStartScreen(screen.bot, profile, b.screen.start)

  // Until the status settles, and for a host with no screen or a backend too old to have one,
  // there is nothing honest to preview and no Screen tab to open: no section.
  if (screen.tone === 'unknown' || screen.tone === 'unsupported' || screen.tone === 'unavailable') {
    return null
  }

  const caption = (() => {
    switch (screen.tone) {
      case 'live':
        return b.screen.portalWatching
      case 'human':
        return b.screen.portalYouControl
      case 'other':
        return b.screen.portalOtherControls
      case 'off':
        return b.screen.heroStopped
      case 'missing':
        return b.screen.heroNotInstalled
      default:
        return b.screen.heroConnecting
    }
  })()
  const dot = running ? screen.tone : 'idle'

  return (
    <section className="portal-overview-section" data-section="screen" data-tone={screen.tone}>
      <h3 className="portal-overview-section-label">
        <button className="portal-overview-heading-link" onClick={() => void screen.open()} type="button">
          {b.screen.portalTitle}
          <span aria-hidden className="portal-overview-chevron">
            ›
          </span>
        </button>
      </h3>
      <div className="portal-overview-screen">
        <div className="portal-overview-screen-frame">
          <button
            aria-label={`${b.screen.portalTitle}: ${caption}`}
            className="portal-overview-screen-preview"
            onClick={() => void screen.open()}
            type="button"
          >
            {frame ? (
              <img alt="" data-seen={running ? 'live' : 'last'} draggable={false} src={frame} />
            ) : (
              <span className="portal-overview-screen-placeholder">
                <Codicon name={screen.tone === 'missing' ? 'cloud-download' : 'device-desktop'} />
              </span>
            )}
          </button>
          {screen.canStart ? (
            // The wrapper takes a press on the disabled button while it starts, so it never reaches the picture.
            <span className="portal-overview-screen-start">
              <Button disabled={starting} onClick={() => void start()} size="sm">
                {starting ? <GlyphSpinner /> : <Codicon name="play" />}
                {b.screen.start}
              </Button>
            </span>
          ) : null}
        </div>
        <p className="portal-overview-screen-caption">
          <span aria-hidden className="portal-overview-screen-dot" data-status={dot} />
          <span>{caption}</span>
        </p>
      </div>
    </section>
  )
}

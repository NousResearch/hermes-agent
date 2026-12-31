/**
 * What the user can ask of the page in a Browser pane while it has the focus:
 * its keys, its right-click entries and its own Print button.
 *
 * Keys arrive from main only when the page left them alone
 * (electron/preview-guest-keys.ts). Which key does what comes from the app's
 * shortcuts, with the user's changes; the few that have no app action are the
 * `browser.*` rows of the shortcuts panel.
 */

import { type RefObject, useCallback, useEffect, useRef } from 'react'

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { focusedGuestGroupId } from '@/components/pane-shell/tree/focused-guest'
import { cycleTreeTabInFocusedZone } from '@/components/pane-shell/tree/tab-zone-target'
import { translateNow } from '@/i18n'
import { downloadBlob } from '@/lib/download'
import { openExternalLink } from '@/lib/external-link'
import { KEYBIND_READONLY } from '@/lib/keybinds/actions'
import { canonicalizeCombo, comboFromEvent } from '@/lib/keybinds/combo'
import { dispatchableActions } from '@/lib/keybinds/composer-owned'
import { runBuiltinAction } from '@/lib/keybinds/plugin-actions'
import { agentTouchedJustNow, noteUserTouch, userTouchedLast } from '@/lib/preview-touch'
import { noteBrowserPageIcon } from '@/store/browser-pages'
import { $comboIndex, isUserChord } from '@/store/keybinds'
import { $rightRailActiveTabId } from '@/store/layout'
import { notify, notifyError } from '@/store/notifications'
import { newBrowserTab } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { isBrowserWindow } from '@/store/windows'

import type { PageKey } from '../../../../electron/preview-guest-keys'
import type { PreviewPrintNotice, PrintAsker } from '../../../../electron/preview-guest-print'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'
import { PREVIEW_BROWSER_ATTR } from './preview-nav'

/** Mirrors `GUEST_PRINT_CHANNEL` in electron/preview-guest-keys.ts. */
const PAGE_PRINT_CHANNEL = 'preview-page-print'

type CommandedGuest = HTMLElement &
  OffscreenGuest & {
    canGoBack?: () => boolean
    canGoForward?: () => boolean
    downloadURL?: (url: string) => void
    getTitle?: () => string
    getURL?: () => string
    printToPDF?: (options: object) => Promise<Uint8Array>
  }

interface PageCommandOptions {
  goBack: () => unknown
  goForward: () => unknown
  onClose?: () => void
  reload: () => void
  /** A reload that may use what is still fresh in the cache. */
  reloadCached: () => void
  tabId?: string
  webviewRef: RefObject<CommandedGuest | null>
}

const isWebAddress = (url: string) => /^https?:/i.test(url)

const ADDRESS_FIELD = 'input[inputmode="url"]'

/** Puts the keyboard into a Browser tab once it is on screen: a page just brought to the front has none. */
function focusBrowserTab(tabId: null | string, selector: string, tries = 60): void {
  const found = tabId
    ? document.querySelector<HTMLElement>(`[${PREVIEW_BROWSER_ATTR}="${CSS.escape(tabId)}"] ${selector}`)
    : null

  if (found && !isElementInHiddenPane(found)) {
    found.focus()
  } else if (tabId && tries > 0) {
    requestAnimationFrame(() => focusBrowserTab(tabId, selector, tries - 1))
  }
}

function stepTab(direction: 1 | -1): void {
  const pane = cycleTreeTabInFocusedZone(direction, focusedGuestGroupId())

  if (pane?.startsWith(`${PREVIEW_TILE_PREFIX}:`)) {
    focusBrowserTab(pane.slice(PREVIEW_TILE_PREFIX.length + 1), 'webview')
  }
}

/** Only the whole page can become a PDF, not a frame of it that asks. */
function offerPrintElsewhere(url: string): void {
  notify({
    action: isWebAddress(url)
      ? { label: translateNow('contextMenu.link.openExternal'), onClick: () => openExternalLink(url) }
      : undefined,
    kind: 'info',
    message: translateNow('preview.web.printPart')
  })
}

/** Saves the page as a PDF through the app's download dialog. The system's print panel crashes the app
 *  on macOS (#101880), so no platform opens it. */
async function savePdf(webview: CommandedGuest, by: PrintAsker): Promise<void> {
  const id = guestId(webview) ?? -1
  const note = (notice: PreviewPrintNotice) => window.hermesDesktop?.notePreviewPrint?.(id, notice)

  // One at a time: this page's other dialog is still open (electron/preview-guest-print.ts).
  if ((await window.hermesDesktop?.startPreviewPrint?.(id, by)) === false) {
    return
  }

  try {
    const bytes = await webview.printToPDF!({
      pageSize: /-(?:CA|MX|US)$/.test(navigator.language) ? 'Letter' : 'A4',
      preferCSSPageSize: true
    })

    const title = webview.getTitle?.() ?? ''
    const name = title.replace(/[\s\\/:*?"<>|\p{Cc}]+/gu, ' ').trim().slice(0, 80)
    downloadBlob(new Blob([new Uint8Array(bytes)], { type: 'application/pdf' }), `${name || 'page'}.pdf`, url => note({ url }))
  } catch (error) {
    note('failed')
    notifyError(error, translateNow('preview.web.printFailed'))
  }
}

/** The app's own actions that a page answers, whatever keys they are on. */
const APP_ACTIONS: ReadonlySet<string> = new Set([
  'nav.back',
  'nav.forward',
  'session.newTab',
  'session.next',
  'session.prev',
  'view.closeTab',
  'view.reopenTab'
])

const ADDRESS_KEYS: ReadonlySet<string> = new Set(['browser.hardReload', 'browser.reload', 'nav.back', 'nav.forward'])

/** A popped-out Browser shows one page: it has no other tab to go to. */
const NEEDS_TABS: ReadonlySet<string> = new Set(['session.newTab', 'session.next', 'session.prev', 'view.reopenTab'])

const firstAction = (combo: string): string | undefined => dispatchableActions($comboIndex.get().get(combo) ?? [], false)[0]

/** The app action that the user gave `combo` to, if any. */
function userActionOn(combo: string): string | undefined {
  const action = firstAction(canonicalizeCombo(combo))

  return action && isUserChord(action, combo) ? action : undefined
}

/** Runs the app action the user gave `combo` to. False when they gave it to none. */
export function runUserChord(combo: string): boolean {
  const action = userActionOn(combo)

  return Boolean(action && runBuiltinAction(action))
}

const comboOf = (key: PageKey) => comboFromEvent(key as unknown as KeyboardEvent)

/** The page command a chord stands for, or undefined to leave the key alone. */
function commandForKey(key: PageKey): string | undefined {
  const combo = comboOf(key)
  const action = combo ? firstAction(combo) : undefined

  if (!combo || (action && APP_ACTIONS.has(action))) {
    // Main closes the tab for plain ⌘/Ctrl+W before the page hears of it.
    return action === 'view.closeTab' && combo === 'mod+w' ? undefined : action
  }

  return KEYBIND_READONLY.find(
    ({ id, keys }) => id.startsWith('browser.') && keys.some(chord => canonicalizeCombo(chord) === combo)
  )?.id
}

export function usePreviewPageCommands(options: PageCommandOptions) {
  const { tabId, webviewRef } = options
  const latest = useRef(options)
  latest.current = options

  const print = useCallback(() => {
    if (webviewRef.current) {
      void savePdf(webviewRef.current, 'user')
    }
  }, [webviewRef])

  const run = useCallback(
    (command: string) => {
      const commands: Record<string, () => unknown> = {
        'browser.address': () => focusBrowserTab(tabId ?? null, ADDRESS_FIELD),
        'browser.hardReload': () => latest.current.reload(),
        'browser.print': print,
        'browser.reload': () => latest.current.reloadCached(),
        'nav.back': () => latest.current.goBack(),
        'nav.forward': () => latest.current.goForward(),
        'session.newTab': () => {
          newBrowserTab()
          focusBrowserTab($rightRailActiveTabId.get(), ADDRESS_FIELD)
        },
        'session.next': () => stepTab(1),
        'session.prev': () => stepTab(-1),
        'view.closeTab': () => latest.current.onClose?.(),
        'view.reopenTab': () => {
          const before = $rightRailActiveTabId.get()
          runBuiltinAction('view.reopenTab')
          const after = $rightRailActiveTabId.get()

          // A chat or a tool that came back takes the keyboard itself.
          if (after !== before) {
            focusBrowserTab(after, 'webview')
          }
        }
      }

      if (tabId) {
        noteUserTouch(tabId)
      }

      if (!isBrowserWindow() || !NEEDS_TABS.has(command)) {
        commands[command]?.()
      }
    },
    [print, tabId]
  )

  useEffect(() => {
    const isOwn = (webContentsId: number) => guestId(webviewRef.current) === webContentsId

    const stopKeys = window.hermesDesktop?.onPreviewPageKey?.(({ webContentsId, ...key }) => {
      const command = isOwn(webContentsId) ? commandForKey(key) : undefined

      // The agent types through the same input as the user does.
      if (!command || (tabId && agentTouchedJustNow(tabId))) {
        return
      }

      // The user's own shortcut wins over a fixed row.
      if (APP_ACTIONS.has(command) || !runUserChord(comboOf(key) ?? '')) {
        run(command)
      }
    })

    const stopIcons = window.hermesDesktop?.onPreviewPageIcon?.(({ icon, webContentsId }) => {
      if (tabId && isOwn(webContentsId)) {
        noteBrowserPageIcon(tabId, icon)
      }
    })

    return () => {
      stopKeys?.()
      stopIcons?.()
    }
  }, [run, tabId, webviewRef])

  /** Listens to a new guest; returns the stop for its removal. */
  const watch = useCallback(
    (webview: CommandedGuest) => {
      const onMessage = (event: Event) => {
        const { args, channel } = event as Event & { args?: unknown[]; channel?: string }

        if (
          channel !== PAGE_PRINT_CHANNEL ||
          isElementInHiddenPane(webview) ||
          (tabId && (agentTouchedJustNow(tabId) || !userTouchedLast(tabId)))
        ) {
          return
        }

        // Main saw the user's press behind it.
        if (args?.[0] === true) {
          offerPrintElsewhere(webview.getURL?.() ?? '')
        } else {
          void savePdf(webview, args?.[1] === 'page' ? 'page' : 'self')
        }
      }

      webview.addEventListener('ipc-message', onMessage)

      return () => webview.removeEventListener('ipc-message', onMessage)
    },
    [tabId]
  )

  /** The page's own entries for its right-click menu, as things are now. */
  const menuFor = useCallback(
    (webview: CommandedGuest) => {
      const url = webview.getURL?.() ?? ''

      return {
        back: webview.canGoBack?.() ? () => void latest.current.goBack() : undefined,
        forward: webview.canGoForward?.() ? () => void latest.current.goForward() : undefined,
        print,
        reload: () => latest.current.reloadCached(),
        save: isWebAddress(url) ? () => webview.downloadURL?.(url) : undefined
      }
    },
    [print]
  )

  /** A key pressed in the address field: the few that act on the page, as in browsers. */
  const onAddressKey = useCallback(
    (key: PageKey) => {
      const command = commandForKey(key)
      // The user's own shortcut on this chord is the window's to run.
      const isForPage = command !== undefined && ADDRESS_KEYS.has(command) && (APP_ACTIONS.has(command) || !userActionOn(comboOf(key) ?? ''))

      if (isForPage) {
        run(command)
      }

      return isForPage
    },
    [run]
  )

  return { menuFor, onAddressKey, watch }
}

// Side-effect import: watches the turn edge so the overlay keeps a pulse while
// the model reasons. Lives here because the pane is what makes it reachable.
import './preview-mind'

import { useStore } from '@nanostores/react'
import type { ComponentProps } from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { requestComposerAttachImages, requestComposerFocus, requestComposerInsert } from '@/app/chat/composer/focus'
import { openGuestContextMenu } from '@/app/context-menu/store'
import { useRestoredFileRefresh } from '@/components/chat/file-history-button'
import { PreviewDocumentFrame } from '@/components/ui/preview-document-frame'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { hostHas } from '@/lib/host-capabilities'
import { isLoopbackPreviewUrl, openPreviewTargetInBrowser } from '@/lib/local-preview'
import { isRemoteGateway } from '@/lib/media'
import {
  addAnnotatePin,
  ANNOTATE_PILL_BG,
  ANNOTATE_PILL_FG,
  ANNOTATE_PILL_SEND,
  beginAnnotateMode,
  clearAnnotatePins,
  compactIdentity,
  emptyAnnotateSession,
  emptyAnnotateStack,
  endAnnotateMode,
  flushAnnotateStack
} from '@/lib/preview-annotate'
import { handoffPreviewAnnotateStack } from '@/lib/preview-annotate/handoff'
import { admitPreviewExternalUrl, PREVIEW_EXTERNAL_CHANNEL } from '@/lib/preview-external'
import { needsForward, reachablePreviewUrl, startGuestAt, tabAddressSource } from '@/lib/preview-reach'
import { noteTabOpened, noteUserTouch } from '@/lib/preview-touch'
import { cn } from '@/lib/utils'
import { noteBrowserPage } from '@/store/browser-pages'
import { recentPagesOwnerOfTab } from '@/store/browser-recents'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { notify, notifyError } from '@/store/notifications'
import {
  $previewServerRestart,
  $previewTabs,
  failPreviewServerRestart,
  popOutBrowserTab,
  type PreviewRenderMode,
  previewTabOwnerProfile,
  type PreviewTarget,
  setPreviewRenderMode
} from '@/store/preview'
import { currentSessionId, previewTabComposerTarget } from '@/store/preview-ownership'
import { $previewUblock, $previewUblockBlockedRequestCounts, loadPreviewUblock } from '@/store/preview-ublock'
import { $selectedStoredSessionId, knownSessionProfile, ownerLookupSessionRows } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { canOpenBrowserWindow, isBrowserWindow } from '@/store/windows'

import { isCertificateError, mayOpenUntrustedCertificate } from '../../../../electron/preview-certificate-policy'
import { previewPartitionForProfile } from '../../../../electron/preview-guest-throttle'

import { placeAnnotateCard, PreviewAnnotateCard } from './preview-annotate-card'
import {
  captureAnnotateCrop,
  createPreviewAnnotateGuest,
  hideAnnotateDraft,
  installAnnotateOverlay,
  showAnnotateDraft,
  syncAnnotatePins,
  waitAnnotateEvent
} from './preview-annotate-host'
import { ArtifactPreview } from './preview-artifact'
import { externalOpenerFor, PreviewBrowserToolbar } from './preview-browser-bar'
import { mountBrowserPreviewFrame, type PreviewNavigationSurface } from './preview-browser-frame'
import { PreviewBrowserFrameHint } from './preview-browser-frame-hint'
import {
  compactUrl,
  formatLogLine,
  isNearConsoleBottom,
  PreviewConsolePanel
} from './preview-console'
import { usePreviewConsoleResize } from './preview-console-resize'
import { type ConsoleEntry, type PreviewConsoleState } from './preview-console-state'
import { previewConsoleState } from './preview-console-store'
import { usePreviewDriveChannels, withPreviewDeadline } from './preview-drive-channels'
import { LocalFilePreview, PreviewEmptyState, PreviewFileActions, PreviewModeSwitcher } from './preview-file'
import { usePreviewFileWatch, usePreviewReloads, useRemoteHtmlPreviewData } from './preview-file-watch'
import { guestId, usePreviewGuestOffscreen } from './preview-guest-offscreen'
import { usePreviewGuestTabs } from './preview-guest-tabs'
import { type PreviewInputEvent } from './preview-input'
import { usePreviewLeave } from './preview-leave'
import { PREVIEW_BROWSER_ATTR, registerPreviewNav } from './preview-nav'
import { watchPreviewPageUse } from './preview-page-hold'
import { PreviewPagePrompts, usePreviewPagePrompts } from './preview-page-prompts'
import { readPreviewPageText } from './preview-page-text'
import { pageRectInPane, usePageZoom } from './preview-page-zoom'
import { registerPreviewPageReader } from './preview-reader'
import { watchPreviewDocumentLifecycle } from './preview-script-runner'
import { PreviewStartPage } from './preview-start-page'
import { useKeptTabLocation } from './preview-tab-location'
import { readPreviewView } from './preview-view'
import { visitRecorder, watchVisitedPages } from './preview-visits'
import { RealProfileConsentDialog } from './real-profile-consent-dialog'

type PreviewWebview = HTMLElement &
  PreviewNavigationSurface & {
    canGoBack?: () => boolean
    canGoForward?: () => boolean
    closeDevTools?: () => void
    copy?: () => void
    cut?: () => void
    executeJavaScript?: (code: string) => Promise<unknown>
    getTitle?: () => string
    getURL?: () => string
    getWebContentsId?: () => number
    goBack?: () => void
    goForward?: () => void
    inspectElement?: (x: number, y: number) => void
    isDevToolsOpened?: () => boolean
    openDevTools?: () => void
    paste?: () => void
    reloadIgnoringCache?: () => void
    replaceMisspelling?: (word: string) => void
    selectAll?: () => void
    sendInputEvent?: (event: PreviewInputEvent) => void
    stop?: () => void
    getZoomFactor?: () => number
  }

/** Electron throws if getURL/getTitle run before attach + dom-ready, or after
 *  the guest has been removed. Optional chaining does not help — the method
 *  exists, it just refuses. */
function guestPage(webview: PreviewWebview | null | undefined, fallbackUrl = ''): { title: string; url: string } {
  try {
    return {
      title: webview?.getTitle?.() ?? '',
      url: webview?.getURL?.() || fallbackUrl
    }
  } catch {
    return { title: '', url: fallbackUrl }
  }
}

/** Steer the live surface to `url`. A `<webview>` refuses until its guest
 *  attaches (same rule as above) and drops a `src` write made in that window,
 *  so a steer that lands early waits for `dom-ready`. Superseding a navigation
 *  invalidates both its address lookup and this one-shot listener. */
function steerPreview(
  surface: PreviewNavigationSurface,
  url: string,
  signal: AbortSignal,
  onError: (error: unknown) => void
) {
  const load = () => {
    try {
      void surface.loadURL?.(url)?.catch(onError)
    } catch {
      const guest = surface as Partial<PreviewWebview>
      guest.addEventListener?.('dom-ready', load, { once: true, signal })
    }
  }

  load()
}

/** A failed `loadURL` rejects with Electron's wrapper around the network error
 *  `did-fail-load` reports, and lands after it. Unwrap it, so a typed address
 *  and a clicked link that fail alike show the same page. */
function steerError(error: unknown, url: string, fallback: string): PreviewLoadErrorState {
  const message = error instanceof Error ? error.message : fallback
  const network = /\b(ERR_[A-Z0-9_]+) \((-\d+)\) loading '([^']+)'/.exec(message)

  return network
    ? { code: Number(network[2]), description: network[1]!, url: network[3]! }
    : { description: message, url }
}

/** "Open anyway": main trusts the certificate this guest just failed on, then the page loads again. */
async function openAnyway(webview: PreviewWebview | null, reload: () => void) {
  const id = guestId(webview)

  if (id !== null && (await window.hermesDesktop?.acceptPreviewCertificate?.(id))) {
    reload()
  }
}

/** Escape only claims the key when the guest can actually go back. */
function stepHistory(webview: PreviewWebview | null, direction: 'back' | 'forward'): boolean {
  try {
    if (direction === 'back' && webview?.canGoBack?.()) {
      webview.goBack?.()
      return true
    }
    if (direction === 'forward' && webview?.canGoForward?.()) {
      webview.goForward?.()
      return true
    }
  } catch {
    // Electron refuses history commands until the guest attaches.
  }
  return false
}

/** Buttons 3/4 are a mouse's back/forward. Chromium delivers them to the
 *  renderer as a normal mouse event inside the app's own chrome (the guest page
 *  gets its own via `app-command` in main), and unhandled they walk the HOST
 *  document's history. A browser tab keeps its own back button. */
function stepOnMouseButton(event: React.MouseEvent, goBack: () => unknown, goForward: () => unknown) {
  if (!hostHas('appMouseHistoryButtons') || (event.button !== 3 && event.button !== 4)) {
    return
  }

  event.preventDefault()

  if (event.button === 3) {
    goBack()
  } else {
    goForward()
  }
}

/** A button of the tab's own bar: whatever comes of it is the user's doing, not the agent's. */
const asUser = (tabId: string | undefined, run: () => unknown) => () => {
  if (tabId) {
    noteUserTouch(tabId)
  }

  run()
}

/** Escape is the universal "leave where I am" key, and a preview webview that
 *  navigated away from the original page (a report's in-page links) is a
 *  dead end without it. Only the pane that holds DOM focus backs up, so two
 *  side-by-side panes never fight, and only when the webview actually has
 *  history — a remote-HTML report (data: document, no webview) or a
 *  first-page preview claims no back at all. While focus sits in an editable
 *  surface inside the pane (the browser bar's address input, an annotate
 *  note), Escape keeps its native meaning for that control and does not
 *  also navigate. */
function backOnEscape(event: React.KeyboardEvent<HTMLElement>, goBack: () => boolean) {
  const target = event.target as HTMLElement | null

  if (event.key !== 'Escape' || target?.closest?.('input, textarea, [contenteditable="true"], [contenteditable=""]')) {
    return
  }

  if (goBack()) {
    event.preventDefault()
  }
}

/** The live surface a web preview mounts: Electron's `<webview>`, or a plain
 *  iframe when Desktop is served to a browser, which has no webview tag.
 *  Remote HTML renders from its data URL instead, so it gets neither. */
function webPreviewSurface(isWebPreview: boolean, isRemoteHtml: boolean): 'iframe' | 'webview' | null {
  if (!isWebPreview || isRemoteHtml) {
    return null
  }

  return hostHas('webviewPreview') ? 'webview' : 'iframe'
}

/** The raw Chromium params riding the webview tag's `context-menu` event. */
interface GuestContextMenuParams {
  dictionarySuggestions?: string[]
  editFlags?: {
    canCopy?: boolean
    canCut?: boolean
    canPaste?: boolean
    canSelectAll?: boolean
  }
  hasImageContents?: boolean
  isEditable?: boolean
  linkURL?: string
  misspelledWord?: string
  selectionText?: string
  srcURL?: string
  x: number
  y: number
}

interface PreviewPaneProps {
  embedded?: boolean
  /** Closes this preview's tab. Offered by body states that are a dead end
   *  (a file that no longer exists) so the way out is not only the strip. */
  onClose?: () => void
  onRestartServer?: (url: string, context?: string) => Promise<string>
  reloadRequest?: number
  /** The session that owns the tab; a file it names resolves in that session's workspace. */
  sessionId?: string
  /** The preview tab this pane renders. Keys the per-tab console store the
   *  browser bar's console toggle and the console panel both read. */
  tabId?: string
  target: PreviewTarget
}

interface PreviewLoadErrorState {
  code?: number
  description: string
  url: string
}

const SERVER_RESTART_TIMEOUT_MS = 45_000

function loadErrorTitle(error: PreviewLoadErrorState, copy: Translations['preview']['web']): string {
  if (isCertificateError(error.description)) {
    return copy.certificateTitle
  }

  const description = error.description.toLowerCase()

  if (description.includes('module script') || description.includes('mime type')) {
    return copy.appFailedToBoot
  }

  if (description.includes('connection') || description.includes('refused') || description.includes('not found')) {
    return copy.serverNotFound
  }

  return copy.failedToLoad
}

/**
 * True when this address can't mean what the agent meant.
 *
 * The `<webview>` always runs on the user's own machine, never on the gateway
 * host. So against a remote gateway, an agent's `localhost:5173` resolves here
 * — where that port is usually nothing, or worse, somebody else's service. The
 * URL isn't wrong, it's just addressed to a different computer.
 */
function isRemoteLoopbackUrl(url: string): boolean {
  return isRemoteGateway() && isLoopbackPreviewUrl(url)
}

function isModuleMimeError(message: string): boolean {
  const lower = message.toLowerCase()

  return lower.includes('failed to load module script') && lower.includes('mime type')
}

/**
 * #101880: a guest page's `window.print()` (e.g. a Google Doc's Print
 * button) reaches the macOS native print panel, whose construction
 * segfaults inside PrintCore — the whole app dies before any dialog
 * appears. Stub `print` in the guest so the native panel is never built;
 * the warn surfaces in the preview console via the existing pipe. The
 * `__hermesPrintGuard` flag keeps re-arms idempotent. Full print-to-PDF
 * routing is the follow-up; this stops the crash.
 */
const PREVIEW_PRINT_GUARD_SCRIPT =
  '(function(){if(window.__hermesPrintGuard)return;window.__hermesPrintGuard=true;' +
  'window.print=function(){console.warn("[Hermes] Printing is disabled in the in-app preview. ' +
  'Open the page in your browser to print.");};})()'

export function PreviewLoadError({
  consoleOpen,
  consoleState,
  error,
  onOpenAnyway,
  onRestartServer,
  onRetry,
  restarting
}: {
  consoleOpen: boolean
  consoleState: PreviewConsoleState
  error: PreviewLoadErrorState
  /** Trusts the certificate this page failed on; offered for local addresses only. */
  onOpenAnyway?: () => void
  onRestartServer?: () => void
  onRetry: () => void
  restarting?: boolean
}) {
  const { t } = useI18n()
  const copy = t.preview.web
  // Subscribed here, not in PreviewPane: the whole-pane subscription re-rendered
  // the 1,600-line host (and every mounted preview surface) on every resize
  // frame while dragging the console splitter. This state is only needed by the
  // error layout.
  const consoleHeight = useStore(consoleState.$height)
  const certificate = isCertificateError(error.description)
  const canOpenAnyway = Boolean(onOpenAnyway) && mayOpenUntrustedCertificate(error.url, error.description)

  const restartAction = onRestartServer && {
    disabled: restarting,
    label: restarting ? copy.restarting : copy.askRestart,
    onClick: onRestartServer
  }

  const openAnywayAction =
    canOpenAnyway && onOpenAnyway ? { label: copy.certificateOpenAnyway, onClick: onOpenAnyway } : undefined

  // Restarting the server does not change what certificate it has.
  const secondaryAction = certificate ? openAnywayAction : restartAction

  return (
    <PreviewEmptyState
      body={
        <>
          <a
            className="pointer-events-auto block font-mono text-muted-foreground/90 underline decoration-current/20 underline-offset-4 transition-colors hover:text-foreground"
            href={error.url}
            onClick={event => {
              event.preventDefault()
              void window.hermesDesktop?.openExternal(error.url)
            }}
          >
            {compactUrl(error.url)}
            {error.code ? ` (${error.code})` : ''}
          </a>
          <div className="mt-1 text-[0.6875rem] text-muted-foreground/70">{error.description}</div>
          {certificate && (
            <div className="mt-2">{canOpenAnyway ? copy.certificateLocalBody : copy.certificateBody}</div>
          )}
          {isRemoteLoopbackUrl(error.url) && (
            <div className="mt-2 text-[0.6875rem] leading-relaxed text-muted-foreground/70">{copy.remoteLoopback}</div>
          )}
        </>
      }
      consoleHeight={consoleOpen ? consoleHeight : 0}
      primaryAction={{ label: copy.tryAgain, onClick: onRetry }}
      secondaryAction={secondaryAction}
      title={loadErrorTitle(error, copy)}
    />
  )
}

function RemoteHtmlBody({ html, title }: { html: ReturnType<typeof useRemoteHtmlPreviewData>; title: string }) {
  const { t } = useI18n()

  if (!html.document) {
    return <PreviewEmptyState body={title} title={html.fullRead ? t.preview.unavailable : t.preview.loading} />
  }

  return (
    <PreviewDocumentFrame
      className="absolute inset-0 size-full border-0 bg-white"
      key={html.scripts ? 'interactive' : 'static'}
      referrerPolicy="no-referrer"
      sandbox={html.scripts ? 'allow-scripts' : ''}
      srcDoc={html.document}
      title={title}
    />
  )
}

/** The tab's own name, or the address when the name only repeats it. */
const labelFor = ({ label }: PreviewTarget, address: string) =>
  label && label.replace(/\/$/, '') !== address.replace(/\/$/, '') ? label : address

const filePathOf = (target: PreviewTarget) => target.path || target.source

/** The body of a tab that is not a web page: a generated artifact or a file. */
function PreviewDocumentBody(props: ComponentProps<typeof LocalFilePreview>) {
  return props.target.kind === 'artifact' ? (
    <ArtifactPreview onClose={props.onClose} target={props.target} />
  ) : (
    <LocalFilePreview {...props} />
  )
}

/** The in-app browser cookie jar for the tab owned by `sessionId`: its owning profile's partition,
 *  resolved through compression rotations. Per-profile so one profile's sign-ins never land in
 *  another's jar (#150283 P1-3). Module-level so it reads the live stores at webview creation.
 *
 *  A session-less DRAFT tab has no row to resolve a profile from, so it falls back to the tab's own
 *  workspace bucket (#150283 F2) — never the shared default jar, which would expose the default
 *  profile's sign-ins to a named profile's draft workspace. */
function previewPartitionForTab(sessionId: null | string | undefined, tabId?: null | string): string {
  const sessionProfile = knownSessionProfile(ownerLookupSessionRows(), currentSessionId(sessionId))

  return previewPartitionForProfile(sessionProfile ?? previewTabOwnerProfile(tabId))
}

/** Figma L4's floating comment pill: over the page (not in the bar), so the
 *  address row stays a browser row. Add sends the pins to the chat; Stop
 *  leaves comment mode without sending; the numbered pins stay put. */
function PortalAnnotatePill({
  commentCount,
  onAdd,
  onStop
}: {
  commentCount: number
  onAdd: () => void
  onStop: () => void
}) {
  const { t } = useI18n()
  const copy = t.preview.web

  return (
    <div
      className="pointer-events-none absolute inset-x-0 top-3 z-10 flex justify-center px-3"
      data-annotate-pill="commenting"
    >
      <div
        className="pointer-events-auto flex items-center gap-1 rounded-full py-1 pr-1 pl-3 text-xs font-medium shadow-lg"
        style={{ backgroundColor: ANNOTATE_PILL_BG, color: ANNOTATE_PILL_FG }}
      >
        <span>{copy.commenting}</span>
        <span aria-hidden className="px-0.5 opacity-50">
          ·
        </span>
        <button
          aria-label={copy.annotateOn}
          className="rounded-full px-1.5 py-0.5 opacity-80 hover:opacity-100"
          onClick={onStop}
          type="button"
        >
          {t.composer.stop}
        </button>
        <span aria-hidden className="px-0.5 opacity-50">
          ·
        </span>
        <button
          className="rounded-full px-2 py-0.5 font-semibold hover:opacity-90 disabled:opacity-40"
          disabled={commentCount === 0}
          onClick={onAdd}
          style={{ backgroundColor: ANNOTATE_PILL_SEND, color: ANNOTATE_PILL_FG }}
          type="button"
        >
          {copy.addComments(commentCount)}
        </button>
      </div>
    </div>
  )
}

export function PreviewPane({
  embedded = false,
  onClose,
  onRestartServer,
  reloadRequest = 0,
  sessionId,
  tabId,
  target
}: PreviewPaneProps) {
  const { t } = useI18n()
  const copy = t.preview.web
  const portal = usePortalShell()
  const advanced = useStore($showsAdvancedChrome)
  // The console store belongs to the TAB, not this render: the toggles live on
  // the tab and must read the same logs this pane appends to.
  const consoleState = previewConsoleState(tabId ?? target.url)
  const consoleBodyRef = useRef<HTMLDivElement | null>(null)
  const consoleShouldStickRef = useRef(true)
  const hostRef = useRef<HTMLDivElement | null>(null)
  const lastReloadRequestRef = useRef(reloadRequest)
  const lastRestartEventRef = useRef('')
  const navigationRef = useRef<PreviewNavigationSurface | null>(null)
  const steerRef = useRef<AbortController | null>(null)
  const firstLoadRef = useRef<AbortController | null>(null)
  const previewContentRef = useRef<HTMLDivElement | null>(null)
  const webviewRef = useRef<PreviewWebview | null>(null)
  usePreviewGuestTabs(webviewRef, tabId)
  const previewServerRestart = useStore($previewServerRestart)
  const previewUblock = useStore($previewUblock)
  const previewUblockBlockedRequestCounts = useStore($previewUblockBlockedRequestCounts)
  const consoleOpen = useStore(consoleState.$open)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const [currentUrl, setCurrentUrl] = useState(target.url)
  const noteOffscreen = usePreviewGuestOffscreen(webviewRef, tabId)
  const { noteGuestReady, zoom: pageZoom } = usePageZoom(webviewRef, currentUrl, noteOffscreen)
  const liveUrlRef = useRef(currentUrl)
  liveUrlRef.current = currentUrl
  // The guest-creation effect below deliberately omits target.url from its
  // deps (it reuses the guest across navigations — see #120265), so it reads
  // the live address through this mirror instead of a stale closure.
  const targetUrlRef = useRef(target.url)
  targetUrlRef.current = target.url
  // The same localhost address on another machine is another page.
  const targetMachine = target.machine?.connectionId
  const shownMachineRef = useRef(targetMachine)
  // Read by the guest effect and `navigateTo` for the same reason: a language
  // change hands over new copy, and as a dependency it would rebuild the page
  // or send it back to the address its tab was opened with.
  const copyRef = useRef(copy)
  copyRef.current = copy
  const ownerSessionIdRef = useRef(sessionId)  // tab owner, read by the guest effect to resolve its partition
  ownerSessionIdRef.current = sessionId
  const [devtoolsOpen, setDevtoolsOpen] = useState(false)
  const [history, setHistory] = useState({ back: false, forward: false })
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<PreviewLoadErrorState | null>(null)
  const [annotate, setAnnotate] = useState(emptyAnnotateSession)
  const [draftNote, setDraftNote] = useState('')
  const annotateRef = useRef(annotate)
  const annotateLoopRef = useRef<AbortController | null>(null)
  const annotateConversationRef = useRef(selectedStoredSessionId)
  annotateRef.current = annotate
  const [guestWebContentsId, setGuestWebContentsId] = useState<number | null>(null)

  const renderMode = target.renderMode

  // Artifacts have no URL to load — they render from the registry, never in a
  // webview.
  const isWebPreview =
    target.kind !== 'artifact' && (target.kind === 'url' || (target.previewKind === 'html' && renderMode !== 'source'))

  const isRemoteHtmlTarget =
    target.kind === 'file' && target.previewKind === 'html' && Boolean(target.dataUrl || target.transient)

  useEffect(() => {
    if (isWebPreview) {
      void loadPreviewUblock()
    }
  }, [isWebPreview])

  // Transient remote files have no inline data URL. The warning offers
  // Preview explicitly; selecting it must never navigate a native webview.
  const canRenderHtmlFile = Boolean(tabId) && target.kind === 'file' && target.previewKind === 'html'

  const selectRenderMode = (next: PreviewRenderMode) => {
    if (tabId) {
      setPreviewRenderMode(tabId, next)
    }
  }

  useKeptTabLocation(target, tabId, liveUrlRef)

  const isRemoteHtml = isRemoteHtmlTarget && renderMode !== 'source'

  const webSurface = webPreviewSurface(isWebPreview, isRemoteHtml)
  const usesBrowserIframe = webSurface === 'iframe'
  const usesWebview = webSurface === 'webview'

  const remoteHtml = useRemoteHtmlPreviewData(target, isRemoteHtml, sessionId)
  const reloads = usePreviewReloads(setLoadError, isRemoteHtml, isRemoteHtmlTarget, isWebPreview, navigationRef, remoteHtml.reload, target.url, webviewRef)
  const reloadPreview = reloads.reloadPreview

  /** Nothing is on its way any more: the address of the page really there. */
  const showRealPage = useCallback(() => {
    setLoading(false)
    setCurrentUrl(guestPage(webviewRef.current).url || 'about:blank')
  }, [])

  const step = (kind: 'back' | 'forward') => stepHistory(webviewRef.current, kind)
  const leave = usePreviewLeave({ onClose, onStay: showRealPage, reload: reloadPreview, step, tabId, webviewRef })
  const { goBack, goForward, open: openPage, reload: reloadByUser, targetRetries, watch: watchLeave } = leave
  const pagePrompts = usePreviewPagePrompts(webviewRef, tabId, leave)

  // Nothing loaded: no address yet, or the blank page itself. A webview on
  // `about:blank` paints a white void that reads as broken next to the app's
  // dark chrome, so the pane says what it is instead.
  const isBlankPage = isWebPreview && !isRemoteHtml && (!currentUrl || /^about:blank\/?$/i.test(currentUrl))

  const previewLabel = labelFor(target, compactUrl(currentUrl))

  const restartingServer =
    previewServerRestart?.status === 'running' &&
    (previewServerRestart.url === target.url || previewServerRestart.url === currentUrl)

  const startConsoleResize = usePreviewConsoleResize(consoleState)

  const annotateGuest = useCallback(() => createPreviewAnnotateGuest(webviewRef.current), [])

  const stopAnnotate = useCallback(() => {
    annotateLoopRef.current?.abort()
    setDraftNote('')
    setAnnotate(endAnnotateMode)
  }, [])

  // Not an atom mirror: the ref records the last conversation the annotate
  // stack was reset for, so the reset runs once per switch. Extracted into a
  // callback so the effect body carries no `.current` writes (lint contract).
  const resetAnnotateForConversation = useCallback((sessionId: typeof selectedStoredSessionId) => {
    annotateConversationRef.current = sessionId
    annotateLoopRef.current?.abort()
    setDraftNote('')
    setAnnotate(emptyAnnotateSession())
    const guest = annotateGuest()

    void (guest && syncAnnotatePins(guest, [], '').catch(() => undefined))
  }, [annotateGuest])

  useEffect(() => {
    if (annotateConversationRef.current !== selectedStoredSessionId) {
      resetAnnotateForConversation(selectedStoredSessionId)
    }
  }, [resetAnnotateForConversation, selectedStoredSessionId])

  const saveAnnotateDraft = useCallback(async () => {
    const session = annotateRef.current

    if (!session.draft) {
      return
    }

    const draft = { ...session.draft, note: draftNote.trim() }
    const guest = annotateGuest()

    const stack = addAnnotatePin(session.stack, draft)
    setAnnotate({ ...session, draft: null, stack })
    setDraftNote('')

    if (guest) {
      const { url } = guestPage(webviewRef.current, draft.pageUrl)
      await syncAnnotatePins(guest, stack.pins, url).catch(() => undefined)
      await hideAnnotateDraft(guest).catch(() => undefined)
    }
  }, [annotateGuest, draftNote])

  const cancelAnnotateDraft = useCallback(async () => {
    setDraftNote('')
    setAnnotate(session => ({ ...session, draft: null }))

    const guest = annotateGuest()

    if (guest) {
      await hideAnnotateDraft(guest).catch(() => undefined)
    }
  }, [annotateGuest])

  const flushComments = useCallback(async () => {
    const pins = annotateRef.current.stack.pins

    if (!pins.length) {
      return
    }

    const guest = annotateGuest()

    if (isBrowserWindow()) {
      const result = tabId
        ? await handoffPreviewAnnotateStack(tabId, pins, currentUrl)
        : { error: 'This Browser window has no tab identity.', ok: false }

      if (!result.ok) {
        notify({
          kind: 'warning',
          message: result.error || 'Could not add Browser comments to the original chat.',
          title: copy.annotate
        })

        return
      }
    } else {
      const composerTarget = previewTabComposerTarget($previewTabs.get(), tabId)

      await flushAnnotateStack(
        pins,
        {
          attachImage: blob => {
            requestComposerAttachImages([blob], { target: composerTarget })
          },
          insertText: text => requestComposerInsert(text, { mode: 'block', target: composerTarget })
        },
        currentUrl
      )
      requestComposerFocus(composerTarget)
    }

    setAnnotate(session => ({ ...session, draft: null, stack: clearAnnotatePins(session.stack) }))
    setDraftNote('')

    if (guest) {
      await hideAnnotateDraft(guest).catch(() => undefined)
      await syncAnnotatePins(guest, [], currentUrl).catch(() => undefined)
    }
  }, [annotateGuest, copy.annotate, currentUrl, tabId])

  const startAnnotate = useCallback(async () => {
    const guest = annotateGuest()

    if (!guest) {
      notify({ kind: 'warning', title: copy.annotate, message: copy.annotateNeedPage })

      return
    }

    annotateLoopRef.current?.abort()
    const lifetime = new AbortController()
    annotateLoopRef.current = lifetime
    setAnnotate(beginAnnotateMode)

    try {
      await installAnnotateOverlay(guest, lifetime.signal)
      const { url } = guestPage(webviewRef.current, liveUrlRef.current)
      await syncAnnotatePins(guest, annotateRef.current.stack.pins, url)
    } catch (error) {
      if (lifetime.signal.aborted) {
        return
      }

      lifetime.abort()
      setAnnotate(endAnnotateMode)
      notifyError(error, copy.annotateFailed)

      return
    }

    while (!lifetime.signal.aborted) {
      let event

      try {
        event = await waitAnnotateEvent(guest)
      } catch {
        break
      }

      if (lifetime.signal.aborted) {
        break
      }

      if (event.type === 'end') {
        await stopAnnotate()

        if (event.failed) {
          notify({ kind: 'warning', title: copy.annotate, message: copy.annotateFailed })
        }

        break
      }

      if (event.type === 'lost') {
        notify({ kind: 'warning', title: copy.annotate, message: copy.annotateLost })

        continue
      }

      if (event.type === 'reposition') {
        setAnnotate(session =>
          session.draft ? { ...session, draft: { ...session.draft, page: event.page, rect: event.rect } } : session
        )

        continue
      }

      const page = guestPage(webviewRef.current, liveUrlRef.current)
      const nextNumber = annotateRef.current.stack.nextNumber
      await showAnnotateDraft(guest, event.rect, nextNumber).catch(() => undefined)

      let imageDataUrl = ''

      try {
        imageDataUrl = await captureAnnotateCrop(guest, event.rect, lifetime.signal)
      } catch {
        imageDataUrl = ''
      }

      if (lifetime.signal.aborted) {
        break
      }

      const draft = {
        anchor: event.type === 'pick-area' ? event.anchor : undefined,
        imageDataUrl,
        identity: event.type === 'pick-element' ? compactIdentity(event.identity) : undefined,
        kind: event.type === 'pick-element' ? ('element' as const) : ('area' as const),
        note: '',
        page: event.type === 'pick-area' ? event.page : undefined,
        pageTitle: page.title,
        pageUrl: page.url,
        rect: event.rect
      }

      setDraftNote('')
      setAnnotate(session => ({ ...session, draft }))
    }
  }, [annotateGuest, copy.annotate, copy.annotateFailed, copy.annotateLost, copy.annotateNeedPage, stopAnnotate])

  const toggleAnnotate = useCallback(() => {
    if (annotateRef.current.mode) {
      void stopAnnotate()
    } else {
      void startAnnotate()
    }
  }, [startAnnotate, stopAnnotate])

  const appendConsoleEntry = useCallback(
    (entry: Omit<ConsoleEntry, 'id'>) => {
      consoleShouldStickRef.current = isNearConsoleBottom(consoleBodyRef.current)
      consoleState.append(entry)
    },
    [consoleState]
  )

  const restartServer = useCallback(async () => {
    if (!onRestartServer) {
      return
    }

    // Auto-open the preview console so the user can see progress events
    // streaming back from the background agent. Without this, clicking
    // "Ask Hermes to restart the server" looked like it did nothing —
    // the work was happening, but in a collapsed pane.
    consoleState.setOpen(true)

    try {
      const context = consoleState.$logs.get().slice(-12).map(formatLogLine).join('\n')
      const taskId = await onRestartServer(currentUrl, context || undefined)

      appendConsoleEntry({
        level: 1,
        message: copy.lookingRestart(taskId)
      })

      notify({
        kind: 'info',
        title: copy.restartingTitle,
        message: copy.restartingMessage,
        durationMs: 4000
      })
    } catch (error) {
      appendConsoleEntry({
        level: 2,
        message: copy.startRestartFailed(error instanceof Error ? error.message : String(error))
      })
      notifyError(error, copy.restartFailed)
    }
  }, [appendConsoleEntry, consoleState, copy, currentUrl, onRestartServer])

  const toggleDevTools = useCallback(() => {
    const webview = webviewRef.current

    try {
      if (webview?.isDevToolsOpened?.()) {
        webview.closeDevTools?.()
      } else {
        webview?.openDevTools?.()
      }
    } catch {
      // No DevTools to toggle until the guest attaches.
    }
  }, [])

  const navigateTo = useCallback(
    (url: string, source: 'address' | 'target' = 'address') => {
      const navigation = navigationRef.current
      if (!navigation) {
        return
      }

      steerRef.current?.abort()
      const steer = new AbortController()
      steerRef.current = steer
      setLoadError(null)
      // Show progress during the reach probe, before `did-start-loading` can fire.
      setLoading(true)
      const onError = (error: unknown) => {
        const failure = steerError(error, url, copyRef.current.unreachableDescription)

        // Replaced by another load, or stopped (-3, or a generic -2): `did-stop-loading` ends it. A
        // real -2 failure has its own `did-fail-load`.
        if (steer.signal.aborted || navigationRef.current !== navigation || failure.code === -3 || failure.code === -2) {
          return
        }

        setLoadError(failure)
        setLoading(false)
      }

      const load = (reached: string) => {
        if (!steer.signal.aborted && navigationRef.current === navigation) {
          openPage(url, reached, () => steerPreview(navigation, reached, steer.signal, onError))
        }
      }

      if (source === 'address' && tabId) {
        noteUserTouch(tabId)
      }

      const tab = $previewTabs.get().find(item => item.id === tabId)
      const from = tabAddressSource(tab)
      shownMachineRef.current = tab?.target.machine?.connectionId

      // A target is loadable as it is, unless it was saved: then it needs its forward again.
      if (source === 'address' || needsForward(url, from)) {
        void reachablePreviewUrl(url, from).then(load, onError)
      } else {
        load(url)
      }
    },
    [openPage, tabId]
  )

  /** Leaves what has loaded so far on screen, and the address of the page really there. */
  const stopLoading = useCallback(() => {
    steerRef.current?.abort()
    firstLoadRef.current?.abort()

    try {
      webviewRef.current?.stop?.()
    } catch {
      // Not attached yet: its first load has not begun.
    }

    showRealPage()
  }, [showRealPage])

  const openUblockDashboard = useCallback(() => {
    const dashboardUrl = previewUblock.dashboardUrl

    if (!dashboardUrl || !webviewRef.current?.loadURL) {
      return
    }

    setLoadError(null)
    setLoading(true)
    void webviewRef.current.loadURL(dashboardUrl).catch((error: unknown) => {
      setLoading(false)
      setLoadError({
        description: error instanceof Error ? error.message : copy.failedToLoad,
        url: dashboardUrl
      })
    })
  }, [copy.failedToLoad, previewUblock.dashboardUrl])

  const openUblockPopup = useCallback(async () => {
    const openPopup = window.hermesDesktop?.previewUblock?.openPopup

    if (!openPopup) {
      throw new Error('Preview uBlock popup is unavailable')
    }

    const result = await openPopup()

    if (!result?.ok) {
      throw new Error('Preview uBlock popup could not be opened')
    }
  }, [])

  const onPaneKeyDown = useCallback((event: React.KeyboardEvent<HTMLElement>) => backOnEscape(event, goBack), [goBack])

  // Gestures that land on the app's chrome (⌘R from the address bar, a mouse
  // button over the frame). A gesture made INSIDE the page is answered by main
  // against the focused guest — this renderer can't see into a webview.
  useEffect(() => {
    if (!usesWebview || !tabId) {
      return
    }

    return registerPreviewNav(tabId, { back: goBack, forward: goForward, reload: reloadByUser })
  }, [goBack, goForward, reloadByUser, tabId, usesWebview])

  // Publish the PAGE reader for this tab (the read_preview tool): extract the
  // rendered page's title + visible text from the webview. innerText (not
  // textContent) so hidden nodes and script/style bodies stay out, matching
  // what the user actually sees.
  useEffect(() => {
    if (!usesWebview || !tabId) {
      return
    }

    const lifetime = new AbortController()

    const unregister = registerPreviewPageReader(tabId, async () => {
      const webview = webviewRef.current

      if (!webview?.executeJavaScript) {
        throw new Error('preview webview is not ready')
      }

      const started = Date.now()

      const text = await withPreviewDeadline(
        signal => readPreviewPageText(webview, signal),
        lifetime.signal
      )

      const page = { text, ...guestPage(webview) }

      return { ...page, view: await readPreviewView(webview, tabId, started, lifetime.signal) }
    })

    return () => {
      lifetime.abort()
      unregister()
    }
  }, [tabId, usesWebview])

  usePreviewDriveChannels(webviewRef, tabId, usesWebview)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!consoleOpen) {
      return
    }

    consoleShouldStickRef.current = true

    const handle = window.requestAnimationFrame(() => {
      const consoleBody = consoleBodyRef.current
      consoleBody?.scrollTo({ top: consoleBody.scrollHeight })
    })

    return () => window.cancelAnimationFrame(handle)
  }, [consoleOpen])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (
      !previewServerRestart ||
      !previewServerRestart.message ||
      (previewServerRestart.url !== target.url && previewServerRestart.url !== currentUrl)
    ) {
      return
    }

    const eventKey = `${previewServerRestart.taskId}:${previewServerRestart.status}:${previewServerRestart.message || ''}`

    if (eventKey === lastRestartEventRef.current) {
      return
    }

    lastRestartEventRef.current = eventKey
    appendConsoleEntry({
      level: previewServerRestart.status === 'error' ? 2 : 1,
      message:
        previewServerRestart.status === 'running'
          ? previewServerRestart.message
          : previewServerRestart.status === 'complete'
            ? copy.finishedRestarting(previewServerRestart.message)
            : copy.failedRestarting(previewServerRestart.message || copy.unknownError)
    })

    if (previewServerRestart.status === 'complete') {
      reloadPreview()
      notify({
        kind: 'success',
        title: copy.restartedTitle,
        message: previewServerRestart.message?.slice(0, 160) || copy.reloadingNow,
        durationMs: 3500
      })
    } else if (previewServerRestart.status === 'error') {
      notify({
        kind: 'warning',
        title: copy.restartFailedTitle,
        message: previewServerRestart.message?.slice(0, 200) || copy.restartFailedMessage,
        durationMs: 6000
      })
    }
  }, [appendConsoleEntry, copy, currentUrl, previewServerRestart, reloadPreview, target.url])

  useEffect(() => {
    if (!restartingServer || !previewServerRestart) {
      return
    }

    const taskId = previewServerRestart.taskId

    const timer = window.setTimeout(() => {
      failPreviewServerRestart(taskId, copy.stillWorking)
    }, SERVER_RESTART_TIMEOUT_MS)

    return () => window.clearTimeout(timer)
  }, [copy.stillWorking, previewServerRestart, restartingServer])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (reloadRequest === lastReloadRequestRef.current) {
      return
    }

    lastReloadRequestRef.current = reloadRequest

    // An agent's file edit can only change a page a local dev server serves.
    // Reloading any other site just throws away the user's page state.
    if (target.kind !== 'url' || !isLoopbackPreviewUrl(currentUrl)) {
      return
    }

    appendConsoleEntry({
      level: 1,
      message: copy.workspaceReloading
    })
    reloadPreview()
  }, [appendConsoleEntry, copy.workspaceReloading, currentUrl, reloadPreview, reloadRequest, target.kind])

  usePreviewFileWatch(target, sessionId, copy, appendConsoleEntry, reloads.autoRefreshPreview)
  useRestoredFileRefresh(filePathOf(target), sessionId, reloads.autoRefreshPreview)

  // The guest is created ONCE per preview kind and reused across URL changes
  // within the session (#120265): an external target.url change steers the
  // live guest with loadURL() in the sync effect below, instead of destroying
  // the webview and rebuilding it (which dropped JS state, cookies, form
  // data, scroll, refs, and detached the console/annotate channels).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const host = hostRef.current

    if (!host) {
      return
    }

    const initialUrl = targetUrlRef.current
    host.replaceChildren()
    navigationRef.current = null
    webviewRef.current = null
    setGuestWebContentsId(null)
    liveUrlRef.current = initialUrl
    setCurrentUrl(initialUrl)
    setDevtoolsOpen(false)
    setHistory({ back: false, forward: false })
    setLoadError(null)
    consoleState.reset()
    setLoading(true)

    if (!isWebPreview || isRemoteHtml) {
      setLoading(false)

      return
    }

    const pagesOwner = () => recentPagesOwnerOfTab(ownerSessionIdRef.current, tabId)

    if (tabId) {
      noteTabOpened(tabId, initialUrl)
    }

    // A browser host has no `<webview>` tag: past the guard above, this is
    // exactly `usesBrowserIframe`, so the iframe mounts instead.
    if (!hostHas('webviewPreview')) {
      return mountBrowserPreviewFrame({
        host,
        navigationRef,
        onError: url => setLoadError({ description: copyRef.current.unreachableDescription, url }),
        onLoaded: tabId ? visitRecorder(tabId, pagesOwner).land : undefined,
        setCurrentUrl,
        setLoading,
        url: initialUrl
      })
    }

    const webview = document.createElement('webview') as PreviewWebview
    // A page with no background of its own shows white, as in a browser and the remote HTML frame below.
    webview.className = 'flex h-full w-full flex-1 bg-white'
    // Per-profile cookie jar so one profile's in-app sign-ins never land in another's jar (#150283 P1-3).
    webview.setAttribute('partition', previewPartitionForTab(ownerSessionIdRef.current, tabId))
    firstLoadRef.current = new AbortController()
    startGuestAt(webview, initialUrl, tabAddressSource($previewTabs.get().find(tab => tab.id === tabId)), firstLoadRef.current.signal)
    webview.setAttribute('webpreferences', 'contextIsolation=yes,nodeIntegration=no,sandbox=yes')
    // Without it `window.open` is null before anyone is asked. What actually opens is decided in the
    // main process, per real click (electron/preview-guest-popups.ts).
    webview.setAttribute('allowpopups', '')

    // The guest preload (main.ts installs it on this partition) forwards a
    // Ctrl/Cmd+Shift-clicked link here. Admission is our side of the contract —
    // http/https only, so a guest page can never reach the local-file
    // opener — and the open itself goes through the audited
    // `hermes:openExternal` channel, never a popup side effect.
    const onGuestExternal = (event: Event) => {
      const detail = event as Event & { args?: unknown[]; channel?: string }

      if (detail.channel !== PREVIEW_EXTERNAL_CHANNEL) {
        return
      }

      const url = String(detail.args?.[0] ?? '')

      if (admitPreviewExternalUrl(url)) {
        void window.hermesDesktop?.openExternal?.(url)
      }
    }

    const onConsole = (event: Event) => {
      const detail = event as Event & {
        level?: number
        line?: number
        message?: string
        sourceId?: string
      }

      const message = detail.message || ''

      appendConsoleEntry({
        level: detail.level ?? 0,
        line: detail.line,
        message,
        source: detail.sourceId
      })

      if ((detail.level ?? 0) >= 3 && isModuleMimeError(message)) {
        setLoadError({
          description: copyRef.current.moduleMimeDescription,
          url: guestPage(webview, liveUrlRef.current).url
        })
        setLoading(false)
      }
    }

    const syncHistory = () => {
      try {
        setHistory({ back: webview.canGoBack?.() ?? false, forward: webview.canGoForward?.() ?? false })
      } catch {
        // Same attach / dom-ready rule as getURL.
      }
    }

    // Tell the strip what this Browser is showing, so its tab renames itself
    // like a tab anywhere else. Deliberately NOT written back into the tab's
    // target: the guest is built from `target.url`, so that would rebuild the
    // webview mid-navigation and throw away the history.
    const notePage = () => {
      if (target.kind !== 'url' || !tabId) {
        return
      }

      noteBrowserPage(tabId, guestPage(webview, liveUrlRef.current))
    }

    const onNavigate = (event: Event) => {
      const detail = event as Event & { url?: string }

      // Downloads and cancelled loads can keep the old document alive.
      // End its annotation session only when a new document actually commits.
      if (event.type === 'did-navigate') {
        annotateLoopRef.current?.abort()
        setDraftNote('')
        setAnnotate(endAnnotateMode)
      } else if (annotateRef.current.mode) {
        // Another page of the same document: the marks of its own comments.
        const guest = createPreviewAnnotateGuest(webview)
        const { url } = guestPage(webview, detail.url)
        const { draft, stack } = annotateRef.current

        void (guest && syncAnnotatePins(guest, stack.pins, url, draft !== null).catch(() => undefined))
      }

      if (detail.url) {
        setLoadError(null)
        setCurrentUrl(detail.url)
      }

      notePage()

      // Ask the webview rather than counting navigations: the guest page can
      // move itself (redirects, history.pushState, a link into a new document),
      // so it is the only thing that knows what its history holds. Wired to
      // `did-navigate-in-page` too, or SPA route changes never update it.
      syncHistory()
    }

    const onFail = (event: Event) => {
      const detail = event as Event & {
        errorCode?: number
        errorDescription?: string
        isMainFrame?: boolean
        validatedURL?: string
      }

      const errorCode = detail.errorCode

      // Electron emits did-fail-load for subframes too. A blocked ad or
      // tracking iframe must not replace an otherwise healthy top-level page.
      if (detail.isMainFrame === false || errorCode === -3) {
        return
      }

      appendConsoleEntry({
        level: 3,
        message: copyRef.current.loadFailedConsole(
          errorCode,
          detail.errorDescription || detail.validatedURL || copyRef.current.unknownError
        )
      })
      setLoadError({
        code: errorCode,
        description: detail.errorDescription || copyRef.current.unreachableDescription,
        url: detail.validatedURL || guestPage(webview, liveUrlRef.current).url
      })
      setLoading(false)
    }

    const onStart = () => setLoading(true)

    const onStop = () => {
      setLoading(false)
      // A load that ends without a `did-navigate` (an in-place reload, a
      // cancelled navigation) still settles the history — resync so the
      // buttons can't be left stale.
      syncHistory()
      notePage()
    }

    // #101880: arm the print guard for every new guest document — a fresh
    // load gets a fresh window object, so the stub must be re-injected.
    const armPrintGuard = () => {
      void webview.executeJavaScript?.(PREVIEW_PRINT_GUARD_SCRIPT)?.catch(() => {
        // Guest tore down mid-arm (a navigation raced the injection) — the
        // next dom-ready arms it again.
      })
    }

    // The WEBVIEW is the source of truth for DevTools, not our click handler:
    // closing the DevTools window itself fires devtools-closed with no click,
    // and the glyph was left stuck "on" when we tracked it locally.
    const onDevToolsOpened = () => setDevtoolsOpen(true)
    const onDevToolsClosed = () => setDevtoolsOpen(false)

    let registeredGuestId: number | null = null
    let registrationActive = true
    const registerGuest = () => {
      const webContentsId = webview.getWebContentsId?.()

      if (!registrationActive || typeof webContentsId !== 'number' || registeredGuestId === webContentsId) {
        return
      }

      registeredGuestId = webContentsId
      void Promise.resolve(window.hermesDesktop?.previewUblock?.registerGuest?.(webContentsId))
        .then(result => {
          if (registrationActive && result?.ok) {
            setGuestWebContentsId(webContentsId)
          }
        })
        .catch(() => undefined)
    }

    // Right-clicks INSIDE the guest page. The tag surfaces Chromium's full
    // context-menu params (link, image, editable, selection, spellcheck), so
    // the app coordinator renders the same translated menu it shows
    // everywhere else.
    //
    // Coordinates: params.x/y are WINDOW-relative device-independent pixels
    // — the guest offset is already included, and CSS values are multiplied
    // by the window zoom factor. Measured live (zoom 0.9): a click whose
    // true window CSS point was (901, 272) arrived as params (811, 246) =
    // (901*0.9, 272*0.9). Dividing by the zoom factor recovers CSS
    // coordinates; adding the webview rect on top double-counted the offset
    // and dropped the menu far right+below the click. The page's own zoom is
    // already in params, so only the window's is divided out.
    const onGuestContextMenu = (event: Event) => {
      const detail = event as Event & { params?: GuestContextMenuParams }
      const params = detail.params

      if (!params) {
        return
      }

      const zoom = window.hermesDesktop?.zoom?.factor?.() || 1
      // Window CSS point of the click (the menu anchors here).
      const windowX = params.x / zoom
      const windowY = params.y / zoom

      openGuestContextMenu(
        windowX,
        windowY,
        {
          dictionarySuggestions: Array.isArray(params.dictionarySuggestions) ? params.dictionarySuggestions : [],
          // Chromium's availability verdict for the edit verbs. Absent only
          // if a future Electron drops it — then everything stays enabled,
          // which is the pre-editFlags behavior, not a lockout.
          editFlags: {
            canCopy: params.editFlags?.canCopy ?? true,
            canCut: params.editFlags?.canCut ?? true,
            canPaste: params.editFlags?.canPaste ?? true,
            canSelectAll: params.editFlags?.canSelectAll ?? true
          },
          hasImageContents: Boolean(params.hasImageContents),
          isEditable: Boolean(params.isEditable),
          linkURL: params.linkURL || '',
          misspelledWord: params.misspelledWord || '',
          selectionText: params.selectionText || '',
          srcURL: params.srcURL || ''
        },
        {
          addToDictionary: (word: string) => {
            const webContentsId = webview.getWebContentsId?.()

            if (typeof webContentsId === 'number') {
              void window.hermesDesktop?.contextMenuGuestAddWord?.({ webContentsId, word })
            }
          },
          copyImage: () => void window.hermesDesktop?.contextMenuCopyImage?.(),
          // The tag's edit commands act on the focused webContents, and the
          // menu click just parked focus on the HOST body — measured live:
          // selectAll() with host focus selected the address bar + chat
          // instead of the page. Focus the webview first, every verb.
          editCommand: (command: 'copy' | 'cut' | 'paste' | 'selectAll') => {
            webview.focus()
            webview[command]?.()
          },
          // Same window-relative pixels as params: Electron subtracts the guest's own offset.
          inspectElement: () => webview.inspectElement?.(Math.round(params.x), Math.round(params.y)),
          replaceMisspelling: (word: string) => webview.replaceMisspelling?.(word)
        }
      )
    }

    webview.addEventListener('console-message', onConsole)
    webview.addEventListener('ipc-message', onGuestExternal)
    webview.addEventListener('context-menu', onGuestContextMenu)
    webview.addEventListener('devtools-closed', onDevToolsClosed)
    webview.addEventListener('devtools-opened', onDevToolsOpened)
    webview.addEventListener('did-fail-load', onFail)
    const stopWatchingDocument = watchPreviewDocumentLifecycle(webview, tabId)
    const stopWatchingLeave = watchLeave(webview)
    const stopWatchingUse = watchPreviewPageUse(webview, tabId)
    const stopWatchingVisits = watchVisitedPages(webview, tabId, pagesOwner)
    webview.addEventListener('did-navigate', onNavigate)
    webview.addEventListener('did-navigate-in-page', onNavigate)
    webview.addEventListener('did-start-loading', onStart)
    webview.addEventListener('did-stop-loading', onStop)
    webview.addEventListener('dom-ready', registerGuest)
    // SPAs title themselves long after the load settles, and a route change
    // renames the page without navigating at all.
    webview.addEventListener('page-title-updated', notePage)
    // #101880: never let a guest reach the native print panel.
    webview.addEventListener('dom-ready', armPrintGuard)
    webview.addEventListener('dom-ready', noteGuestReady)
    webview.addEventListener('did-attach', noteOffscreen)
    host.appendChild(webview)
    navigationRef.current = webview
    webviewRef.current = webview

    return () => {
      steerRef.current?.abort()
      annotateLoopRef.current?.abort()

      if (navigationRef.current === webview) {
        navigationRef.current = null
      }

      registrationActive = false
      if (registeredGuestId !== null) {
        void Promise.resolve(window.hermesDesktop?.previewUblock?.unregisterGuest?.(registeredGuestId)).catch(
          () => undefined
        )
      }
      setGuestWebContentsId(null)

      if (webviewRef.current === webview) {
        webviewRef.current = null
      }

      webview.removeEventListener('console-message', onConsole)
      webview.removeEventListener('ipc-message', onGuestExternal)
      webview.removeEventListener('context-menu', onGuestContextMenu)
      webview.removeEventListener('devtools-closed', onDevToolsClosed)
      webview.removeEventListener('devtools-opened', onDevToolsOpened)
      webview.removeEventListener('did-fail-load', onFail)
      stopWatchingDocument()
      stopWatchingLeave()
      stopWatchingUse()
      stopWatchingVisits()
      webview.removeEventListener('did-navigate', onNavigate)
      webview.removeEventListener('did-navigate-in-page', onNavigate)
      webview.removeEventListener('did-start-loading', onStart)
      webview.removeEventListener('did-stop-loading', onStop)
      webview.removeEventListener('dom-ready', registerGuest)
      webview.removeEventListener('page-title-updated', notePage)
      webview.removeEventListener('dom-ready', armPrintGuard)
      webview.removeEventListener('dom-ready', noteGuestReady)
      webview.removeEventListener('did-attach', noteOffscreen)
      webview.remove()
      setAnnotate(session => (session.mode ? { ...endAnnotateMode(session), stack: emptyAnnotateStack() } : session))
    }
  }, [appendConsoleEntry, consoleState, isRemoteHtml, isWebPreview, noteGuestReady, noteOffscreen, tabId, target.kind, watchLeave])

  // Steers the LIVE guest when the session opens a new URL (#120265): loadURL
  // keeps the webview instance (JS state, cookies, form data, scroll, refs,
  // console/annotate channels) where the effect above used to destroy and
  // rebuild it. Per-page state (annotate pins, console log, history) resets
  // around the load so nothing bleeds across pages. Skipped when the guest
  // already shows the address (an in-page navigation got there first).
  useEffect(() => {
    if (!isWebPreview || isRemoteHtml) {
      return
    }

    const nextUrl = targetUrlRef.current

    const samePage = liveUrlRef.current === nextUrl && shownMachineRef.current === targetMachine

    if (!navigationRef.current?.loadURL || samePage) {
      steerRef.current?.abort()
      return
    }

    annotateLoopRef.current?.abort()
    setDraftNote('')
    setAnnotate(emptyAnnotateSession())
    consoleState.reset()
    setHistory({ back: false, forward: false })
    setCurrentUrl(nextUrl)

    if (tabId) {
      noteTabOpened(tabId, nextUrl)
    }

    navigateTo(nextUrl, 'target')
  }, [consoleState, isRemoteHtml, isWebPreview, navigateTo, tabId, target.url, targetMachine, targetRetries])

  return (
    <aside
      className="relative flex h-full w-full min-w-0 flex-col overflow-hidden bg-transparent text-muted-foreground"
      data-preview-pane=""
      onKeyDown={onPaneKeyDown}
      onMouseDown={event => stepOnMouseButton(event, goBack, goForward)}
      {...(usesWebview && tabId ? { [PREVIEW_BROWSER_ATTR]: tabId } : {})}
    >
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {!embedded && (
          <div className="pointer-events-none flex min-h-(--titlebar-height) items-center gap-1.5 border-b border-border/60 bg-background px-2 py-1">
            <div className="min-w-0 flex-1">
              <Tip label={copy.openTarget(currentUrl)}>
                <a
                  className="pointer-events-auto inline max-w-full truncate text-left text-xs font-medium text-foreground underline-offset-4 decoration-current/20 transition-colors hover:text-primary hover:underline"
                  href={isRemoteHtmlTarget ? undefined : currentUrl}
                  onAuxClick={event => {
                    if (!isRemoteHtmlTarget) {
                      handleExternalAnchorAuxClick(event, currentUrl)
                    }
                  }}
                  onClick={event => {
                    if (isRemoteHtmlTarget) {
                      event.preventDefault()
                      void openPreviewTargetInBrowser(
                        remoteHtml.dataUrl ? { ...target, dataUrl: remoteHtml.dataUrl } : target
                      ).catch(error => notifyError(error, t.preview.unavailable))
                    } else {
                      handleExternalAnchorClick(event, currentUrl)
                    }
                  }}
                  rel="noreferrer"
                  target={isRemoteHtmlTarget ? undefined : '_blank'}
                >
                  {previewLabel || copy.fallbackTitle}
                </a>
              </Tip>
            </div>
          </div>
        )}

        {canRenderHtmlFile && renderMode !== 'source' && (
          <PreviewModeSwitcher
            active="rendered"
            modes={['rendered', 'source']}
            onSelect={mode => selectRenderMode(mode === 'source' ? 'source' : 'preview')}
            trailing={<PreviewFileActions filePath={filePathOf(target)} sessionId={sessionId} />}
          />
        )}

        {usesBrowserIframe && !isBlankPage && <PreviewBrowserFrameHint target={target} />}

        {webSurface && (
          <PreviewBrowserToolbar
            {...pagePrompts.bar}
            annotateMode={annotate.mode}
            blockedRequestCount={
              guestWebContentsId === null ? 0 : (previewUblockBlockedRequestCounts[guestWebContentsId] ?? 0)
            }
            canGoBack={history.back}
            canGoForward={history.forward}
            commentCount={annotate.stack.pins.length}
            consoleOpen={consoleOpen}
            devToolsOpen={devtoolsOpen}
            loadFailed={Boolean(loadError)}
            loading={loading}
            onBack={asUser(tabId, goBack)}
            onClose={onClose}
            onFlushComments={() => void flushComments()}
            onForward={asUser(tabId, goForward)}
            onNavigate={navigateTo}
            onOpenExternal={externalOpenerFor(currentUrl)}
            onOpenUblockDashboard={
              previewUblock.available && previewUblock.rulesetsReady && previewUblock.dashboardUrl
                ? openUblockDashboard
                : undefined
            }
            onOpenUblockPopup={
              previewUblock.available && previewUblock.rulesetsReady && previewUblock.popupUrl
                ? openUblockPopup
                : undefined
            }
            onPopIn={isBrowserWindow() ? () => window.close() : undefined}
            onPopOut={
              target.kind !== 'url' || isBrowserWindow() || !tabId || !canOpenBrowserWindow()
                ? undefined
                : () => popOutBrowserTab(tabId)
            }
            onReload={asUser(tabId, reloadByUser)}
            onStop={stopLoading}
            onToggleAnnotate={toggleAnnotate}
            onToggleConsole={() => consoleState.setOpen(open => !open)}
            onToggleDevTools={toggleDevTools}
            pagesOwner={recentPagesOwnerOfTab(sessionId, tabId)}
            tabId={tabId}
            url={currentUrl}
            zoom={pageZoom}
          />
        )}

        {/* First-open real-profile consent offer — Browser tabs only (URL
            vessels the user browses with), never file/HTML previews. */}
        {target.kind === 'url' && tabId && <RealProfileConsentDialog tabId={tabId} />}

        <div
          className="pointer-events-auto relative min-h-0 flex-1 overflow-hidden bg-transparent"
          ref={previewContentRef}
        >
          <div
            className={cn(
              'absolute inset-0 flex bg-transparent',
              (isRemoteHtml || !isWebPreview || loadError) && 'pointer-events-none opacity-0'
            )}
            ref={hostRef}
          />
          {isRemoteHtml && <RemoteHtmlBody html={remoteHtml} title={target.label || copy.fallbackTitle} />}
          {!isWebPreview && (
            <PreviewDocumentBody
              autoReloadKey={reloads.localAutoReloadKey}
              initialSource={remoteHtml.fullRead}
              onClose={onClose}
              onSelectRendered={canRenderHtmlFile ? () => selectRenderMode('preview') : undefined}
              reloadKey={reloads.localReloadKey}
              sessionId={sessionId}
              tabId={tabId}
              target={target}
            />
          )}
          {isBlankPage && <PreviewStartPage onOpen={navigateTo} owner={recentPagesOwnerOfTab(sessionId, tabId)} />}
          {isWebPreview && loadError && (
            <PreviewLoadError
              consoleOpen={consoleOpen}
              consoleState={consoleState}
              error={loadError}
              onOpenAnyway={() => void openAnyway(webviewRef.current, reloadPreview)}
              onRestartServer={target.kind === 'url' && onRestartServer ? () => void restartServer() : undefined}
              onRetry={reloadPreview}
              restarting={restartingServer}
            />
          )}
          <PreviewPagePrompts {...pagePrompts} />
          <PreviewAnnotateAndConsoleOverlays
            advanced={advanced}
            annotate={annotate}
            consoleBodyRef={consoleBodyRef}
            consoleOpen={consoleOpen}
            consoleShouldStickRef={consoleShouldStickRef}
            consoleState={consoleState}
            copy={copy}
            draftNote={draftNote}
            isWebPreview={isWebPreview}
            loadError={loadError}
            onCancelDraft={() => void cancelAnnotateDraft()}
            onChangeDraft={setDraftNote}
            onFlushComments={() => void flushComments()}
            onSaveDraft={() => void saveAnnotateDraft()}
            onStopAnnotate={stopAnnotate}
            pageZoom={pageZoom}
            portal={portal}
            previewContentRef={previewContentRef}
            startConsoleResize={startConsoleResize}
            usesWebview={usesWebview}
          />
        </div>
      </div>
    </aside>
  )
}

function PreviewAnnotateAndConsoleOverlays({
  advanced,
  annotate,
  consoleBodyRef,
  consoleOpen,
  consoleShouldStickRef,
  consoleState,
  copy,
  draftNote,
  isWebPreview,
  loadError,
  onCancelDraft,
  onChangeDraft,
  onFlushComments,
  onSaveDraft,
  onStopAnnotate,
  pageZoom,
  portal,
  previewContentRef,
  startConsoleResize,
  usesWebview
}: {
  advanced: boolean
  annotate: {
    draft: { rect: { height: number; width: number; x: number; y: number } } | null
    mode: boolean
    stack: { nextNumber: number; pins: readonly unknown[] }
  }
  consoleBodyRef: React.RefObject<HTMLDivElement | null>
  consoleOpen: boolean
  consoleShouldStickRef: React.RefObject<boolean>
  consoleState: ReturnType<typeof previewConsoleState>
  copy: ReturnType<typeof useI18n>['t']['preview']['web']
  draftNote: string
  isWebPreview: boolean
  loadError: unknown
  onCancelDraft: () => void
  onChangeDraft: (note: string) => void
  onFlushComments: () => void
  onSaveDraft: () => void
  onStopAnnotate: () => void
  pageZoom: ReturnType<typeof usePageZoom>['zoom']
  portal: boolean
  previewContentRef: React.RefObject<HTMLDivElement | null>
  startConsoleResize: (event: React.PointerEvent<HTMLDivElement>) => void
  usesWebview: boolean
}) {
  return (
    <>
      {isWebPreview && annotate.draft ? (
        <PreviewAnnotateCard
          {...placeAnnotateCard({
            paneHeight: previewContentRef.current?.clientHeight || 360,
            paneWidth: previewContentRef.current?.clientWidth || 360,
            rect: pageRectInPane(annotate.draft.rect, pageZoom)
          })}
          note={draftNote}
          number={annotate.stack.nextNumber}
          onCancel={onCancelDraft}
          onChange={onChangeDraft}
          onSave={onSaveDraft}
          placeholder={copy.commentPlaceholder}
          saveLabel={copy.saveComment}
          title={copy.commentTitle(annotate.stack.nextNumber)}
        />
      ) : null}
      {portal && annotate.mode && isWebPreview && !loadError ? (
        <PortalAnnotatePill
          commentCount={annotate.stack.pins.length}
          onAdd={onFlushComments}
          onStop={onStopAnnotate}
        />
      ) : null}
      {usesWebview && consoleOpen && (!portal || advanced) && (
        <div
          className={portal ? 'contents [&_.font-mono]:text-xs [&_.font-mono]:leading-relaxed' : 'contents'}
          data-slot="preview-console-host"
        >
          <PreviewConsolePanel
            consoleBodyRef={consoleBodyRef}
            consoleShouldStickRef={consoleShouldStickRef}
            consoleState={consoleState}
            startConsoleResize={startConsoleResize}
          />
        </div>
      )}
    </>
  )
}
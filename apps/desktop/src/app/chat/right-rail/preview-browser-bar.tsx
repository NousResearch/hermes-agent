/**
 * BROWSER BAR: back / forward / reload / address / pop-out (or pop-in) for a
 * URL preview.
 *
 * The Browser tab had no way to move: no history, and the only address on
 * screen was a read-only label. Every other embedded browser (VS Code's Simple
 * Browser included) puts those four controls in one row above the page, so this
 * does too — and it sits with the page it drives rather than on the zone strip,
 * which is shared with every other tab.
 *
 * The console / DevTools toggles moved here for the same reason: they act on
 * THIS page, so they belong beside its address, not on the strip where they
 * were ambiguous the moment a second tab opened. They stay `PaneStripGlyph`
 * buttons, so a glyph here and a glyph on the strip are still the same button.
 */

import { useStore } from '@nanostores/react'
import { type ComponentProps, useState } from 'react'

import { $expandedPane, toggleExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { PaneStripGlyph } from '@/components/ui/pane-tab'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { hostHas } from '@/lib/host-capabilities'
import { ANNOTATE_BLUE } from '@/lib/preview-annotate'
import { cn } from '@/lib/utils'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { usePortalShell } from '@/store/shell-variant'
import { canOpenBrowserWindow, isBrowserWindow } from '@/store/windows'

import { PreviewAddressField } from './preview-address-field'
import { type BarCapture, PreviewCaptureButton } from './preview-capture-button'
import { type PageZoom, PageZoomMenuRow } from './preview-page-zoom'
import { PreviewUblockControls, type PreviewUblockControlsProps } from './preview-ublock-controls'
import { PreviewVaultButton } from './preview-vault-picker'

interface PreviewBrowserBarProps extends PreviewUblockControlsProps {
  nativeControls?: boolean
  annotateMode?: boolean
  canGoBack: boolean
  canGoForward: boolean
  /** The camera or microphone the page was given, and the way to take it back. */
  capture?: BarCapture
  commentCount?: number
  consoleOpen: boolean
  devToolsOpen: boolean
  loading: boolean
  onBack: () => void
  /** The pane's Close — the one visible way out of a full-width Browser. */
  onClose?: () => void
  onFlushComments?: () => void
  onForward: () => void
  onNavigate: (url: string) => void
  onOpenExternal?: () => void
  onPageKey?: (key: KeyboardEvent) => boolean
  onPopIn?: () => void
  onPopOut?: () => void
  onReload: () => void
  /** Ends the load in progress. Not offered over the Webapp's frame, which cannot. */
  onStop?: () => void
  onToggleAnnotate?: () => void
  onToggleConsole: () => void
  onToggleDevTools: () => void
  /** Whose recent pages the address field offers (`recentPagesOwner`). */
  pagesOwner?: string
  /** The Browser tab this bar drives; set = offer the saved-login key button. */
  tabId?: string
  /** The load failed: its error page is on screen, and the field keeps the address it is about. */
  loadFailed?: boolean
  /** The site asking for a password before its page can open; the address field names it. */
  signInUrl?: string
  /** The page's CURRENT address (it moves as the user navigates), not the
   *  target the tab was opened with. */
  url: string
  /** The page's own zoom; unset where a page has none. */
  zoom?: PageZoom
}

export function PreviewBrowserToolbar(props: PreviewBrowserBarProps) {
  const simplified = usePortalShell()
  const nativeControls = hostHas('webviewPreview')

  return nativeControls || simplified ? <PreviewBrowserBar {...props} nativeControls={nativeControls} /> : null
}

/** "Open in browser" for a window that can neither pop out nor pop in. */
export function externalOpenerFor(url: string): (() => void) | undefined {
  return !isBrowserWindow() && !canOpenBrowserWindow() ? () => void window.hermesDesktop?.openExternal(url) : undefined
}

export function PreviewBrowserBar({
  annotateMode = false,
  blockedRequestCount = 0,
  canGoBack,
  canGoForward,
  capture,
  commentCount = 0,
  consoleOpen,
  devToolsOpen,
  loadFailed = false,
  loading,
  nativeControls = true,
  onOpenUblockDashboard,
  onOpenUblockPopup,
  onBack,
  onClose,
  onFlushComments,
  onForward,
  onNavigate,
  onOpenExternal,
  onPageKey,
  onPopIn,
  onPopOut,
  onReload,
  onStop,
  onToggleAnnotate,
  onToggleConsole,
  onToggleDevTools,
  pagesOwner = 'default',
  signInUrl,
  tabId,
  url,
  zoom
}: PreviewBrowserBarProps) {
  const { t } = useI18n()
  const copy = t.preview.web
  const [stopped, setStopped] = useState(0)

  const stop = () => {
    onStop?.()
    setStopped(count => count + 1)
  }

  const portal = usePortalShell()

  return (
    <div
      className={cn(
        'flex shrink-0 items-center border-b border-border/60 bg-background',
        portal
          ? 'min-h-(--portal-row-chrome) gap-0.5 border-ds-hairline bg-transparent px-1.5 py-1'
          : 'min-h-(--titlebar-height) gap-1 px-1.5 py-1'
      )}
      data-portal={portal || undefined}
      data-slot="preview-browser-bar"
    >
      <BrowserHistoryControls
        canGoBack={canGoBack}
        canGoForward={canGoForward}
        copy={copy}
        loading={loading}
        nativeControls={nativeControls}
        onBack={onBack}
        onForward={onForward}
        onReload={onReload}
        onStop={stop}
        portal={portal}
      />
      <PreviewAddressField
        loadFailed={loadFailed}
        loading={loading}
        nativeControls={nativeControls}
        onNavigate={onNavigate}
        onPageKey={onPageKey}
        onStop={stop}
        owner={pagesOwner}
        signInUrl={signInUrl}
        stopped={stopped}
        url={url}
      />
      {/* In both shells: a page must not hold the camera or microphone without a sign and a way out. */}
      {capture ? <PreviewCaptureButton capture={capture} glyph={portal ? PortalBarGlyph : PaneStripGlyph} /> : null}
      <PreviewUblockControls
        blockedRequestCount={blockedRequestCount}
        glyph={portal ? PortalBarGlyph : PaneStripGlyph}
        onOpenUblockDashboard={onOpenUblockDashboard}
        onOpenUblockPopup={onOpenUblockPopup}
      />
      {portal ? (
        <PortalBrowserTrailingControls
          annotateMode={annotateMode}
          consoleOpen={consoleOpen}
          copy={copy}
          devToolsOpen={devToolsOpen}
          nativeControls={nativeControls}
          onClose={onClose}
          onOpenExternal={onOpenExternal}
          onPopIn={onPopIn}
          onPopOut={onPopOut}
          onToggleAnnotate={onToggleAnnotate}
          onToggleConsole={onToggleConsole}
          onToggleDevTools={onToggleDevTools}
          tabId={tabId}
          url={url}
          zoom={zoom}
        />
      ) : (
        <ClassicBrowserTrailingControls
          annotateMode={annotateMode}
          commentCount={commentCount}
          consoleOpen={consoleOpen}
          copy={copy}
          devToolsOpen={devToolsOpen}
          nativeControls={nativeControls}
          onClose={onClose}
          onFlushComments={onFlushComments}
          onOpenExternal={onOpenExternal}
          onPopIn={onPopIn}
          onPopOut={onPopOut}
          onToggleAnnotate={onToggleAnnotate}
          onToggleConsole={onToggleConsole}
          onToggleDevTools={onToggleDevTools}
          tabId={tabId}
          url={url}
        />
      )}
    </div>
  )
}

function BrowserHistoryControls({
  canGoBack,
  canGoForward,
  copy,
  loading,
  nativeControls,
  onBack,
  onForward,
  onReload,
  onStop,
  portal
}: Pick<
  PreviewBrowserBarProps,
  'canGoBack' | 'canGoForward' | 'loading' | 'nativeControls' | 'onBack' | 'onForward' | 'onReload' | 'onStop'
> & { copy: ReturnType<typeof useI18n>['t']['preview']['web']; portal: boolean }) {
  const Glyph = portal ? PortalBarGlyph : PaneStripGlyph
  const stop = portal && nativeControls && loading ? onStop : undefined

  return (
    <>
      {nativeControls && (
        <>
          <Glyph
            disabled={!canGoBack}
            icon={<Codicon name="arrow-left" size="0.8125rem" />}
            label={copy.goBack}
            onSelect={onBack}
          />
          <Glyph
            disabled={!canGoForward}
            icon={<Codicon name="arrow-right" size="0.8125rem" />}
            label={copy.goForward}
            onSelect={onForward}
          />
        </>
      )}
      <Glyph
        icon={stop ? <Codicon name="close" size="0.8125rem" /> : <Codicon name="refresh" size="0.8125rem" spinning={loading} />}
        label={stop ? copy.stopLoading : copy.reload}
        onSelect={stop ?? onReload}
      />
    </>
  )
}

function PortalBrowserTrailingControls({
  annotateMode,
  consoleOpen,
  copy,
  devToolsOpen,
  nativeControls,
  onClose,
  onOpenExternal,
  onPopIn,
  onPopOut,
  onToggleAnnotate,
  onToggleConsole,
  onToggleDevTools,
  tabId,
  url,
  zoom
}: Pick<
  PreviewBrowserBarProps,
  | 'annotateMode'
  | 'consoleOpen'
  | 'devToolsOpen'
  | 'nativeControls'
  | 'onClose'
  | 'onOpenExternal'
  | 'onPopIn'
  | 'onPopOut'
  | 'onToggleAnnotate'
  | 'onToggleConsole'
  | 'onToggleDevTools'
  | 'tabId'
  | 'url'
  | 'zoom'
> & { copy: ReturnType<typeof useI18n>['t']['preview']['web'] }) {
  const { t } = useI18n()

  return (
    <>
      {nativeControls && tabId ? <PreviewVaultButton tabId={tabId} url={url} /> : null}
      {nativeControls && onToggleAnnotate ? (
        <PortalBarGlyph
          active={annotateMode}
          icon={<Codicon name="comment" size="0.8125rem" />}
          label={annotateMode ? copy.annotateOn : copy.annotate}
          onSelect={onToggleAnnotate}
        />
      ) : null}
      {zoom && zoom.percent !== 100 ? (
        <Tip label={copy.resetZoom(zoom.percent)} placement="toolbar">
          <PortalBarButton
            aria-label={copy.resetZoom(zoom.percent)}
            className="w-auto px-1.5 text-xs tabular-nums"
            data-slot="preview-zoom-reset"
            onClick={() => zoom.change('zoom-reset')}
          >
            {zoom.percent}%
          </PortalBarButton>
        </Tip>
      ) : null}
      {tabId ? <ExpandButton copy={copy} tabId={tabId} /> : null}
      <BrowserMoreMenu
        consoleOpen={consoleOpen}
        devToolsOpen={devToolsOpen}
        onOpenExternal={onOpenExternal}
        onPopIn={onPopIn}
        onPopOut={onPopOut}
        onToggleConsole={onToggleConsole}
        onToggleDevTools={onToggleDevTools}
        url={url}
        zoom={zoom}
      />
      {onClose && (
        <PortalBarGlyph icon={<Codicon name="close" size="0.8125rem" />} label={t.common.close} onSelect={onClose} />
      )}
    </>
  )
}

const isBrowserPane = (paneId: string) => paneId.startsWith(`${PREVIEW_TILE_PREFIX}:url:`)

/** Grows the Browser over the whole layout and back. Pure layout, so the Webapp has it too; a file
 *  shown as a page has rows of its own above this bar and keeps its size. */
function ExpandButton({ copy, tabId }: { copy: ReturnType<typeof useI18n>['t']['preview']['web']; tabId: string }) {
  const paneId = `${PREVIEW_TILE_PREFIX}:${tabId}`
  const expanded = useStore($expandedPane) === paneId

  return isBrowserPane(paneId) ? (
    <PortalBarGlyph
      icon={<Codicon name={expanded ? 'screen-normal' : 'screen-full'} size="0.8125rem" />}
      label={expanded ? copy.restoreSize : copy.expand}
      onSelect={() => toggleExpandedPane(paneId, isBrowserPane)}
    />
  ) : null
}

function ClassicBrowserTrailingControls({
  annotateMode,
  commentCount = 0,
  consoleOpen,
  copy,
  devToolsOpen,
  nativeControls,
  onClose,
  onFlushComments,
  onOpenExternal,
  onPopIn,
  onPopOut,
  onToggleAnnotate,
  onToggleConsole,
  onToggleDevTools,
  tabId,
  url
}: Pick<
  PreviewBrowserBarProps,
  | 'annotateMode'
  | 'commentCount'
  | 'consoleOpen'
  | 'devToolsOpen'
  | 'nativeControls'
  | 'onClose'
  | 'onFlushComments'
  | 'onOpenExternal'
  | 'onPopIn'
  | 'onPopOut'
  | 'onToggleAnnotate'
  | 'onToggleConsole'
  | 'onToggleDevTools'
  | 'tabId'
  | 'url'
> & { copy: ReturnType<typeof useI18n>['t']['preview']['web'] }) {
  const { t } = useI18n()

  return (
    <>
      {nativeControls && (
        <>
          {tabId ? <PreviewVaultButton tabId={tabId} url={url} /> : null}
          {onToggleAnnotate ? (
            <PaneStripGlyph
              active={annotateMode}
              icon={<Codicon name="comment" size="0.8125rem" />}
              label={annotateMode ? copy.annotateOn : copy.annotate}
              onSelect={onToggleAnnotate}
            />
          ) : null}
          {annotateMode ? (
            <span
              className="hidden shrink-0 items-center rounded-full px-2 py-0.5 text-[0.625rem] font-semibold tracking-wide text-white uppercase sm:inline-flex"
              data-annotate-status="commenting"
              style={{ background: ANNOTATE_BLUE }}
            >
              {copy.commenting}
            </span>
          ) : null}
          {commentCount > 0 && onFlushComments ? (
            <button
              className="shrink-0 rounded-full px-2 py-0.5 text-[0.6875rem] font-semibold text-white"
              onClick={onFlushComments}
              style={{ background: ANNOTATE_BLUE }}
              type="button"
            >
              {copy.addComments(commentCount)}
            </button>
          ) : null}
          <BrowserWindowAction onOpenExternal={onOpenExternal} onPopIn={onPopIn} onPopOut={onPopOut} />
          <PaneStripGlyph
            active={consoleOpen}
            icon={<Codicon name="terminal" size="0.8125rem" />}
            label={consoleOpen ? copy.hideConsole : copy.showConsole}
            onSelect={onToggleConsole}
          />
          <PaneStripGlyph
            active={devToolsOpen}
            icon={<Codicon name="bug" size="0.8125rem" />}
            label={devToolsOpen ? copy.hideDevTools : copy.openDevTools}
            onSelect={onToggleDevTools}
          />
        </>
      )}
      {onClose && (
        <PaneStripGlyph icon={<Codicon name="close" size="0.8125rem" />} label={t.common.close} onSelect={onClose} />
      )}
    </>
  )
}

/** A Portal bar button: one 24px ghost tile, Brand-selected when it is on. */
function PortalBarButton({ active, className, ...props }: ComponentProps<typeof Button> & { active?: boolean }) {
  return (
    <Button
      aria-pressed={active ?? undefined}
      className={cn(
        'size-6 self-center rounded-ds-control bg-transparent opacity-60 select-none hover:bg-ds-control hover:opacity-100 data-[state=open]:opacity-100 [-webkit-app-region:no-drag]',
        active && 'bg-ds-brand-selected text-ds-brand-ink opacity-100 hover:bg-ds-brand-selected',
        className
      )}
      size="icon-xs"
      type="button"
      variant="ghost"
      {...props}
    />
  )
}

/** Same geometry as every other bar glyph, with the Portal active state. */
function PortalBarGlyph({ active, disabled, icon, label, onSelect }: ComponentProps<typeof PaneStripGlyph>) {
  return (
    <Tip label={label} placement="toolbar">
      <PortalBarButton active={active} aria-label={label} disabled={disabled} onClick={onSelect}>
        {icon}
      </PortalBarButton>
    </Tip>
  )
}

const NON_EXTERNAL_ADDRESS = /^(about|blob|chrome|data|devtools|javascript):/i

/** The `···` menu: the bar controls that do not fit a 380px panel. Developer
 *  rows are Engineer mode only (Figma L2); Default keeps the same menu short. */
function BrowserMoreMenu({
  consoleOpen,
  devToolsOpen,
  onOpenExternal,
  onPopIn,
  onPopOut,
  onToggleConsole,
  onToggleDevTools,
  url,
  zoom
}: Pick<
  PreviewBrowserBarProps,
  | 'consoleOpen'
  | 'devToolsOpen'
  | 'onOpenExternal'
  | 'onPopIn'
  | 'onPopOut'
  | 'onToggleConsole'
  | 'onToggleDevTools'
  | 'url'
  | 'zoom'
>) {
  const { t } = useI18n()
  const copy = t.preview.web
  const advanced = useStore($showsAdvancedChrome)
  const canOpenExternal = Boolean(url) && !NON_EXTERNAL_ADDRESS.test(url)
  const openExternal = canOpenExternal ? (onOpenExternal ?? (() => openExternalLink(url))) : undefined

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <PortalBarButton aria-label="More actions">
          <Codicon name="ellipsis" size="0.8125rem" />
        </PortalBarButton>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-52" data-slot="preview-browser-more" sideOffset={6}>
        {onPopIn ? (
          <DropdownMenuItem onSelect={onPopIn}>
            <Codicon name="screen-normal" size="0.8125rem" />
            <span>{t.preview.popIn}</span>
          </DropdownMenuItem>
        ) : null}
        {onPopOut ? (
          <DropdownMenuItem onSelect={onPopOut}>
            <Codicon name="empty-window" size="0.8125rem" />
            <span>{t.preview.popOut}</span>
          </DropdownMenuItem>
        ) : null}
        <DropdownMenuItem disabled={!openExternal} onSelect={() => openExternal?.()}>
          <Codicon name="link-external" size="0.8125rem" />
          <span>{t.preview.openInBrowser}</span>
        </DropdownMenuItem>
        {zoom ? <PageZoomMenuRow {...zoom} /> : null}
        {advanced ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuLabel data-slot="preview-browser-developer">Developer</DropdownMenuLabel>
            <DropdownMenuItem onSelect={onToggleConsole}>
              <Codicon name="terminal" size="0.8125rem" />
              <span>{consoleOpen ? copy.hideConsole : copy.showConsole}</span>
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={onToggleDevTools}>
              <Codicon name="bug" size="0.8125rem" />
              <span>{devToolsOpen ? copy.hideDevTools : copy.openDevTools}</span>
            </DropdownMenuItem>
          </>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function BrowserWindowAction({
  onOpenExternal,
  onPopIn,
  onPopOut
}: Pick<PreviewBrowserBarProps, 'onOpenExternal' | 'onPopIn' | 'onPopOut'>) {
  const { t } = useI18n()

  const action = onPopIn
    ? { icon: 'screen-normal', label: t.preview.popIn, run: onPopIn }
    : onPopOut
      ? { icon: 'empty-window', label: t.preview.popOut, run: onPopOut }
      : onOpenExternal
        ? { icon: 'link-external', label: t.preview.openInBrowser, run: onOpenExternal }
        : null

  return action ? (
    <PaneStripGlyph icon={<Codicon name={action.icon} size="0.8125rem" />} label={action.label} onSelect={action.run} />
  ) : null
}

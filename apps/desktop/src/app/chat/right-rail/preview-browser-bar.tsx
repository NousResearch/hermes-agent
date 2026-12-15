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
import { type ComponentProps, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { PaneStripGlyph } from '@/components/ui/pane-tab'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { hostHas } from '@/lib/host-capabilities'
import { isSubmitEnter } from '@/lib/ime'
import { ANNOTATE_BLUE } from '@/lib/preview-annotate'
import { cn } from '@/lib/utils'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { usePortalShell } from '@/store/shell-variant'
import { canOpenBrowserWindow, isBrowserWindow } from '@/store/windows'

import { canInspectPreviewSiteData, PreviewSiteDataDialog } from './preview-site-data-dialog'
import { PreviewVaultButton } from './preview-vault-picker'

interface PreviewBrowserBarProps {
  nativeControls?: boolean
  annotateMode?: boolean
  canGoBack: boolean
  canGoForward: boolean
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
  onPopIn?: () => void
  onPopOut?: () => void
  onReload: () => void
  onToggleAnnotate?: () => void
  onToggleConsole: () => void
  onToggleDevTools: () => void
  /** The tab's owning agent (profile key, the one its cookie jar is derived from); set = offer Site data. */
  profile?: string
  /** The Browser tab this bar drives; set = offer the saved-login key button. */
  tabId?: string
  /** The page's CURRENT address (it moves as the user navigates), not the
   *  target the tab was opened with. */
  url: string
}

/**
 * What the user typed, as something a webview can load — or `null` if it isn't
 * loadable. A bare host is the common case in an address bar, and here it is
 * usually a dev server, so loopback gets `http` (nothing is listening on 443
 * and there's no certificate) and anything else gets `https`.
 *
 * The blocklist is deliberately narrow: `javascript:` and `data:` execute in
 * the guest partition rather than navigating it, so an address bar is not the
 * place to reach them. Everything a browser normally loads — including
 * `about:blank` and `file://` — goes through, because this IS a browser and
 * the person typing already owns the machine it runs on.
 */
export function normalizePreviewAddress(value: string): null | string {
  const address = value.trim()

  if (!address) {
    return null
  }

  // `://`, not a leading-scheme regex: `localhost:5173` and `example.com:8080`
  // both match `scheme:` and would be read as an unknown protocol instead of a
  // host and a port. `about:blank` has no `://` either, hence the explicit
  // scheme test before the host guess.
  const scheme = /^(about|blob|chrome|data|devtools|file|ftp|https?|javascript|view-source):/i.exec(address)?.[1]
  const loopback = /^(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?(?:[/?#]|$)/i.test(address)
  const candidate = scheme ? address : `${loopback ? 'http' : 'https'}://${address}`

  // Script-bearing schemes run INSIDE the page the user is looking at (or mint
  // a document with an attacker-chosen body) — that's injection wearing a
  // navigation's clothes, and no browser's address bar honors it either.
  if (scheme && /^(data|javascript)$/i.test(scheme)) {
    return null
  }

  try {
    // A parse failure is the real filter for junk: `://broken`, `htp:/x`, and
    // half-typed nonsense all land here.
    new URL(candidate)

    return candidate
  } catch {
    return null
  }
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
  canGoBack,
  canGoForward,
  commentCount = 0,
  consoleOpen,
  devToolsOpen,
  loading,
  nativeControls = true,
  onBack,
  onClose,
  onFlushComments,
  onForward,
  onNavigate,
  onOpenExternal,
  onPopIn,
  onPopOut,
  onReload,
  onToggleAnnotate,
  onToggleConsole,
  onToggleDevTools,
  profile,
  tabId,
  url
}: PreviewBrowserBarProps) {
  const { t } = useI18n()
  const copy = t.preview.web
  // Null while the field is idle, so the address tracks navigation on its own;
  // a string once the user takes it over, so typing survives a page load.
  const [draft, setDraft] = useState<null | string>(null)
  // The address we asked for and are still waiting on. Without it, committing
  // dropped the field straight back to `url` — the page you were LEAVING —
  // so every navigation flashed the old address before the new one arrived.
  const [pending, setPending] = useState<null | string>(null)
  // Only while the user is typing: a page that navigates itself is never the
  // user's mistake to flag.
  const invalid = draft !== null && draft.trim().length > 0 && !normalizePreviewAddress(draft)
  const shown = draft ?? pending ?? url

  // The page moved (or a redirect landed somewhere else entirely), so the real
  // address supersedes what we asked for.
  useEffect(() => setPending(null), [url])

  const commit = (value: string) => {
    const address = normalizePreviewAddress(value)

    if (!address) {
      return
    }

    setDraft(null)
    setPending(address)
    onNavigate(address)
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
        portal={portal}
      />
      {/* The copy control lives INSIDE the field, on its right edge — the
          same pre-faded inline icon code blocks use, not a toolbar button.
          It copies what the field shows: on a remote gateway, that is the
          reach-resolved address. */}
      <div className="relative min-w-0 flex-1">
        {/* Progress lives IN the field, where the address it belongs to is —
            the reload glyph also spins, but it sits in a row of four and
            reads as chrome rather than as this page's state. */}
        {loading && (
          <Codicon
            className="absolute left-2 top-1/2 -translate-y-1/2 text-muted-foreground"
            name="loading"
            size="0.75rem"
            spinning
          />
        )}
        <Input
          aria-invalid={invalid || undefined}
          aria-label={copy.address}
          className={cn('pr-7', loading && 'pl-6')}
          inputMode="url"
          onBlur={() => setDraft(null)}
          onChange={event => setDraft(event.target.value)}
          onFocus={event => {
            setDraft(shown)
            event.currentTarget.select()
          }}
          onKeyDown={event => {
            if (isSubmitEnter(event)) {
              commit(event.currentTarget.value)
              event.currentTarget.blur()
            }

            if (event.key === 'Escape') {
              setDraft(null)
              event.currentTarget.blur()
            }
          }}
          placeholder={copy.addressPlaceholder}
          size="xs"
          spellCheck={false}
          value={shown}
        />
        <CopyButton
          appearance="inline"
          className="absolute right-1 top-1/2 -translate-y-1/2 rounded-sm p-1"
          iconClassName="size-3"
          label={t.contextMenu.link.copyUrl}
          showLabel={false}
          text={url}
        />
      </div>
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
          onReload={onReload}
          onToggleAnnotate={onToggleAnnotate}
          onToggleConsole={onToggleConsole}
          onToggleDevTools={onToggleDevTools}
          profile={profile}
          tabId={tabId}
          url={url}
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
  portal
}: Pick<
  PreviewBrowserBarProps,
  'canGoBack' | 'canGoForward' | 'loading' | 'nativeControls' | 'onBack' | 'onForward' | 'onReload'
> & { copy: ReturnType<typeof useI18n>['t']['preview']['web']; portal: boolean }) {
  const Glyph = portal ? PortalBarGlyph : PaneStripGlyph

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
        icon={<Codicon name="refresh" size="0.8125rem" spinning={loading} />}
        label={copy.reload}
        onSelect={onReload}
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
  onReload,
  onToggleAnnotate,
  onToggleConsole,
  onToggleDevTools,
  profile,
  tabId,
  url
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
  | 'onReload'
  | 'onToggleAnnotate'
  | 'onToggleConsole'
  | 'onToggleDevTools'
  | 'profile'
  | 'tabId'
  | 'url'
> & { copy: ReturnType<typeof useI18n>['t']['preview']['web'] }) {
  const { t } = useI18n()
  const [siteDataOpen, setSiteDataOpen] = useState(false)
  // A jar to inspect exists only for a native webview tab whose owner is known.
  const siteData = nativeControls && profile && canInspectPreviewSiteData() ? profile : null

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
      <BrowserMoreMenu
        consoleOpen={consoleOpen}
        devToolsOpen={devToolsOpen}
        onOpenExternal={onOpenExternal}
        onPopIn={onPopIn}
        onPopOut={onPopOut}
        onSiteData={siteData ? () => setSiteDataOpen(true) : undefined}
        onToggleConsole={onToggleConsole}
        onToggleDevTools={onToggleDevTools}
        url={url}
      />
      {siteData ? (
        <PreviewSiteDataDialog
          onCleared={onReload}
          onClose={() => setSiteDataOpen(false)}
          open={siteDataOpen}
          profile={siteData}
          url={url}
        />
      ) : null}
      {onClose && (
        <PortalBarGlyph icon={<Codicon name="close" size="0.8125rem" />} label={t.common.close} onSelect={onClose} />
      )}
    </>
  )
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
  onSiteData,
  onToggleConsole,
  onToggleDevTools,
  url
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
> & { onSiteData?: () => void }) {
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
        {onSiteData ? (
          <DropdownMenuItem data-slot="preview-browser-site-data" onSelect={onSiteData}>
            <Codicon name="database" size="0.8125rem" />
            <span>{copy.siteData}</span>
          </DropdownMenuItem>
        ) : null}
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

/**
 * The address field of the browser bar: it shows where the page is, takes an
 * address or words to search for, and in the redesigned shell offers pages the
 * user visited. What was typed is always the first row and the one Enter opens
 * until the user moves to another with the arrow keys.
 */

import { useEffect, useId, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { Input } from '@/components/ui/input'
import { menuItemClass } from '@/components/ui/menu'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { isImeComposing, isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import { matchRecentPages, openedOrigin, type RecentPage, useRecentPages } from '@/store/browser-recents'
import { usePortalShell } from '@/store/shell-variant'

import { resolveTypedAddress, type TypedAddress } from './preview-address'

const MAX_SUGGESTIONS = 6

interface PreviewAddressFieldProps {
  /** The last load failed, so its address stays, to be corrected. */
  loadFailed: boolean
  loading: boolean
  /** False in the Webapp, whose frame cannot show the search site. */
  nativeControls: boolean
  onNavigate: (url: string) => void
  /** A browser key for the page (reload, Back, ...); true when it was one. */
  onPageKey?: (key: KeyboardEvent) => boolean
  onStop: () => void
  /** Whose recent pages to offer (`recentPagesOwner`). */
  owner: string
  /** The site asking for a password before its page can open: named here instead of `url`. */
  signInUrl?: string
  /** Changes when a load was stopped: the address asked for is no longer coming. */
  stopped: number
  url: string
}

export function PreviewAddressField({
  loadFailed,
  loading,
  nativeControls,
  onNavigate,
  onPageKey,
  onStop,
  owner,
  signInUrl,
  stopped,
  url: pageUrl
}: PreviewAddressFieldProps) {
  const url = signInUrl ?? pageUrl
  const { t } = useI18n()
  const copy = t.preview.web
  // Null while the field is idle, so the address tracks navigation on its own;
  // a string once the user takes it over, so typing survives a page load.
  const [draft, setDraft] = useState<null | string>(null)
  // The address we asked for and are still waiting on. Without it, committing
  // dropped the field straight back to `url` — the page you were LEAVING —
  // so every navigation flashed the old address before the new one arrived.
  const [pending, setPending] = useState<null | string>(null)
  const [typed, setTyped] = useState(false)
  const [open, setOpen] = useState(false)
  // 0 is what was typed; a suggestion is only ever reached with the arrow keys.
  const [active, setActive] = useState(0)
  const anchorRef = useRef<HTMLDivElement>(null)
  const listId = useId()
  const portal = usePortalShell()

  const resolve = (value: string) => resolveTypedAddress(value, host => openedOrigin(owner, host))
  const target = draft === null ? null : resolve(draft)
  // Only while the user is typing: a page that navigates itself is never the
  // user's mistake to flag.
  const invalid = draft !== null && draft.trim().length > 0 && !target
  // An empty tab has no address: show the hint instead of `about:blank`.
  const shown = draft ?? pending ?? (/^about:blank\/?$/i.test(url) ? '' : url)

  const suggestions = useSuggestions(owner, portal && open && typed ? draft : null, target)
  const expanded = suggestions.length > 0
  const chosen = expanded ? suggestions[active - 1] : undefined

  // The page moved (or a redirect landed somewhere else entirely), or its load
  // was stopped, so the real address supersedes what we asked for.
  useEffect(() => setPending(null), [pageUrl, stopped])

  // So does a site asking for a password, even at the address the page on screen
  // already has, and a load that ended without another address (opened again, a
  // download). Not the end of a prompt: typing another address ends it too.
  useEffect(() => {
    if (signInUrl || (!loading && !loadFailed)) {
      setPending(null)
    }
  }, [loadFailed, loading, signInUrl])

  const release = () => {
    setDraft(null)
    setTyped(false)
    setOpen(false)
  }

  const go = (to: null | TypedAddress) => {
    release()

    if (to?.search && !nativeControls) {
      openExternalLink(to.url)
    } else if (to) {
      setPending(to.url)
      onNavigate(to.url)
    }
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (!isImeComposing(event) && onPageKey?.(event.nativeEvent)) {
      event.preventDefault()

      // What is being typed stays until the field is left. An address nobody touched follows the page.
      if (!typed) {
        setDraft(null)
      }

      return
    }

    if (expanded && (event.key === 'ArrowDown' || event.key === 'ArrowUp') && !isImeComposing(event)) {
      const rows = suggestions.length + 1

      event.preventDefault()
      setActive((active + (event.key === 'ArrowDown' ? 1 : rows - 1)) % rows)

      return
    }

    if (isSubmitEnter(event)) {
      go(chosen ? { search: false, url: chosen.url } : resolve(event.currentTarget.value))
      event.currentTarget.blur()
    }

    if (event.key === 'Escape') {
      // The field's own: it must not also restore an expanded page or close the sheet around it.
      event.preventDefault()

      if (expanded) {
        setOpen(false)

        return
      }

      if (loading && !typed && nativeControls) {
        onStop()
      }

      release()
      event.currentTarget.blur()
    }
  }

  return (
    <Popover onOpenChange={setOpen} open={expanded}>
      <PopoverAnchor asChild>
        {/* The copy control lives INSIDE the field, on its right edge — the
            same pre-faded inline icon code blocks use, not a toolbar button.
            It copies what the field shows: on a remote gateway, that is the
            reach-resolved address. */}
        <div className="relative min-w-0 flex-1" ref={anchorRef}>
          {/* Progress lives IN the field, where the address it belongs to is. */}
          {loading && (
            <Codicon
              className="absolute left-2 top-1/2 -translate-y-1/2 text-muted-foreground"
              name="loading"
              size="0.75rem"
              spinning
            />
          )}
          <Input
            aria-activedescendant={expanded ? `${listId}-${active}` : undefined}
            aria-autocomplete={portal ? 'list' : undefined}
            aria-controls={expanded ? listId : undefined}
            aria-invalid={invalid || undefined}
            aria-label={copy.address}
            autoComplete="off"
            className={cn('pr-7', loading && 'pl-6')}
            inputMode="url"
            onBlur={release}
            onChange={event => {
              setDraft(event.target.value)
              setTyped(true)
              setOpen(true)
              setActive(0)
            }}
            onFocus={event => {
              setDraft(shown)
              event.currentTarget.select()
            }}
            onKeyDown={onKeyDown}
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
      </PopoverAnchor>
      <PopoverContent
        align="start"
        // A side pane leaves the field a few letters wide; the list needs more.
        className="w-[max(var(--radix-popover-trigger-width),20rem)] max-w-(--radix-popover-content-available-width)"
        // The field keeps the focus and owns Escape; a press in it isn't "outside".
        onCloseAutoFocus={event => event.preventDefault()}
        onEscapeKeyDown={event => event.preventDefault()}
        onInteractOutside={event => {
          if (anchorRef.current?.contains(event.target as Node)) {
            event.preventDefault()
          }
        }}
        onMouseDown={event => event.preventDefault()}
        onOpenAutoFocus={event => event.preventDefault()}
        variant="menu"
      >
        {target && (
          <SuggestionList active={active} id={listId} onPick={go} pages={suggestions} target={target} text={shown} />
        )}
      </PopoverContent>
    </Popover>
  )
}

/** Visited pages that match `text`; none when it is null or would not open. */
function useSuggestions(owner: string, text: null | string, target: null | TypedAddress): RecentPage[] {
  const recent = useRecentPages(owner)

  if (text === null || !target) {
    return []
  }

  return matchRecentPages(recent, text, MAX_SUGGESTIONS + 1)
    .filter(page => page.url !== target.url)
    .slice(0, MAX_SUGGESTIONS)
}

function SuggestionList({
  active,
  id,
  onPick,
  pages,
  target,
  text
}: {
  active: number
  id: string
  onPick: (to: TypedAddress) => void
  pages: RecentPage[]
  /** What the typed text opens: always the first row. */
  target: TypedAddress
  text: string
}) {
  const { t } = useI18n()
  const copy = t.preview.web

  return (
    <div aria-label={copy.recentPages} id={id} role="listbox">
      <SuggestionRow
        icon={target.search ? 'search' : 'globe'}
        id={`${id}-0`}
        onPick={() => onPick(target)}
        selected={active === 0}
        title={target.search ? copy.searchWeb(text.trim()) : target.url}
      />
      {pages.map((page, index) => (
        <SuggestionRow
          icon="history"
          id={`${id}-${index + 1}`}
          key={page.url}
          onPick={() => onPick({ search: false, url: page.url })}
          selected={active === index + 1}
          {...recentPageText(page)}
        />
      ))}
    </div>
  )
}

/** A page's title over its address, or the address alone when it has no title. */
export function recentPageText(page: RecentPage): { detail?: string; title: string } {
  const address = page.url.replace(/^https?:\/\//, '').replace(/\/$/, '')

  return page.title ? { detail: address, title: page.title } : { title: address }
}

function SuggestionRow({
  detail,
  icon,
  id,
  onPick,
  selected,
  title
}: {
  detail?: string
  icon: string
  id: string
  onPick: () => void
  selected: boolean
  title: string
}) {
  return (
    <div
      aria-selected={selected}
      className={cn(
        menuItemClass,
        'min-w-0 cursor-default hover:bg-(--ui-control-hover-background)',
        selected && 'bg-(--ui-control-active-background) text-foreground'
      )}
      id={id}
      onClick={onPick}
      role="option"
    >
      <Codicon className="shrink-0 text-(--ui-text-tertiary)" name={icon} size="0.8125rem" />
      <span className="min-w-0 flex-1">
        <span className="block truncate">{title}</span>
        {detail ? <span className="block truncate text-[0.6875rem] text-(--ui-text-tertiary)">{detail}</span> : null}
      </span>
    </div>
  )
}

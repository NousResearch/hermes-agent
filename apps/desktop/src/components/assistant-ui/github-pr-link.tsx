import './github-pr-link.css'

import { useStore } from '@nanostores/react'
import {
  IconGitBranch,
  IconGitMerge,
  IconGitPullRequest,
  IconGitPullRequestClosed,
  IconGitPullRequestDraft,
  IconLock
} from '@tabler/icons-react'
import { atom } from 'nanostores'
import {
  type ComponentProps,
  type ReactNode,
  type RefObject,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState
} from 'react'
import { createPortal } from 'react-dom'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useI18n } from '@/i18n'
import type { GithubPrLinkCopy } from '@/i18n/types_github_pr'
import { browserUiScale, layoutViewport, onBrowserZoomSettled, toLayoutRect } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { ExternalLink } from '@/lib/external-link'
import {
  type GithubPrPreview,
  type GithubPrRef,
  type GithubPrState,
  isRestatedPrLabel,
  useGithubPrPreview
} from '@/lib/github-pr-links'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import { $findInPage } from '@/store/find-in-page'

// Same rhythm as the sidebar's subagent popover (WCAG 1.4.13): a short hover delay so a pointer
// crossing the transcript does not flash cards, and a grace period that lets the pointer travel
// from the link into the card.
export const PR_CARD_OPEN_DELAY_MS = 240
export const PR_CARD_HIDE_GRACE_MS = 160
const CARD_GAP_PX = 6
const VIEWPORT_MARGIN_PX = 8
// A link starts its lookup once within this distance of the visible transcript.
const NEAR_VIEWPORT_MARGIN = '200px'

const STATE_ICON: Record<GithubPrState, typeof IconGitMerge> = {
  closed: IconGitPullRequestClosed,
  draft: IconGitPullRequestDraft,
  merged: IconGitMerge,
  open: IconGitPullRequest
}

export function prStateLabel(copy: GithubPrLinkCopy, state: GithubPrState): string {
  return {
    closed: copy.stateClosed,
    draft: copy.stateDraft,
    merged: copy.stateMerged,
    open: copy.stateOpen
  }[state]
}

// ── one card at a time, shared by every PR link ───────────────────────────────────────────────────

interface CardTarget {
  anchorEl: HTMLElement
  cardId: string
  /** Runs when the card actually opens (after the hover delay): re-asks a stale or failed preview. */
  onOpen?: () => void
}

export const $githubPrCardTarget = atom<CardTarget | null>(null)

let openTimer: null | number = null
let hideTimer: null | number = null
// The link under the pointer, directly or through its card. It and keyboard focus inside the link each
// hold the card open; a hide waits until both have left, and Escape dismisses it regardless.
let pointerAnchor: HTMLElement | null = null

function clearTimers() {
  if (openTimer !== null) {
    window.clearTimeout(openTimer)
    openTimer = null
  }

  if (hideTimer !== null) {
    window.clearTimeout(hideTimer)
    hideTimer = null
  }
}

function heldOpen({ anchorEl }: CardTarget): boolean {
  return pointerAnchor === anchorEl || anchorEl.contains(document.activeElement)
}

function scheduleOpen(target: CardTarget, immediate = false) {
  clearTimers()

  if (immediate || $githubPrCardTarget.get()?.anchorEl === target.anchorEl) {
    target.onOpen?.()
    $githubPrCardTarget.set(target)

    return
  }

  // A pointer sweeping across a paragraph of links asks nothing: only a link still held after the
  // delay re-asks its preview.
  openTimer = window.setTimeout(() => {
    openTimer = null

    if (target.anchorEl.isConnected && heldOpen(target)) {
      target.onOpen?.()
      $githubPrCardTarget.set(target)

      return
    }

    const shown = $githubPrCardTarget.get()

    if (shown && !heldOpen(shown)) {
      $githubPrCardTarget.set(null)
    }
  }, PR_CARD_OPEN_DELAY_MS)
}

function cancelHide() {
  if (hideTimer !== null) {
    window.clearTimeout(hideTimer)
    hideTimer = null
  }
}

function scheduleHide(immediate = false) {
  if (immediate) {
    clearTimers()
    $githubPrCardTarget.set(null)

    return
  }

  if (openTimer !== null) {
    // Leaving before the delay elapsed: nothing opens.
    window.clearTimeout(openTimer)
    openTimer = null
  }

  cancelHide()
  hideTimer = window.setTimeout(() => {
    hideTimer = null
    const target = $githubPrCardTarget.get()

    if (target && !heldOpen(target)) {
      $githubPrCardTarget.set(null)
    }
  }, PR_CARD_HIDE_GRACE_MS)
}

export function closeGithubPrCard() {
  pointerAnchor = null
  scheduleHide(true)
}

/** Below the link when it fits, else above; clamped inside the window's 8px margins. */
export function placeGithubPrCard(
  anchor: Pick<DOMRect, 'bottom' | 'left' | 'right' | 'top'>,
  card: { height: number; width: number },
  viewport: { height: number; width: number },
  rtl = false
): { left: number; placement: 'above' | 'below'; top: number } {
  const below = anchor.bottom + CARD_GAP_PX
  const above = anchor.top - CARD_GAP_PX - card.height
  const fitsBelow = below + card.height <= viewport.height - VIEWPORT_MARGIN_PX
  const placement = fitsBelow || above < VIEWPORT_MARGIN_PX ? 'below' : 'above'
  const rawTop = placement === 'below' ? below : above
  const maxTop = Math.max(VIEWPORT_MARGIN_PX, viewport.height - card.height - VIEWPORT_MARGIN_PX)
  const rawLeft = rtl ? anchor.right - card.width : anchor.left
  const maxLeft = Math.max(VIEWPORT_MARGIN_PX, viewport.width - card.width - VIEWPORT_MARGIN_PX)

  return {
    left: Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxLeft, rawLeft))),
    placement,
    top: Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxTop, rawTop)))
  }
}

// ── card ──────────────────────────────────────────────────────────────────────────────────────────

/** The card's content: a state-led header band (like the subagent popover's status row), the title
 *  and description, then a dense footer with the branch flow, author, age and line delta. */
export function GithubPrCardBody({
  copy,
  data,
  locale,
  now = Date.now()
}: {
  copy: GithubPrLinkCopy
  data: GithubPrPreview
  locale?: string
  now?: number
}) {
  const Icon = STATE_ICON[data.state]
  const hasStats = data.additions !== null && data.deletions !== null
  const updated = Date.parse(data.updatedAt)
  const age = Number.isFinite(updated) ? relativeTime(updated, now, locale) : ''

  return (
    <>
      <div className="github-pr-card-band">
        <Icon aria-hidden className="github-pr-card-glyph" stroke={2} />
        <span className="github-pr-card-state" data-pr-state={data.state}>
          {prStateLabel(copy, data.state)}
        </span>
        <span className="github-pr-card-number">#{data.number}</span>
        <span className="github-pr-card-repo" title={`${data.owner}/${data.repo}`}>
          <span className="github-pr-card-repo-name">
            {data.owner}/{data.repo}
          </span>
          {data.isPrivate && (
            <IconLock aria-label={copy.privateRepo} className="github-pr-card-lock" role="img" stroke={2} />
          )}
        </span>
      </div>
      <div className="github-pr-card-body">
        <div className="github-pr-card-title">{data.title}</div>
        {data.bodyExcerpt && <p className="github-pr-card-excerpt">{data.bodyExcerpt}</p>}
      </div>
      <div className="github-pr-card-foot">
        {data.headRef && data.baseRef && (
          <div className="github-pr-card-row github-pr-card-branch" title={`${data.headRef} → ${data.baseRef}`}>
            <IconGitBranch aria-label={copy.branch} className="github-pr-card-row-icon" role="img" stroke={2} />
            <span className="github-pr-card-ref github-pr-card-head">{data.headRef}</span>
            <span aria-hidden="true" className="github-pr-card-arrow">
              →
            </span>
            <span className="github-pr-card-ref">{data.baseRef}</span>
          </div>
        )}
        <div className="github-pr-card-row">
          <span className="github-pr-card-who">
            {data.author && <span className="github-pr-card-author">@{data.author}</span>}
            {data.author && age && (
              <span aria-hidden="true" className="github-pr-card-dot">
                ·
              </span>
            )}
            {age && <span className="github-pr-card-age">{age}</span>}
          </span>
          {hasStats && (
            <span className="github-pr-card-delta">
              <span className="github-pr-card-add">+{data.additions}</span>
              <span className="github-pr-card-del">−{data.deletions}</span>
            </span>
          )}
        </div>
      </div>
    </>
  )
}

function GithubPrCard({ anchorEl, cardId, data }: { anchorEl: HTMLElement; cardId: string; data: GithubPrPreview }) {
  const { locale, t } = useI18n()
  const cardRef = useRef<HTMLDivElement | null>(null)
  const [coords, setCoords] = useState<{ left: number; placement: 'above' | 'below'; top: number } | null>(null)

  // Escape belongs to the open card: claimed on the window's capture phase, ahead of the composer's
  // own Esc (stop the turn), and registered as a layer so the global dispatcher yields too. A dialog
  // or menu holding focus keeps its own Escape, and so does an open Find in Page bar: its window
  // listener ignores `defaultPrevented`, so claiming the key here would close both with one press.
  useEffect(() => {
    const releaseLayer = pushEscapeLayer(ESCAPE_PRIORITY.linkCard)

    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== 'Escape' ||
        event.defaultPrevented ||
        $findInPage.get().active ||
        !isTopEscapeLayer(ESCAPE_PRIORITY.linkCard) ||
        (event.target instanceof Element && event.target.closest(OVERLAY_SURFACE))
      ) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      closeGithubPrCard()
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => {
      window.removeEventListener('keydown', onKeyDown, true)
      releaseLayer()
    }
  }, [])

  useLayoutEffect(() => {
    const update = () => {
      const el = cardRef.current
      const rawRect = anchorEl.getClientRects()[0] ?? anchorEl.getBoundingClientRect()
      const rect = toLayoutRect(rawRect, browserUiScale(anchorEl))

      setCoords(
        placeGithubPrCard(
          rect,
          { height: el?.offsetHeight || 160, width: el?.offsetWidth || 336 },
          layoutViewport(undefined, el ?? anchorEl),
          document.documentElement.dir === 'rtl'
        )
      )
    }

    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', update, true)
    const unsubscribeZoom = onBrowserZoomSettled(update)

    return () => {
      unsubscribeZoom()
      window.removeEventListener('resize', update)
      window.removeEventListener('scroll', update, true)
    }
  }, [anchorEl, data])

  return createPortal(
    <div
      className="github-pr-card"
      data-placement={coords?.placement}
      data-positioned={coords ? 'true' : undefined}
      data-pr-state={data.state}
      data-slot="github-pr-card"
      id={cardId}
      onMouseEnter={() => {
        pointerAnchor = anchorEl
        cancelHide()
      }}
      onMouseLeave={() => {
        pointerAnchor = null
        scheduleHide()
      }}
      ref={cardRef}
      role="tooltip"
      style={coords ? { left: `${coords.left}px`, top: `${coords.top}px` } : undefined}
    >
      <GithubPrCardBody copy={t.githubPrLink} data={data} locale={locale} />
    </div>,
    document.body
  )
}

// ── near-viewport latch, one observer shared by every PR link ─────────────────────────────────────

let nearObserver: IntersectionObserver | null = null
const nearCallbacks = new Map<Element, () => void>()

function stopWatching(el: Element) {
  if (!nearCallbacks.delete(el)) {
    return
  }

  nearObserver?.unobserve(el)

  if (nearCallbacks.size === 0) {
    nearObserver?.disconnect()
    nearObserver = null
  }
}

/** Calls `onNear` once `el` comes within `NEAR_VIEWPORT_MARGIN` of the viewport; returns a cancel. */
function watchNearViewport(el: Element, onNear: () => void): () => void {
  nearObserver ??= new IntersectionObserver(
    entries => {
      for (const entry of entries) {
        const callback = entry.isIntersecting ? nearCallbacks.get(entry.target) : undefined

        if (callback) {
          stopWatching(entry.target)
          callback()
        }
      }
    },
    { rootMargin: NEAR_VIEWPORT_MARGIN, scrollMargin: NEAR_VIEWPORT_MARGIN }
  )
  nearCallbacks.set(el, onNear)
  nearObserver.observe(el)

  return () => stopWatching(el)
}

/** True once the element has neared the viewport, or the user hovered / focused it (`latch`);
 *  stays true. Without `IntersectionObserver` every link counts as near. */
function useNearViewport(ref: RefObject<HTMLElement | null>): [boolean, () => void] {
  const [near, setNear] = useState(() => typeof IntersectionObserver === 'undefined')
  const latch = useCallback(() => setNear(true), [])

  useEffect(() => {
    const el = ref.current

    if (near || !el) {
      return
    }

    return watchNearViewport(el, latch)
  }, [latch, near, ref])

  return [near, latch]
}

// ── inline chip ───────────────────────────────────────────────────────────────────────────────────

interface GithubPrLinkProps extends Omit<ComponentProps<'a'>, 'children' | 'href' | 'target'> {
  /** The authored link children, kept when they say more than the PR number. */
  children?: ReactNode
  /** Plain text of the authored children (empty for a bare autolink). */
  label: string
  prRef: GithubPrRef
  href: string
}

/** A GitHub pull-request link: `PR #N` (or the authored label) led by a state-coloured PR glyph, the
 *  only visible state in prose, plus a hover / focus card with the PR's details. It reads and opens
 *  like every other chat link. */
export function GithubPrLink({ children, className, href, label, prRef, ...rest }: GithubPrLinkProps) {
  const { t } = useI18n()
  // A session tile's transcript asks its own gateway and profile, not the foreground window's.
  const scope = useComposerScope()
  const wrapperRef = useRef<HTMLSpanElement | null>(null)
  // Only links near the viewport ask GitHub; a long transcript's off-screen links wait.
  const [near, latchNear] = useNearViewport(wrapperRef)

  const { entry, recheck } = useGithubPrPreview(
    prRef,
    { connectionId: scope.connectionId, profile: scope.profile },
    near
  )

  const data = entry?.status === 'ready' ? entry.data : null
  const state = data?.state
  const shortened = isRestatedPrLabel(label, prRef)
  const cardId = `github-pr-card-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const target = useStore($githubPrCardTarget)
  const open = Boolean(data && target && target.anchorEl === wrapperRef.current)
  const Icon = STATE_ICON[state ?? 'open']

  useEffect(
    () => () => {
      const el = wrapperRef.current

      if (el && pointerAnchor === el) {
        pointerAnchor = null
      }

      if (el && $githubPrCardTarget.get()?.anchorEl === el) {
        $githubPrCardTarget.set(null)
      }
    },
    []
  )

  // The hover / focus request stands while the preview loads: the card renders once data arrives if
  // the link is still held (leaving or blurring clears the target first). Hovering or focusing a link
  // that has not loaded yet loads it; stale or retryable data is re-asked only when the card opens.
  const request = (immediate: boolean) => {
    const el = wrapperRef.current

    latchNear()

    if (el) {
      scheduleOpen({ anchorEl: el, cardId, onOpen: recheck }, immediate)
    }
  }

  return (
    <span
      className={cn('github-pr-link', className)}
      data-pr-state={state}
      data-shortened={shortened ? 'true' : undefined}
      data-slot="github-pr-link"
      onBlur={() => scheduleHide()}
      onFocus={event => {
        if (event.target instanceof HTMLElement && event.target.matches(':focus-visible')) {
          request(true)
        }
      }}
      onMouseEnter={() => {
        pointerAnchor = wrapperRef.current
        request(false)
      }}
      onMouseLeave={() => {
        pointerAnchor = null
        scheduleHide()
      }}
      ref={wrapperRef}
    >
      <ExternalLink
        aria-describedby={open ? cardId : undefined}
        className="github-pr-link-anchor"
        href={href}
        onClick={() => closeGithubPrCard()}
        title={data ? undefined : href}
        {...rest}
      >
        {/* The state-coloured glyph is the only visible state in prose; it names the state for
            assistive tech, so the link reads "Merged, PR #164443" without extra visible text. */}
        {state ? (
          <Icon
            aria-label={prStateLabel(t.githubPrLink, state)}
            className="github-pr-link-icon"
            role="img"
            stroke={2}
          />
        ) : (
          <Icon aria-hidden className="github-pr-link-icon" stroke={2} />
        )}
        {shortened ? `PR #${prRef.number}` : children}
      </ExternalLink>
      {open && data && wrapperRef.current && <GithubPrCard anchorEl={wrapperRef.current} cardId={cardId} data={data} />}
    </span>
  )
}

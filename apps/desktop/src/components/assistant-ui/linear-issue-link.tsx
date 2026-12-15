import './linear-issue-link.css'

import { useStore } from '@nanostores/react'
import {
  IconAlertSquareRounded,
  IconAntennaBars3,
  IconAntennaBars4,
  IconAntennaBars5,
  IconCircle,
  IconCircleCheck,
  IconCircleDashed,
  IconCircleDot,
  IconCircleX,
  IconProgress,
  IconUser
} from '@tabler/icons-react'
import { atom } from 'nanostores'
import {
  type ComponentProps,
  type CSSProperties,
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
import type { LinearIssueLinkCopy } from '@/i18n/types_linear_issue'
import { browserUiScale, layoutViewport, onBrowserZoomSettled, toLayoutRect } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { ExternalLink } from '@/lib/external-link'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import {
  isRestatedLinearIssueLabel,
  type LinearIssueLabel,
  type LinearIssuePreview,
  type LinearIssueRef,
  type LinearIssueStateType,
  useLinearIssuePreview
} from '@/lib/linear-issue-links'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import { $findInPage } from '@/store/find-in-page'

import { $githubPrCardTarget, closeGithubPrCard, placeGithubPrCard } from './github-pr-link'

// Same rhythm as the PR card and the sidebar's subagent popover (WCAG 1.4.13): a short hover delay so
// a pointer crossing the transcript does not flash cards, and a grace period that lets the pointer
// travel from the link into the card.
export const LINEAR_CARD_OPEN_DELAY_MS = 240
export const LINEAR_CARD_HIDE_GRACE_MS = 160
// A link starts its lookup once within this distance of the visible transcript.
const NEAR_VIEWPORT_MARGIN = '200px'
// At most this many label tags in the card's footer; the rest are left to Linear itself.
const MAX_LABELS = 2
const SAFE_HEX_RE = /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i

type TablerIcon = typeof IconCircle

const STATE_ICON: Record<LinearIssueStateType, TablerIcon> = {
  backlog: IconCircleDashed,
  canceled: IconCircleX,
  completed: IconCircleCheck,
  started: IconProgress,
  triage: IconCircleDot,
  unstarted: IconCircle
}

const PRIORITY_ICON: Record<number, TablerIcon> = {
  1: IconAlertSquareRounded,
  2: IconAntennaBars5,
  3: IconAntennaBars4,
  4: IconAntennaBars3
}

export function linearStateFallbackLabel(copy: LinearIssueLinkCopy, stateType: LinearIssueStateType): string {
  return {
    backlog: copy.stateBacklog,
    canceled: copy.stateCanceled,
    completed: copy.stateCompleted,
    started: copy.stateStarted,
    triage: copy.stateTriage,
    unstarted: copy.stateUnstarted
  }[stateType]
}

/** The team's own state name (`In Review`), else the localized name of its state type. */
export function linearStateLabel(copy: LinearIssueLinkCopy, data: LinearIssuePreview): string {
  return data.stateName || linearStateFallbackLabel(copy, data.stateType)
}

export function linearPriorityLabel(copy: LinearIssueLinkCopy, priority: number): string {
  return [copy.priorityUrgent, copy.priorityHigh, copy.priorityMedium, copy.priorityLow][priority - 1] ?? ''
}

// ── one card at a time, shared by every issue link (and with the PR card) ────────────────────────

interface CardTarget {
  anchorEl: HTMLElement
  cardId: string
  /** Runs when the card actually opens (after the hover delay): re-asks a stale or failed preview. */
  onOpen?: () => void
}

export const $linearIssueCardTarget = atom<CardTarget | null>(null)

let openTimer: null | number = null
let hideTimer: null | number = null
// The link under the pointer, directly or through its card. It and keyboard focus inside the link
// each hold the card open; a hide waits until both have left, and Escape dismisses it regardless.
let pointerAnchor: HTMLElement | null = null

function clearOpenTimer() {
  if (openTimer !== null) {
    window.clearTimeout(openTimer)
    openTimer = null
  }
}

function cancelHide() {
  if (hideTimer !== null) {
    window.clearTimeout(hideTimer)
    hideTimer = null
  }
}

function heldOpen({ anchorEl }: CardTarget): boolean {
  return pointerAnchor === anchorEl || anchorEl.contains(document.activeElement)
}

/** Opens a card, closing any open PR card first: one hover card at a time across the chat. */
function showCard(target: CardTarget) {
  target.onOpen?.()
  closeGithubPrCard()
  $linearIssueCardTarget.set(target)
}

function scheduleOpen(target: CardTarget, immediate = false) {
  clearOpenTimer()
  cancelHide()

  if (immediate || $linearIssueCardTarget.get()?.anchorEl === target.anchorEl) {
    showCard(target)

    return
  }

  // A pointer sweeping across a paragraph of links asks nothing: only a link still held after the
  // delay re-asks its preview.
  openTimer = window.setTimeout(() => {
    openTimer = null

    if (target.anchorEl.isConnected && heldOpen(target)) {
      showCard(target)

      return
    }

    const shown = $linearIssueCardTarget.get()

    if (shown && !heldOpen(shown)) {
      $linearIssueCardTarget.set(null)
    }
  }, LINEAR_CARD_OPEN_DELAY_MS)
}

function scheduleHide(immediate = false) {
  clearOpenTimer()
  cancelHide()

  if (immediate) {
    $linearIssueCardTarget.set(null)

    return
  }

  hideTimer = window.setTimeout(() => {
    hideTimer = null
    const target = $linearIssueCardTarget.get()

    if (target && !heldOpen(target)) {
      $linearIssueCardTarget.set(null)
    }
  }, LINEAR_CARD_HIDE_GRACE_MS)
}

export function closeLinearIssueCard() {
  pointerAnchor = null
  scheduleHide(true)
}

// A PR card opening elsewhere in the chat takes over: one hover card at a time. Listening here, not
// in the card, also drops a Linear request still loading or waiting out its open delay, so it can't
// open beside the PR card later.
$githubPrCardTarget.listen(target => {
  if (target) {
    closeLinearIssueCard()
  }
})

// ── card ──────────────────────────────────────────────────────────────────────────────────────────

function safeLabelColor(color: string): string | undefined {
  return SAFE_HEX_RE.test(color) ? color : undefined
}

function LabelTag({ label }: { label: LinearIssueLabel }) {
  const color = safeLabelColor(label.color)

  return (
    <span className="linear-issue-card-label" title={label.name}>
      {color && (
        <span
          aria-hidden="true"
          className="linear-issue-card-label-dot"
          style={{ '--linear-label-dot': color } as CSSProperties}
        />
      )}
      <span className="linear-issue-card-label-name">{label.name}</span>
    </span>
  )
}

function CardBand({ copy, data }: { copy: LinearIssueLinkCopy; data: LinearIssuePreview }) {
  const Icon = STATE_ICON[data.stateType]
  const context = data.projectName || data.teamName || data.workspace

  return (
    <div className="linear-issue-card-band">
      <Icon aria-hidden className="linear-issue-card-glyph" stroke={2} />
      <span className="linear-issue-card-state">{linearStateLabel(copy, data)}</span>
      <span className="linear-issue-card-identifier">{data.identifier}</span>
      {context && (
        <span className="linear-issue-card-context" title={context}>
          {context}
        </span>
      )}
    </div>
  )
}

function PriorityRow({ copy, data }: { copy: LinearIssueLinkCopy; data: LinearIssuePreview }) {
  const PriorityIcon = PRIORITY_ICON[data.priority]
  const labels = data.labels.slice(0, MAX_LABELS)

  if (!PriorityIcon && labels.length === 0) {
    return null
  }

  return (
    <div className="linear-issue-card-row">
      {PriorityIcon && (
        <span className="linear-issue-card-priority" data-priority={data.priority}>
          <PriorityIcon aria-label={copy.priority} className="linear-issue-card-row-icon" role="img" stroke={2} />
          {linearPriorityLabel(copy, data.priority)}
        </span>
      )}
      {labels.length > 0 && (
        <span aria-label={copy.labels} className="linear-issue-card-labels" role="group">
          {labels.map(label => (
            <LabelTag key={label.name} label={label} />
          ))}
        </span>
      )}
    </div>
  )
}

function WhoRow({ age, copy, data }: { age: string; copy: LinearIssueLinkCopy; data: LinearIssuePreview }) {
  if (!data.assignee && !age) {
    return null
  }

  return (
    <div className="linear-issue-card-row">
      <span className="linear-issue-card-who">
        {data.assignee && (
          <>
            <IconUser aria-label={copy.assignee} className="linear-issue-card-row-icon" role="img" stroke={2} />
            <span className="linear-issue-card-assignee">{data.assignee}</span>
          </>
        )}
        {data.assignee && age && (
          <span aria-hidden="true" className="linear-issue-card-dot">
            ·
          </span>
        )}
        {age && <span className="linear-issue-card-age">{age}</span>}
      </span>
    </div>
  )
}

/** The card's content: a state-led header band, the title and description, then a dense footer
 *  with priority, labels, assignee and age. */
export function LinearIssueCardBody({
  copy,
  data,
  locale,
  now = Date.now()
}: {
  copy: LinearIssueLinkCopy
  data: LinearIssuePreview
  locale?: string
  now?: number
}) {
  const updated = Date.parse(data.updatedAt)
  const age = Number.isFinite(updated) ? relativeTime(updated, now, locale) : ''

  return (
    <>
      <CardBand copy={copy} data={data} />
      <div className="linear-issue-card-body">
        <div className="linear-issue-card-title">{data.title}</div>
        {data.bodyExcerpt && <p className="linear-issue-card-excerpt">{data.bodyExcerpt}</p>}
      </div>
      <div className="linear-issue-card-foot">
        <PriorityRow copy={copy} data={data} />
        <WhoRow age={age} copy={copy} data={data} />
      </div>
    </>
  )
}

/** Escape belongs to the open card: claimed on the window's capture phase, ahead of the composer's
 *  own Esc, and registered as a layer so the global dispatcher yields too. A dialog or menu holding
 *  focus keeps its own Escape, and so does an open Find in Page bar. */
function useCardEscape() {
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
      closeLinearIssueCard()
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => {
      window.removeEventListener('keydown', onKeyDown, true)
      releaseLayer()
    }
  }, [])
}

type CardCoords = ReturnType<typeof placeGithubPrCard>

function useCardPosition(
  anchorEl: HTMLElement,
  cardRef: RefObject<HTMLDivElement | null>,
  data: LinearIssuePreview
): CardCoords | null {
  const [coords, setCoords] = useState<CardCoords | null>(null)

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
  }, [anchorEl, cardRef, data])

  return coords
}

function LinearIssueCard({
  anchorEl,
  cardId,
  data
}: {
  anchorEl: HTMLElement
  cardId: string
  data: LinearIssuePreview
}) {
  const { locale, t } = useI18n()
  const cardRef = useRef<HTMLDivElement | null>(null)
  const coords = useCardPosition(anchorEl, cardRef, data)

  useCardEscape()

  return createPortal(
    <div
      className="linear-issue-card"
      data-linear-state={data.stateType}
      data-placement={coords?.placement}
      data-positioned={coords ? 'true' : undefined}
      data-slot="linear-issue-card"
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
      <LinearIssueCardBody copy={t.linearIssueLink} data={data} locale={locale} />
    </div>,
    document.body
  )
}

// ── near-viewport latch, one observer shared by every issue link ──────────────────────────────────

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

function onNearEntries(entries: IntersectionObserverEntry[]) {
  for (const entry of entries) {
    const callback = entry.isIntersecting ? nearCallbacks.get(entry.target) : undefined

    if (callback) {
      stopWatching(entry.target)
      callback()
    }
  }
}

/** Calls `onNear` once `el` comes within `NEAR_VIEWPORT_MARGIN` of the viewport; returns a cancel. */
function watchNearViewport(el: Element, onNear: () => void): () => void {
  nearObserver ??= new IntersectionObserver(onNearEntries, {
    rootMargin: NEAR_VIEWPORT_MARGIN,
    scrollMargin: NEAR_VIEWPORT_MARGIN
  })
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

// ── inline link ───────────────────────────────────────────────────────────────────────────────────

function useReleaseOnUnmount(wrapperRef: RefObject<HTMLSpanElement | null>) {
  useEffect(
    () => () => {
      const el = wrapperRef.current

      if (el && pointerAnchor === el) {
        pointerAnchor = null
      }

      if (el && $linearIssueCardTarget.get()?.anchorEl === el) {
        $linearIssueCardTarget.set(null)
      }
    },
    [wrapperRef]
  )
}

function StateGlyph({ copy, data }: { copy: LinearIssueLinkCopy; data: LinearIssuePreview | null }) {
  if (!data) {
    // Before (or without) an answer: a quiet neutral glyph that names nothing.
    return <IconCircleDashed aria-hidden className="linear-issue-link-icon" stroke={2} />
  }

  const Icon = STATE_ICON[data.stateType]

  // The state-coloured glyph is the only visible state in prose; it names the state for assistive
  // tech, so the link reads "In Progress, HADESK-455" without extra visible text.
  return <Icon aria-label={linearStateLabel(copy, data)} className="linear-issue-link-icon" role="img" stroke={2} />
}

interface LinearIssueLinkProps extends Omit<ComponentProps<'a'>, 'children' | 'href' | 'target'> {
  /** The authored link children, kept when they say more than the identifier. */
  children?: ReactNode
  /** Plain text of the authored children (empty for a bare autolink). */
  label: string
  issueRef: LinearIssueRef
  href: string
}

/** A Linear issue link: the identifier (or the authored label) led by a state-coloured workflow
 *  glyph, the only visible state in prose, plus a hover / focus card with the issue's details. It
 *  reads and opens like every other chat link. */
export function LinearIssueLink({ children, className, href, issueRef, label, ...rest }: LinearIssueLinkProps) {
  const { t } = useI18n()
  // A session tile's transcript asks its own gateway and profile, not the foreground window's.
  const scope = useComposerScope()
  const wrapperRef = useRef<HTMLSpanElement | null>(null)
  // Only links near the viewport ask Linear; a long transcript's off-screen links wait.
  const [near, latchNear] = useNearViewport(wrapperRef)

  const { entry, recheck } = useLinearIssuePreview(
    issueRef,
    { connectionId: scope.connectionId, profile: scope.profile },
    near
  )

  const data = entry?.status === 'ready' ? entry.data : null
  const shortened = isRestatedLinearIssueLabel(label, issueRef)
  const cardId = `linear-issue-card-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const target = useStore($linearIssueCardTarget)
  const open = Boolean(data && target && target.anchorEl === wrapperRef.current)

  useReleaseOnUnmount(wrapperRef)

  // The hover / focus request stands while the preview loads: the card renders once data arrives if
  // the link is still held. Stale or retryable data is re-asked only when the card opens.
  const request = (immediate: boolean) => {
    const el = wrapperRef.current

    latchNear()

    if (el) {
      scheduleOpen({ anchorEl: el, cardId, onOpen: recheck }, immediate)
    }
  }

  return (
    <span
      className={cn('linear-issue-link', className)}
      data-linear-state={data?.stateType}
      data-shortened={shortened ? 'true' : undefined}
      data-slot="linear-issue-link"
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
        className="linear-issue-link-anchor"
        href={href}
        onClick={() => closeLinearIssueCard()}
        title={data ? undefined : href}
        {...rest}
      >
        <StateGlyph copy={t.linearIssueLink} data={data} />
        {shortened ? issueRef.identifier : children}
      </ExternalLink>
      {open && data && wrapperRef.current && (
        <LinearIssueCard anchorEl={wrapperRef.current} cardId={cardId} data={data} />
      )}
    </span>
  )
}

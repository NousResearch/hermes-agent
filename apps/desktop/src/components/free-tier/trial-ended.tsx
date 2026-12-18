import './trial-ended.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, Suspense, useEffect } from 'react'

import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { composerFocusBlockedBySurface } from '@/lib/keybinds/composer-focus-keys'
import {
  $limitCardFreeTierNotice,
  dismissFreeTierNotice,
  evaluateFreeTierNoticeExperiments,
  type FreeTierNotice,
  limitCardNoticeForOwner,
  pendingLimitCardExperimentForOwner,
  sanitizePortalNoticeUrl
} from '@/store/free-tier-notices'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'

/** The notice's own action: a Portal destination opens there; anything else falls back to the
 *  surface's own meaning (the free-tier sign-in, or putting the notice away). */
function noticeAction(notice: FreeTierNotice, raw: string | undefined, fallback: () => void) {
  const url = sanitizePortalNoticeUrl(raw)

  if (url) {
    openExternalLink(url)

    return
  }

  fallback()
}

/**
 * The trial-ended notice as Figma 666:1406 draws it: in the composer's own place, never the
 * transcript. An empty chat gets the centered hard-stop card (4.2, 666:1625); a chat with history
 * gets the single-row read-only bar where a composer would be (4.2b 753:1621, 4.2c 754:1524), so
 * the existing conversation stays visible and unobstructed. Absent a `limit_card` notice this
 * renders nothing at all: the ordinary composer and the free-limit surfaces are untouched.
 */
export function FreeTierTrialEndedSurface({
  awaitingInput = false,
  busy = false,
  empty,
  focused = true,
  notice: resolvedNotice,
  onCancel
}: {
  /** Turn is parked on an interactive prompt (clarify/approval/secret) that owns Escape. */
  awaitingInput?: boolean
  /** While an active turn is still streaming, expose Stop + Escape without keeping the writable composer mounted. */
  busy?: boolean
  empty: boolean
  /** Whether this chat pane currently owns focus in a split workspace. */
  focused?: boolean
  /** The notice already resolved for this chat's owner. Omitted → the shared placement selector. */
  notice?: FreeTierNotice | null
  /** Halts an active streaming turn when a limit notice arrives mid-turn. */
  onCancel?: () => void
}) {
  const placementNotice = useStore($limitCardFreeTierNotice)
  const notice = resolvedNotice === undefined ? placementNotice : resolvedNotice
  const paneVisible = usePaneVisible()
  const { t } = useI18n()

  useEffect(() => {
    if (!notice || !busy || !onCancel || !paneVisible || !focused || awaitingInput) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || composerFocusBlockedBySurface()) {
        return
      }

      const active = document.activeElement as HTMLElement | null

      if (
        active &&
        (active.tagName === 'INPUT' ||
          active.tagName === 'TEXTAREA' ||
          active.isContentEditable ||
          Boolean(active.closest('[data-terminal]')))
      ) {
        return
      }

      event.preventDefault()
      onCancel()
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [awaitingInput, busy, focused, notice, onCancel, paneVisible])
  if (!notice) {
    return null
  }

  const tone = notice.tone ?? 'danger'
  const primary = notice.ctaLabel ?? t.freePlanLimit.viewPlans
  // A secondary action needs somewhere to go: a Portal link, or putting a dismissible notice away.
  const secondary =
    notice.secondaryCtaLabel && (notice.secondaryCtaUrl || notice.dismissible !== false)
      ? notice.secondaryCtaLabel
      : null
  const openPrimary = () => noticeAction(notice, notice.ctaUrl, openFreeTierSignIn)
  const openSecondary = () =>
    noticeAction(notice, notice.secondaryCtaUrl, () => {
      if (notice.dismissible !== false) {
        dismissFreeTierNotice(notice)
      }
    })

  if (empty) {
    return (
      <section
        className="free-tier-trial"
        data-free-tier-notice=""
        data-slot="free-tier-trial-card"
        data-tone={tone}
      >
        <FreeTierNoticePill tone={tone}>{notice.badge ?? notice.title}</FreeTierNoticePill>
        <h2 className="free-tier-trial-title">{notice.title}</h2>
        {notice.body && <p className="free-tier-trial-body">{notice.body}</p>}
        <div className="free-tier-trial-actions">
          {busy && onCancel && (
            <button className="free-tier-notice-secondary" onClick={onCancel} type="button">
              {t.composer.stop}
            </button>
          )}
          {secondary && (
            <button className="free-tier-notice-secondary" onClick={openSecondary} type="button">
              {secondary}
            </button>
          )}
          <button className="free-tier-notice-primary" onClick={openPrimary} type="button">
            {primary}
          </button>
        </div>
      </section>
    )
  }

  const line = notice.compactBody ?? notice.body

  return (
    <div className="free-tier-paused" data-free-tier-notice="" data-slot="free-tier-paused-bar" data-tone={tone}>
      <div className="free-tier-paused-status">
        <Codicon aria-hidden className="free-tier-paused-glyph" name="info" />
        <span className="free-tier-paused-text">
          <span className="free-tier-paused-title">{notice.compactTitle ?? notice.title}</span>
          {line && <span className="free-tier-paused-body">{line}</span>}
        </span>
      </div>
      <div className="free-tier-paused-actions">
        {busy && onCancel && (
          <button className="free-tier-notice-secondary" onClick={onCancel} type="button">
            {t.composer.stop}
          </button>
        )}
        {secondary && (
          <button className="free-tier-notice-secondary" onClick={openSecondary} type="button">
            {secondary}
          </button>
        )}
        <button className="free-tier-notice-primary" onClick={openPrimary} type="button">
          {primary}
        </button>
      </div>
    </div>
  )
}

interface ComposerSlotProps {
  /** Turn is parked on an interactive prompt (clarify/approval/secret) that owns Escape. */
  awaitingInput?: boolean
  /** While a turn is actively streaming, the paused notice exposes Stop + Escape so the writable composer stays unmounted. */
  busy?: boolean
  children: ReactNode
  /** Whether the chat has nothing in it yet: the card's place rather than the bar's. */
  empty: boolean
  /** The composer's own pending skeleton, kept for the dormant path. */
  fallback: ReactNode
  /** Whether this chat pane owns focus in a split workspace. */
  focused?: boolean
  /** Halts the active turn (and parks queued prompts) when a limit notice replaces the composer mid-turn. */
  onCancel?: () => void
  /** The connection this chat runs on; a notice read from another gateway never replaces this composer. */
  ownerConnectionId?: string | null
}

/**
 * The composer's slot is the chat pane's own child (never inside the floating dock's portal), so
 * the trial-ended surface always draws inside `[data-chat-surface]`: the centered hard-stop card on
 * an empty chat, the read-only bar where the composer would be on an existing one (Figma 666:1406).
 * The notice is resolved for THIS chat's owner — a paused Cloud trial leaves a local chat's composer
 * alone. Absent a matching notice the composer mounts inside this slot's own suspense boundary
 * exactly as it did before.
 */
export function ComposerSlot({
  awaitingInput = false,
  busy = false,
  children,
  empty,
  fallback,
  focused = true,
  onCancel,
  ownerConnectionId
}: ComposerSlotProps) {
  const notice = useStore(limitCardNoticeForOwner(ownerConnectionId))
  const pendingExperiment = useStore(pendingLimitCardExperimentForOwner(ownerConnectionId))
  const paneVisible = usePaneVisible()

  useEffect(() => {
    if (paneVisible && pendingExperiment) {
      void evaluateFreeTierNoticeExperiments('limit_card', ownerConnectionId)
    }
  }, [ownerConnectionId, paneVisible, pendingExperiment])

  return notice ? (
    <FreeTierTrialEndedSurface
      awaitingInput={awaitingInput}
      busy={busy}
      empty={empty}
      focused={focused}
      notice={notice}
      onCancel={onCancel}
    />
  ) : (
    <Suspense fallback={fallback}>{children}</Suspense>
  )
}

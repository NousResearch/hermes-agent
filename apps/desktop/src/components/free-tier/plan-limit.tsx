import './plan-limit.css'

import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useFreePlanLimitCard, useFreePlanLimitStrip } from '@/components/assistant-ui/thread/use-free-plan-limit'
import { composerFill, composerSurfaceRing } from '@/components/chat/composer-dock'
import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { SquareAlertIcon } from '@/components/ui/square-alert'
import { useI18n } from '@/i18n'
import type { ErrorSurface } from '@/lib/error-surface'
import { ExternalLink } from '@/lib/external-link'
import { freePlanPlansUrl, recordFreePlanLimitShown, recordFreePlanPlansClick } from '@/lib/free-plan-upgrade'
import { CreditCard, ExternalLink as ExternalLinkGlyph } from '@/lib/icons'
import { fmtClock } from '@/lib/time'
import { cn } from '@/lib/utils'
import { $limitCardFreeTierNotice, dismissFreeTierNotice, sanitizePortalNoticeUrl } from '@/store/free-tier-notices'

function resetClock(surface: ErrorSurface): string | null {
  const date = surface.resetsAt ? new Date(surface.resetsAt * 1000) : null

  return date && Number.isFinite(date.getTime()) ? fmtClock.format(date) : null
}

interface ViewPlansLinkProps {
  checkActiveOwner: () => boolean
  /** Overrides the default plans destination, from an already validated notice. */
  href?: string
  /** Overrides the default "View plans" label. */
  label?: string
  /** The trial-ended notice's solid button instead of the error card's small one. */
  notice?: boolean
  strip?: boolean
  surface: ErrorSurface
  /** Off when the link leaves for a notice's own destination instead of plans. */
  track?: boolean
}

function ViewPlansLink({ checkActiveOwner, href, label, notice, strip, surface, track = true }: ViewPlansLinkProps) {
  const { t } = useI18n()

  const recordClick = () => {
    if (track && checkActiveOwner()) {
      recordFreePlanPlansClick()
    }
  }

  if (notice) {
    return (
      <ExternalLink
        className="free-tier-plan-notice-primary"
        href={href ?? freePlanPlansUrl(surface)}
        native
        onAuxClickCapture={event => {
          if (event.button === 1) {
            recordClick()
          }
        }}
        onClick={recordClick}
      >
        {label ?? t.freePlanLimit.viewPlans}
      </ExternalLink>
    )
  }

  return (
    <Button
      asChild
      className={strip ? 'free-plan-limit-link text-sm' : 'free-plan-limit-primary'}
      size={strip ? 'inline' : 'sm'}
      variant={strip ? 'link' : 'default'}
    >
      <ExternalLink
        href={href ?? freePlanPlansUrl(surface)}
        native
        onAuxClickCapture={event => {
          if (event.button === 1) {
            recordClick()
          }
        }}
        onClick={recordClick}
      >
        {label ?? t.freePlanLimit.viewPlans}
        {strip && <ExternalLinkGlyph aria-hidden className="size-4" />}
      </ExternalLink>
    </Button>
  )
}

/** The trial-ended card's quieter second action (Figma 666:1633). A Portal destination opens there;
 *  with none, it puts the notice away and hands the person back the standard limit card. */
function SecondaryNoticeAction({ label, onDismiss, url }: { label: string; onDismiss: () => void; url: string | null }) {
  if (url) {
    return (
      <ExternalLink className="free-tier-plan-notice-secondary" href={url} native>
        {label}
      </ExternalLink>
    )
  }

  return (
    <button className="free-tier-plan-notice-secondary" onClick={onDismiss} type="button">
      {label}
    </button>
  )
}

export function FreePlanLimitCard({ surface }: { surface: ErrorSurface }) {
  const { t } = useI18n()
  const copy = t.freePlanLimit
  const notice = useStore($limitCardFreeTierNotice)
  const noticeUrl = sanitizePortalNoticeUrl(notice?.ctaUrl)
  const secondaryUrl = sanitizePortalNoticeUrl(notice?.secondaryCtaUrl)
  const { phase, canQueue, isActiveOwner, checkActiveOwner, queue, cancel, retry } = useFreePlanLimitCard(surface)
  const visible = usePaneVisible()
  const blocked = phase === 'blocked' || phase === 'queued'

  useEffect(() => {
    if (!visible || !isActiveOwner || !blocked) {
      return
    }

    const recordWhenVisible = () => {
      if (document.visibilityState === 'visible' && checkActiveOwner()) {
        recordFreePlanLimitShown(surface)
      }
    }

    recordWhenVisible()
    document.addEventListener('visibilitychange', recordWhenVisible)

    return () => document.removeEventListener('visibilitychange', recordWhenVisible)
  }, [blocked, checkActiveOwner, isActiveOwner, surface, visible])

  if (phase === 'offer') {
    return (
      <div className="flex flex-col items-start gap-1.5">
        <p role="status">{copy.welcomeBack}</p>
        <Button onClick={retry} size="inline" type="button" variant="textStrong">
          {copy.sendPrompt}
        </Button>
      </div>
    )
  }

  const time = resetClock(surface)
  const queueControls =
    phase === 'queued' && time ? (
      <span className="font-medium text-(--ui-text-secondary)">
        <span role="status">{copy.sendsAt(time)}</span>
        {' · '}
        <Button
          className="text-[13px] text-inherit underline"
          onClick={cancel}
          size="inline"
          type="button"
          variant="text"
        >
          {t.common.cancel}
        </Button>
      </span>
    ) : canQueue && time ? (
      <Button
        className="text-[13px] text-(--ui-text-secondary)"
        onClick={queue}
        size="inline"
        type="button"
        variant="text"
      >
        {copy.sendWhenResets}
      </Button>
    ) : null

  /* A limit_card notice is the backend's trial-ended card (Figma 666:1625): its pill, title and body
     over the plans button and the quiet way back. Without a notice the card is the error system's
     own, unchanged. */
  if (notice) {
    const tone = notice.tone ?? 'danger'

    return (
      <section
        className="free-tier-plan-notice"
        data-free-tier-notice=""
        data-tone={tone}
        role={blocked ? 'alert' : undefined}
      >
        {notice.badge && <FreeTierNoticePill tone={tone}>{notice.badge}</FreeTierNoticePill>}
        <h2 className="free-tier-plan-notice-title">{notice.title}</h2>
        <p className="free-tier-plan-notice-body">{notice.body ?? copy.body(time)}</p>
        {blocked && (
          <div className="free-tier-plan-notice-actions">
            <ViewPlansLink
              checkActiveOwner={checkActiveOwner}
              href={noticeUrl ?? undefined}
              label={notice.ctaLabel}
              notice
              surface={surface}
              track={!noticeUrl}
            />
            {notice.secondaryCtaLabel && (
              <SecondaryNoticeAction
                label={notice.secondaryCtaLabel}
                onDismiss={() => dismissFreeTierNotice(notice.id)}
                url={secondaryUrl}
              />
            )}
            {queueControls}
          </div>
        )}
      </section>
    )
  }

  return (
    <div className="aui-error-card free-plan-limit-card" role={blocked ? 'alert' : undefined}>
      <div className="aui-error-card-head">
        <SquareAlertIcon className="aui-error-card-icon" />
        <div className="aui-error-card-text">
          <div className="aui-error-card-title">{copy.title}</div>
          <p className="aui-error-card-body">{copy.body(time)}</p>
        </div>
      </div>
      {blocked && (
        <div className="aui-error-card-row">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
            <ViewPlansLink checkActiveOwner={checkActiveOwner} surface={surface} />
            {queueControls}
          </div>
        </div>
      )}
    </div>
  )
}

/** A billing blocker remains visible even when the user folds the ordinary status drawer. */
export function FreePlanLimitStrip({ sessionId }: { sessionId: string | null }) {
  const limit = useFreePlanLimitStrip(sessionId)
  const { t } = useI18n()

  if (!limit) {
    return null
  }

  return (
    <div
      className={cn(
        'free-plan-limit-strip mx-[5px] mb-0.5 flex min-h-9 flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-[10px] px-5 py-1 text-sm text-foreground',
        composerFill,
        composerSurfaceRing
      )}
    >
      <span className="flex min-w-0 items-center gap-2">
        <CreditCard aria-hidden className="size-4 shrink-0 text-(--ui-text-secondary)" />
        <span>{t.freePlanLimit.status(resetClock(limit.surface))}</span>
      </span>
      <ViewPlansLink checkActiveOwner={limit.checkActiveOwner} strip surface={limit.surface} />
    </div>
  )
}

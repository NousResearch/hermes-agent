import './plan-limit.css'

import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useFreePlanLimitCard, useFreePlanLimitStrip } from '@/components/assistant-ui/thread/use-free-plan-limit'
import { composerFill, composerSurfaceRing } from '@/components/chat/composer-dock'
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
import { $limitCardFreeTierNotice, sanitizePortalNoticeUrl } from '@/store/free-tier-notices'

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
  strip?: boolean
  surface: ErrorSurface
  /** Off when the link leaves for a notice's own destination instead of plans. */
  track?: boolean
}

function ViewPlansLink({ checkActiveOwner, href, label, strip, surface, track = true }: ViewPlansLinkProps) {
  const { t } = useI18n()

  const recordClick = () => {
    if (track && checkActiveOwner()) {
      recordFreePlanPlansClick()
    }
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

export function FreePlanLimitCard({ surface }: { surface: ErrorSurface }) {
  const { t } = useI18n()
  const copy = t.freePlanLimit
  const notice = useStore($limitCardFreeTierNotice)
  const noticeUrl = sanitizePortalNoticeUrl(notice?.ctaUrl)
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

  return (
    <div className="aui-error-card free-plan-limit-card" role={blocked ? 'alert' : undefined}>
      <div className="aui-error-card-head">
        <SquareAlertIcon className="aui-error-card-icon" />
        <div className="aui-error-card-text">
          <div className="aui-error-card-title">{notice?.title ?? copy.title}</div>
          <p className="aui-error-card-body">{notice?.body ?? copy.body(time)}</p>
        </div>
      </div>
      {blocked && (
        <div className="aui-error-card-row">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
            <ViewPlansLink
              checkActiveOwner={checkActiveOwner}
              href={noticeUrl ?? undefined}
              label={notice?.ctaLabel}
              surface={surface}
              track={!noticeUrl}
            />
            {phase === 'queued' && time ? (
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
            ) : null}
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

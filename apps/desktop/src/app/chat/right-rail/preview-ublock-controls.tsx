import { type ComponentType, type ReactNode, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'

export interface PreviewUblockControlsProps {
  blockedRequestCount?: number
  onOpenUblockDashboard?: () => void
  onOpenUblockPopup?: () => Promise<void> | void
}

interface GlyphProps {
  disabled?: boolean
  icon: ReactNode
  label: string
  onSelect: () => void
}

/** uBlock Origin Lite's two bar buttons. `glyph` is the calling shell's button, so both shells match. */
export function PreviewUblockControls({
  blockedRequestCount = 0,
  glyph: Glyph,
  onOpenUblockDashboard,
  onOpenUblockPopup
}: PreviewUblockControlsProps & { glyph: ComponentType<GlyphProps> }) {
  const { t } = useI18n()
  const copy = t.preview.web
  const [popupBusy, setPopupBusy] = useState(false)
  const [popupFailed, setPopupFailed] = useState(false)
  const blockedCount = Number.isFinite(blockedRequestCount) ? Math.max(0, Math.floor(blockedRequestCount)) : 0
  const blockedBadge = blockedCount > 99 ? '99+' : String(blockedCount)

  const openPopup = () => {
    if (!onOpenUblockPopup || popupBusy) {
      return
    }

    setPopupBusy(true)
    setPopupFailed(false)
    void Promise.resolve()
      .then(() => onOpenUblockPopup())
      .catch(() => setPopupFailed(true))
      .finally(() => setPopupBusy(false))
  }

  return (
    <>
      {onOpenUblockDashboard && (
        <Glyph
          icon={<Codicon name="settings-gear" size="0.8125rem" />}
          label={copy.ublockDashboard}
          onSelect={onOpenUblockDashboard}
        />
      )}
      {onOpenUblockPopup && (
        <Glyph
          disabled={popupBusy}
          icon={
            <span className="relative inline-flex">
              <Codicon name="shield" size="0.8125rem" spinning={popupBusy} />
              {blockedCount > 0 && (
                <span
                  aria-hidden="true"
                  className="absolute -right-2.5 -top-2 min-w-3 rounded-full bg-primary px-0.5 text-center text-[0.5rem] leading-3 text-primary-foreground"
                >
                  {blockedBadge}
                </span>
              )}
            </span>
          }
          label={
            popupFailed
              ? copy.ublockPopupRetry
              : blockedCount > 0
                ? copy.ublockPopupBlockedRequests(blockedCount)
                : copy.ublockPopup
          }
          onSelect={openPopup}
        />
      )}
      {popupFailed && (
        <span aria-live="polite" className="max-w-40 truncate text-[0.6875rem] text-destructive">
          {copy.ublockPopupFailed}
        </span>
      )}
    </>
  )
}

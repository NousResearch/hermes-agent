import { useStore } from '@nanostores/react'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { $globalNavEffectiveWidth, globalNavProgress } from '@/store/global-nav'
import { $updateSignal, type UpdateSignal } from '@/store/update-signal'
import { openUpdateOverlayFor } from '@/store/updates'

import { useDiscoveryCopy } from '../discovery/discovery-copy'

import { $widthClass } from './breakpoints'

export const UPDATE_SIGNAL_GLYPHS: Record<UpdateSignal['phase'], string> = {
  available: 'cloud-download',
  installing: 'sync',
  ready: 'debug-restart'
}

/** What a surface showing the signal says: the install stage, Restart to update, or Update available. */
export function updateSignalLabel(signal: UpdateSignal, t: Translations, availableTitle: string): string {
  if (signal.phase === 'installing') {
    return t.updates.stages[signal.stage]
  }

  return signal.phase === 'ready' ? t.updates.restartToUpdate : availableTitle
}

/**
 * The rail foot's update row: there only while an update waits, downloads or installs, so the rail
 * carries no version chrome while the install is current. The status bar's version pills show the
 * same state, but only in the advanced chrome with the bar open; this row is on every rail. It opens
 * the same Updates window those pills and Settings ▸ System do.
 */
export function PortalUpdateRow() {
  const { t } = useI18n()
  const copy = useDiscoveryCopy()
  const signal = useStore($updateSignal)
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact

  if (!signal) {
    return null
  }

  const label = updateSignalLabel(signal, t, copy.updateItem.title)

  return (
    <Tip disabled={!collapsed} label={label} placement="left-rail">
      <button
        aria-label={label}
        className="portal-nav-row"
        data-phase={signal.phase}
        data-slot="global-nav-update"
        onClick={() => openUpdateOverlayFor(signal.target)}
        type="button"
      >
        <span aria-hidden className="portal-nav-row-icon">
          <Codicon name={UPDATE_SIGNAL_GLYPHS[signal.phase]} spinning={signal.phase === 'installing'} />
          {signal.phase !== 'installing' && <span aria-hidden data-slot="rail-alert" data-tone="news" />}
        </span>
        <span className="portal-nav-row-label">{label}</span>
      </button>
    </Tip>
  )
}

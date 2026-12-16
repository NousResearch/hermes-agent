import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'

import { $meetQuietWatch, QUIET_STOP_CHOICES_MS, resetMeetQuietWatch, setMeetQuietWatch } from './quiet-watch'

const MINUTE = 60_000

/**
 * Pre-Start choice for the opt-in quiet warning + auto-stop. Shown only with
 * a passed in-person mic check, before any recording exists; every mount
 * starts off, so the choice is never remembered across opens or takes.
 */
export function MeetQuietWatchControls() {
  const { t } = useI18n()
  const q = t.meet.recording.quiet
  const settings = useStore($meetQuietWatch)

  useEffect(() => {
    resetMeetQuietWatch()

    return resetMeetQuietWatch
  }, [])

  return (
    <div className="flex flex-col gap-1.5" data-meet-quiet-controls={settings.enabled ? 'on' : 'off'}>
      <label className="flex items-center gap-2">
        <Checkbox
          checked={settings.enabled}
          onCheckedChange={value => setMeetQuietWatch({ ...settings, enabled: value === true })}
        />
        <span>{q.toggle}</span>
      </label>
      {settings.enabled ? (
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground">{q.stopAfterLabel}</span>
          <SegmentedControl
            onChange={id => setMeetQuietWatch({ ...settings, stopAfterMs: Number(id) })}
            options={QUIET_STOP_CHOICES_MS.map(ms => ({ id: String(ms), label: q.minutes(ms / MINUTE) }))}
            value={String(settings.stopAfterMs)}
          />
        </div>
      ) : null}
      <span className="text-muted-foreground">{q.explain}</span>
    </div>
  )
}

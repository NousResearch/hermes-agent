import { useStore } from '@nanostores/react'

import { Slider } from '@/components/ui/slider'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $readAloudVolume, setReadAloudVolume } from '@/store/read-aloud-volume'

/** The read-aloud volume slider: the banner and the Speech settings page show the same value. */
export function ReadAloudVolumeSlider({ className }: { className?: string }) {
  const { t } = useI18n()
  const volume = useStore($readAloudVolume)

  return (
    <Slider
      aria-label={t.composer.readAloudVolume}
      className={cn('w-16', className)}
      max={100}
      min={0}
      onChange={event => setReadAloudVolume(Number(event.currentTarget.value) / 100)}
      step={5}
      value={Math.round(volume * 100)}
    />
  )
}

import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

interface DiskChangedNoticeProps {
  className?: string
  onDiscard: () => void
  onOverwrite: () => void
}

/** A save stopped because the file is no longer the one the editor loaded: the user picks which text survives. */
export function DiskChangedNotice({ className, onDiscard, onOverwrite }: DiskChangedNoticeProps) {
  const { t } = useI18n()

  return (
    <div
      className={cn(
        'shrink-0 border-b border-ds-warning/40 bg-ds-warning/10 px-3 py-2 text-[0.7rem] text-ds-warning',
        className
      )}
      role="alert"
    >
      <div className="font-semibold">{t.preview.diskChangedTitle}</div>
      <div className="mt-0.5 leading-relaxed">{t.preview.diskChangedBody}</div>
      <div className="mt-1.5 flex gap-3">
        <button
          className="font-bold underline underline-offset-4 transition-opacity hover:opacity-80"
          onClick={onOverwrite}
          type="button"
        >
          {t.preview.overwrite}
        </button>
        <button
          className="font-bold underline underline-offset-4 transition-opacity hover:opacity-80"
          onClick={onDiscard}
          type="button"
        >
          {t.preview.discardReload}
        </button>
      </div>
    </div>
  )
}

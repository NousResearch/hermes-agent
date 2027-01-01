import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

interface DiskChangedNoticeProps {
  className?: string
  onDiscard: () => void
  /** Only when the two sets of changes can be merged. */
  onKeepBoth?: () => void
  onOverwrite: () => void
}

/** The file is no longer the one the editor loaded: the user picks which text survives. */
export function DiskChangedNotice({ className, onDiscard, onKeepBoth, onOverwrite }: DiskChangedNoticeProps) {
  const { t } = useI18n()

  const choices = [
    ...(onKeepBoth ? [{ label: t.preview.keepBoth, onClick: onKeepBoth }] : []),
    { label: t.preview.overwrite, onClick: onOverwrite },
    { label: t.preview.discardReload, onClick: onDiscard }
  ]

  return (
    <div
      className={cn(
        'shrink-0 border-b border-ds-warning/40 bg-ds-warning/10 px-3 py-2 text-[0.7rem] text-ds-warning',
        className
      )}
      role="alert"
    >
      <div className="font-semibold">{t.preview.diskChangedTitle}</div>
      <div className="mt-0.5 leading-relaxed">
        {onKeepBoth ? t.preview.diskChangedKeepBoth : t.preview.diskChangedBody}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1">
        {choices.map(({ label, onClick }) => (
          <button
            className="font-bold underline underline-offset-4 transition-opacity hover:opacity-80"
            key={label}
            onClick={onClick}
            type="button"
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  )
}

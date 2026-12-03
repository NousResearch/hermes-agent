import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'

interface SidebarLoadMoreRowProps {
  step: number
  onClick: () => void
  loading?: boolean
  /** Render a visible text label instead of a compact ellipsis icon (used in redesigned sidebar). */
  labelled?: boolean
}

// Compact "load more" affordance shared by recents, messaging, and cron. Classic keeps the
// compact ellipsis icon; the redesigned sidebar passes `labelled` so older-chat pagination reads
// clearly at the foot of the list instead of as an unlabelled "…".
export function SidebarLoadMoreRow({ step, onClick, loading = false, labelled = false }: SidebarLoadMoreRowProps) {
  const { t } = useI18n()
  const label = loading ? t.sidebar.loading : step > 0 ? t.sidebar.loadCount(step) : t.sidebar.loadMore

  if (labelled) {
    return (
      <button
        aria-label={label}
        className="portal-session-more w-full justify-center gap-1.5"
        disabled={loading}
        onClick={onClick}
        type="button"
      >
        {loading ? <GlyphSpinner ariaLabel={label} className="text-[0.75rem]" /> : null}
        <span>{label}</span>
      </button>
    )
  }

  return (
    <Tip label={label}>
      <button
        aria-label={label}
        className="mr-2 ml-auto grid size-5 place-items-center rounded-sm bg-transparent text-(--ui-text-tertiary) transition-colors hover:bg-(--ui-control-hover-background) hover:text-foreground disabled:cursor-default disabled:opacity-60 disabled:hover:bg-transparent disabled:hover:text-(--ui-text-tertiary)"
        disabled={loading}
        onClick={onClick}
        type="button"
      >
        {loading ? (
          <GlyphSpinner ariaLabel={label} className="text-[0.75rem]" />
        ) : (
          <Codicon name="ellipsis" size="0.75rem" />
        )}
      </button>
    </Tip>
  )
}

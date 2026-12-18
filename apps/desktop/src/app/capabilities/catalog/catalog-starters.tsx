import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'

/** What the agent can do with the entry right now: a starter is staged the same way in every
 *  state, and the section says plainly when it would not work yet. */
export type StarterReadiness = 'checking' | 'off' | 'ready' | 'uninstalled'

export interface CatalogStarters {
  readiness: StarterReadiness
  /** Stage `prompt` as an editable draft in a new chat. Never installs, enables or sends. */
  onChoose: (prompt: string) => void
}

export function CatalogStarterSection({
  name,
  prompts,
  starters
}: {
  name: string
  prompts: string[]
  starters: CatalogStarters
}) {
  const { t } = useI18n()
  const c = t.catalog
  const note = {
    checking: c.starterChecking(name),
    off: c.starterOff(name),
    ready: c.starterReady,
    uninstalled: c.starterUninstalled(name)
  }[starters.readiness]

  return (
    <section className="space-y-2" data-catalog-starters={starters.readiness}>
      <h4 className="text-xs font-medium">{c.starterTitle}</h4>
      <p
        className="flex items-start gap-1.5 text-[length:var(--conversation-caption-font-size)] leading-relaxed text-(--ui-text-tertiary)"
        data-starter-readiness={starters.readiness}
      >
        {(starters.readiness === 'off' || starters.readiness === 'uninstalled') && (
          <Codicon aria-hidden className="mt-0.5 shrink-0" name="warning" />
        )}
        <span>{note}</span>
      </p>
      <div className="flex flex-col gap-1">
        {prompts.map(prompt => (
          <RowButton
            className="row-hover flex min-w-0 items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-3 py-2 text-left text-[length:var(--conversation-caption-font-size)]"
            data-starter-prompt=""
            key={prompt}
            onClick={() => starters.onChoose(prompt)}
          >
            <Codicon aria-hidden className="mt-0.5 shrink-0 text-(--ui-text-tertiary)" name="comment" />
            <span className="min-w-0 break-words">{prompt}</span>
          </RowButton>
        ))}
      </div>
    </section>
  )
}

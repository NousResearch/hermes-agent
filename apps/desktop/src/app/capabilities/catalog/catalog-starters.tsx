import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'

/** What the agent can do with the entry right now: a starter is staged the same way in every
 *  state, and the section says plainly when it would not work yet. */
export type StarterReadiness = 'blocked' | 'checking' | 'needsConnect' | 'off' | 'ready' | 'uninstalled'

/** States where the agent could not use the capability if the draft were sent now. */
const WARNS: ReadonlySet<StarterReadiness> = new Set(['blocked', 'needsConnect', 'off', 'uninstalled'])

export interface CatalogStarters {
  /** Reviewed example asks for this entry; the section hides when there are none. */
  prompts: readonly string[]
  readiness: StarterReadiness
  /** Stage `prompt` as an editable draft in a new chat. Never installs, enables or sends. */
  onChoose: (prompt: string) => void
}

export function CatalogStarterSection({ name, starters }: { name: string; starters: CatalogStarters }) {
  const { t } = useI18n()
  const c = t.catalog
  const note = {
    blocked: c.starterBlocked(name),
    checking: c.starterChecking(name),
    needsConnect: c.starterNeedsConnect(name),
    off: c.starterOff(name),
    ready: c.starterReady,
    uninstalled: c.starterUninstalled(name)
  }[starters.readiness]

  if (!starters.prompts.length) {
    return null
  }

  return (
    <section className="space-y-2" data-catalog-starters={starters.readiness}>
      <h4 className="text-xs font-medium">{c.starterTitle}</h4>
      <p
        className="flex items-start gap-1.5 text-[length:var(--conversation-caption-font-size)] leading-relaxed text-(--ui-text-tertiary)"
        data-starter-readiness={starters.readiness}
      >
        {WARNS.has(starters.readiness) && (
          <Codicon
            aria-hidden
            className="mt-0.5 shrink-0"
            name={starters.readiness === 'blocked' ? 'circle-slash' : 'warning'}
          />
        )}
        <span>{note}</span>
      </p>
      <div className="flex flex-col gap-1">
        {starters.prompts.map(prompt => (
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

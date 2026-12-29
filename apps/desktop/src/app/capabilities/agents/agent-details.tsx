import { useStore } from '@nanostores/react'
import { type ReactNode, useRef, useState } from 'react'
import { Link } from 'react-router'

import type { AgentStarter, CatalogProfile } from '@/api/profiles'
import { agentPageHref } from '@/app/agent-settings/landing'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'
import { errorPageText } from '@/lib/error-page-text'
import { ExternalLink } from '@/lib/external-link'
import { Check, ChevronDown, Copy, FileText, MessageSquareText, Pencil, Plus, Settings } from '@/lib/icons'
import { $agentStarters, agentStartersKey, setAgentStarters } from '@/store/agent-starters'

import { CatalogImage } from '../catalog/catalog-card'
import { catalogLabel } from '../catalog/catalog-data'
import { useConnectionsCopy } from '../connectors/redesign/connections-copy'

import { AgentCredit } from './agent-credit'
import { type AgentRecipe, profileIdFor, suggestedTitle } from './catalog'
import { useMarketCopy } from './market-copy'
import { MarketRoutines } from './market-routines'
import { useMarketSetup } from './market-setup'
import { McpDisclosure } from './mcp-disclosure'
import { scheduleLabel, useScheduleWords } from './schedule-label'
import type { useMarketAgents } from './use-market-agents'

function AgentSource({ recipe }: { recipe: AgentRecipe }) {
  const { t } = useI18n()
  const { repo, sha, docsUrl } = recipe
  const pin = /^[a-f0-9]{40}$/i.test(sha) ? sha.slice(0, 7) : null
  if (!repo && !docsUrl && !pin && !recipe.version) {
    return null
  }
  return (
    <div className="market-source">
      {recipe.version && <bdi>{recipe.version}</bdi>}
      {repo && (
        <ExternalLink href={repo} native>
          {t.catalog.repository}
        </ExternalLink>
      )}
      {pin &&
        (repo ? (
          <ExternalLink href={`${repo.replace(/\/$/, '')}/commit/${sha}`} native title={sha}>
            <code>{pin}</code>
          </ExternalLink>
        ) : (
          <code title={sha}>{pin}</code>
        ))}
      {docsUrl && (
        <ExternalLink href={docsUrl} native>
          {t.catalog.documentation}
        </ExternalLink>
      )}
    </div>
  )
}

const ELEVATED_TOOLS = new Set(['terminal', 'file', 'code_execution', 'browser', 'computer_use'])

function PreviewList({ title, children }: { title: string; children: ReactNode[] }) {
  if (!children.length) {
    return null
  }
  const heading = (
    <h3>
      {title} · {children.length}
    </h3>
  )
  const list = <ul className="market-preview">{children}</ul>
  return children.length > 3 ? (
    <details className="market-group">
      <summary>
        {heading}
        <ChevronDown aria-hidden className="size-4" />
      </summary>
      {list}
    </details>
  ) : (
    <section>
      {heading}
      {list}
    </section>
  )
}

/** The tools a copy really gets. Its owner's settings decide that, not the author's list below it. */
function GrantedTools({ tools }: { tools?: string[] }) {
  const copy = useMarketCopy()
  const labels: Record<string, string> = copy.tools
  // Until the machine has answered, assume the normal case: a new agent can use the device.
  return (
    <section className="market-granted">
      {(!tools || tools.some(key => ELEVATED_TOOLS.has(key))) && <p>{copy.access}</p>}
      {tools && tools.length > 0 && (
        <details>
          <summary>
            <span>
              {copy.granted} · {tools.length}
            </span>
            <ChevronDown aria-hidden className="size-4" />
          </summary>
          <div className="market-tools">
            {tools.map(key => (
              <span className="market-pill" data-elevated={ELEVATED_TOOLS.has(key)} key={key}>
                {Object.hasOwn(labels, key) ? labels[key] : catalogLabel(key)}
              </span>
            ))}
          </div>
        </details>
      )}
    </section>
  )
}

interface ContentsProps {
  recipe: AgentRecipe
  granted?: string[]
  starters?: ReactNode
  setup?: ReactNode
  routines?: ReactNode
}

function Contents({ recipe, granted, starters, setup, routines }: ContentsProps) {
  const copy = useMarketCopy()
  const words = useScheduleWords()
  const labels: Record<string, string> = copy.tools
  const apps = [
    ...recipe.connectors.map(app => ({ ...app, kind: copy.connector, name: app.name || catalogLabel(app.slug) })),
    ...recipe.plugins.map(app => ({ ...app, kind: copy.plugin })),
    ...recipe.mcpServers.map(app => ({ ...app, kind: copy.mcp, server: app })),
    ...recipe.envRequires.map(app => ({ ...app, kind: copy.env, required: app.required ?? true }))
  ]
  return (
    <div className="market-includes">
      {starters}
      {(recipe.job || recipe.notMyJob || recipe.instructions) && (
        <section>
          <h3>{copy.what}</h3>
          {recipe.job && (
            <p>
              <strong>{copy.job}</strong> <span>{recipe.job}</span>
            </p>
          )}
          {recipe.notMyJob && (
            <p>
              <strong>{copy.notMyJob}</strong> <span>{recipe.notMyJob}</span>
            </p>
          )}
          {recipe.instructions && (
            <details>
              <summary>
                <FileText aria-hidden className="size-4" />
                <span>{copy.instructions}</span>
                <ChevronDown aria-hidden className="size-4" />
              </summary>
              <p>{recipe.instructions}</p>
            </details>
          )}
        </section>
      )}
      {setup ?? (
        <PreviewList title={copy.apps}>
          {apps.map(app => (
            <li key={`${app.kind}:${app.name}`}>
              <strong>{app.name}</strong>
              <span className="market-pill">
                {app.kind} · {app.required ? copy.required : copy.optional}
              </span>
              {'server' in app && <McpDisclosure server={app.server} />}
              {app.description && <p title={app.description}>{app.description}</p>}
            </li>
          ))}
        </PreviewList>
      )}
      <PreviewList title={copy.playbooks}>
        {recipe.playbooks.map(book => (
          <li key={book.name}>
            <strong>{book.title || catalogLabel(book.name)}</strong>
            {book.description && <p title={book.description}>{book.description}</p>}
          </li>
        ))}
      </PreviewList>
      {routines ?? (
        <PreviewList title={copy.scheduled}>
          {recipe.routines.map(job => (
            <li key={job.id}>
              <strong>{job.name}</strong>
              <span className="market-pill">{copy.paused}</span>
              <span>{scheduleLabel(job.schedule, words)}</span>
              {job.description && <p title={job.description}>{job.description}</p>}
            </li>
          ))}
        </PreviewList>
      )}
      <GrantedTools tools={granted} />
      {!recipe.unlisted && (
        <section>
          <h3>{copy.included}</h3>
          <div className="market-tools">
            {recipe.tools.length
              ? recipe.tools.map(key => (
                  <span className="market-pill" data-elevated={ELEVATED_TOOLS.has(key)} key={key}>
                    {Object.hasOwn(labels, key) ? labels[key] : catalogLabel(key)}
                  </span>
                ))
              : copy.noTools}
          </div>
        </section>
      )}
    </div>
  )
}

function installedRoutines(
  installed: CatalogProfile | undefined,
  owner: ReturnType<typeof useMarketSetup>['owner'],
  routines: AgentRecipe['routines'],
  busy: boolean,
  onBusyChange: (value: boolean) => void
) {
  if (!installed || !owner || !routines.length) {
    return undefined
  }
  return (
    <MarketRoutines
      busy={busy}
      key={JSON.stringify([owner.connectionId, owner.profile])}
      onBusyChange={onBusyChange}
      owner={owner}
      routines={routines}
    />
  )
}

/** An installed copy offers its own prompts, as its empty chat does: the listing can be a release it has
 *  not applied. A picked prompt belongs to one copy, and goes when that copy changes or is recalled. */
function useStarters(recipe: AgentRecipe, installed: CatalogProfile | undefined, connectionId: string | null) {
  const cached = useStore($agentStarters)
  const [picked, setPicked] = useState<{ prompt: string; copy?: string }>()
  let starters: readonly AgentStarter[] = recipe.starters
  if (installed) {
    // Right after Add the receipt is still on its way, so the cache answers.
    const own = installed.starters ?? cached[agentStartersKey(connectionId, installed.name)] ?? []
    starters = installed.recalled ? [] : own
  }
  const draft = !installed?.recalled && picked?.copy === installed?.name ? picked?.prompt : undefined
  if (picked && draft === undefined) {
    setPicked(undefined)
  }
  function pick(prompt?: string, copy = installed?.name) {
    setPicked(prompt === undefined ? undefined : { prompt, copy })
  }
  return { starters, draft, pick }
}

interface StartersProps {
  starters: readonly AgentStarter[]
  draft?: string
  busy: boolean
  pick: (prompt?: string) => void
}

function Starters({ starters, draft, busy, pick }: StartersProps) {
  const copy = useMarketCopy()
  if (!starters.length) {
    return null
  }
  return (
    <section className="market-starters">
      <h3>{copy.starters}</h3>
      <p>{copy.select}</p>
      <div>
        {starters.map(starter => {
          const active = draft === starter.prompt
          return (
            <button
              aria-pressed={active}
              disabled={busy}
              key={starter.label}
              onClick={() => pick(active ? undefined : starter.prompt)}
              type="button"
            >
              <MessageSquareText aria-hidden className="size-4" />
              <span>{starter.label}</span>
            </button>
          )
        })}
      </div>
    </section>
  )
}

interface AgentNameProps {
  value: string
  original: string
  editing: boolean
  focus: boolean
  invalid?: string
  busy: boolean
  onChange: (value: string) => void
  onCancel: () => void
}

/** The new copy's name, next to the agent's own. Closed, it still shows a name that differs from it. */
function AgentName({ value, original, editing, focus, invalid, busy, onChange, onCancel }: AgentNameProps) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  return (
    <div className="market-name">
      <div className="market-target">
        {editing ? (
          <>
            <label htmlFor="agent-name">{copy.name}</label>
            <Button disabled={busy} onClick={onCancel} size="inline" variant="textStrong">
              {t.common.cancel}
            </Button>
          </>
        ) : (
          <>
            {value !== original && <bdi>{value}</bdi>}
            <Button disabled={busy} onClick={() => onChange(value)} size="inline" variant="textStrong">
              <Pencil aria-hidden />
              {t.profiles.rename}
            </Button>
          </>
        )}
      </div>
      {editing && (
        <Input
          aria-invalid={Boolean(invalid)}
          autoFocus={focus}
          disabled={busy}
          id="agent-name"
          maxLength={64}
          onChange={event => onChange(event.target.value)}
          onKeyDown={event => {
            // While composing, Escape belongs to the input method.
            if (event.key === 'Escape' && !event.nativeEvent.isComposing) {
              event.stopPropagation()
              onCancel()
            }
          }}
          value={value}
        />
      )}
      {invalid && (
        <p className="text-destructive" role="alert">
          {invalid}
        </p>
      )}
    </div>
  )
}

/** The name a new copy gets: what the user typed, else the first free suggestion. */
function useCopyName(recipe: AgentRecipe, names: string[], creating: boolean, custom: string | null | undefined) {
  const copy = useMarketCopy()
  const suggestion = suggestedTitle(recipe, names)
  const value = custom ?? suggestion
  const displayName = value.trim()
  const name = profileIdFor(displayName)
  const taken = names.some(n => n.toLowerCase() === name)
  const field = {
    value,
    original: recipe.name,
    editing: creating || (custom === undefined ? suggestion !== recipe.name : custom !== null),
    focus: typeof custom === 'string',
    invalid: name ? (taken ? copy.taken : undefined) : copy.invalidName
  }
  return { name, displayName, field }
}

interface DetailsProps {
  recipe: AgentRecipe
  market: ReturnType<typeof useMarketAgents>
  busy: boolean
  setBusy: (value: boolean) => void
  onClose: () => void
}

interface ReleaseProps extends DetailsProps {
  naming: [creating: boolean, setCreating: (value: boolean) => void]
  /** Null once the user cancels a rename: the suggested name, with its field closed. */
  title: [custom: string | null | undefined, setCustom: (value?: string | null) => void]
}

/** The machine's own release can replace the hosted one in an open sheet. All that was read for the old
 *  release starts over, but the name the user typed for the new copy stays. */
export function AgentDetails(props: DetailsProps) {
  const naming = useState(false)
  const title = useState<string | null>()
  const { version, sha } = props.recipe
  return <ReleaseDetails {...props} key={JSON.stringify([version, sha])} naming={naming} title={title} />
}

function ReleaseDetails({ recipe, market, busy, setBusy, onClose, naming, title }: ReleaseProps) {
  const copy = useMarketCopy()
  const connections = useConnectionsCopy()
  const { t } = useI18n()
  const [selected, setSelected] = useState<string>()
  const [creating, setCreating] = naming
  const [custom, setCustom] = title
  const [created, setCreated] = useState<CatalogProfile[]>([])
  const [error, setError] = useState<string>()
  const [warnings, setWarnings] = useState<string[]>([])
  const scroll = useRef<HTMLDivElement>(null)
  // A successful add can precede the next roster read. Never retry the POST on a chat failure.
  const copies = market.installed.filter(row => row.id === recipe.id)
  for (const row of created) {
    if (!copies.some(copy => copy.name === row.name)) {
      copies.push(row)
    }
  }
  const current = copies.find(row => row.name === selected) ?? copies[0]
  const installed = creating ? undefined : current
  const { starters, draft, pick } = useStarters(recipe, installed, market.connectionId)
  const setup = useMarketSetup(recipe, installed?.name, market)
  const names = [...market.names, ...copies.flatMap(row => [row.name, profileIdFor(row.display_name ?? '')])]
  const { name, displayName, field } = useCopyName(recipe, names, creating, custom)
  const label = installed ? (draft ? copy.draft : copy.chat) : draft && !setup.needsReview ? copy.addDraft : copy.add
  const invalid = !installed && (Boolean(field.invalid) || setup.blocked)
  const copyName = (row: CatalogProfile) => {
    const title = row.display_name || recipe.name
    return copies.some(other => other.name !== row.name && (other.display_name || recipe.name) === title)
      ? `${title} · ${row.name}`
      : title
  }

  function switchCopy(next?: string) {
    setCreating(!next)
    setSelected(next ?? installed?.name)
    setCustom(undefined)
    pick()
    setWarnings([])
    setError(undefined)
    if (scroll.current) {
      scroll.current.scrollTop = 0
    }
  }

  function rename(value: string | null) {
    setCustom(value)
    setError(undefined)
  }

  function cancelRename() {
    if (creating && current) {
      switchCopy(current.name)
      return
    }
    setCreating(false)
    rename(null)
  }

  async function submit() {
    if (busy || invalid || market.loading || market.error) {
      return
    }
    setBusy(true)
    setError(undefined)
    try {
      let target = installed?.name
      if (!target) {
        const result = setup.release
          ? await market.add(recipe.id, name, displayName, setup.release)
          : await market.add(recipe.id, name, displayName)
        target = result.name
        setAgentStarters(market.connectionId, target, recipe.starters)
        setCreated(rows => [...rows, { id: recipe.id, name: result.name, display_name: displayName }])
        setCreating(false)
        setSelected(target)
        // The new copy takes over the prompt chosen for it, whatever a refresh showed meanwhile.
        pick(draft, target)
        setWarnings(result.warnings)
        if (!draft || setup.needsReview || result.warnings.length) {
          if (scroll.current) {
            scroll.current.scrollTop = 0
          }
          return
        }
      }
      if (await market.chat(target, draft)) {
        onClose()
      }
    } catch (reason) {
      setError(errorPageText(reason) || copy.fail)
    } finally {
      setBusy(false)
    }
  }

  function renderCopySelector() {
    return (
      <>
        {installed ? (
          <>
            <div className="market-target">
              {copies.length > 1 ? (
                <Select disabled={busy} onValueChange={switchCopy} value={installed.name}>
                  <SelectTrigger aria-label={copy.yourCopy} className="min-w-0 max-w-full truncate">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {copies.map(row => (
                      <SelectItem key={row.name} value={row.name}>
                        {copyName(row)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              ) : (
                <div className="market-receipt" role="status">
                  <Check className="size-4" />
                  {t.catalog.added} · {copyName(installed)}
                </div>
              )}
              <span>{market.machine}</span>
            </div>
            <div className="market-management">
              <Button asChild size="sm" variant="ghost">
                <Link
                  aria-disabled={busy}
                  onClick={e => {
                    if (busy) {
                      e.preventDefault()
                    }
                  }}
                  to={agentPageHref({ connectionId: market.connectionId, profile: installed.name })}
                >
                  <Settings aria-hidden />
                  {t.settings.pluginPages.agentSettings}
                </Link>
              </Button>
              {!installed.recalled && (
                <Button disabled={busy} onClick={() => switchCopy()} size="sm" variant="ghost">
                  <Copy aria-hidden />
                  {copy.another}
                </Button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="market-target">
              <span>{market.machine}</span>
            </div>
            {!field.invalid && <p>{copy.privateCopy}</p>}
          </>
        )}
      </>
    )
  }

  function renderSubmit() {
    return (
      <>
        {market.error && (
          <p role="alert">
            {copy.offline}{' '}
            <Button onClick={market.refresh} size="inline" variant="textStrong">
              {copy.retry}
            </Button>
          </p>
        )}
        {warnings.map(warning => (
          <p key={warning} role="status">
            {warning}
          </p>
        ))}
        {/* From the copy's own state, so a note goes away once its server is on.
            Skip repeating the full disclosure when the setup list above already renders it. */}
        {created.some(row => row.name === installed?.name) &&
          setup.off.map(item => (
            <div key={item.name} role="status">
              <p>{copy.offNote(item.title || item.name, connections.page.title)}</p>
              {!setup.panel && <McpDisclosure server={item.server!} />}
            </div>
          ))}
        {error && (
          <p className="text-destructive" role="alert">
            {error}
          </p>
        )}
        <Button
          disabled={busy || market.loading || Boolean(market.error) || invalid}
          loading={busy}
          onClick={submit}
          size="lg"
        >
          {installed ? <MessageSquareText /> : <Plus />}
          {label}
        </Button>
      </>
    )
  }

  return (
    <>
      <div className="market-scroll scroll-fade-y overscroll-contain" data-sheet-scroll ref={scroll}>
        <div className="market-person">
          <div aria-hidden className="market-cover">
            <span>{Array.from(recipe.name)[0]}</span>
            {recipe.imageUrl && <CatalogImage key={recipe.imageUrl} src={recipe.imageUrl} />}
          </div>
          <div>
            <SheetTitle>{recipe.name}</SheetTitle>
            {!installed && <AgentName {...field} busy={busy} onCancel={cancelRename} onChange={rename} />}
            <div className="market-byline">
              <AgentCredit recipe={recipe} />
            </div>
          </div>
        </div>
        <SheetDescription>{recipe.description}</SheetDescription>
        {installed?.recalled && (
          <div className="market-error" role="alert">
            <strong>{copy.recalled(copyName(installed))}</strong>
            <p>{installed.recalled}</p>
            <p>{installed.recalled_paused ? copy.recalledPaused : copy.recalledChat}</p>
          </div>
        )}
        <AgentSource recipe={recipe} />
        {recipe.tier === 'community' && (
          <p className="market-caution" role="note">
            {copy.caution}
          </p>
        )}
        <Contents
          granted={setup.toolsets}
          recipe={recipe}
          routines={installedRoutines(installed, setup.owner, recipe.routines, busy, setBusy)}
          setup={setup.panel?.(busy, setBusy)}
          starters={<Starters busy={busy} draft={draft} pick={pick} starters={starters} />}
        />
      </div>
      <div className="market-install">
        {renderCopySelector()}
        {renderSubmit()}
      </div>
    </>
  )
}

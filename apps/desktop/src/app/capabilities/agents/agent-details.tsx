import { useStore } from '@nanostores/react'
import { type ReactNode, useRef, useState } from 'react'

import type { AgentStarter, CatalogProfile } from '@/api/profiles'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { SHEET_INSET, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'
import { errorPageText } from '@/lib/error-page-text'
import { ExternalLink } from '@/lib/external-link'
import { AlertTriangle, CheckCircle2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $agentStarters, agentStartersKey, setAgentStarters } from '@/store/agent-starters'

import { CatalogImage } from '../catalog/catalog-card'
import { catalogLabel } from '../catalog/catalog-data'
import { useConnectionsCopy } from '../connectors/redesign/connections-copy'

import { AddFooter, CopyFooter } from './agent-footer'
import { useAppPackCopy } from './app-pack-copy'
import { AgentNameTaken, type AgentRecipe, profileIdFor, suggestedName } from './catalog'
import { refusal, unanswered } from './gateway-support'
import { useMarketCopy } from './market-copy'
import { RemovedRoutines } from './market-routines'
import { useMarketSetup } from './market-setup'
import { ModelKeyOption } from './model-key-option'
import { type AgentName, NameDialog } from './name-dialog'
import { itemTitle } from './plugin-identity'
import { ChipList, SectionCard } from './section-card'
import { OptionalSetup, RequiredItems, Routines, SetupTasks } from './setup-cards'
import { StarterChips } from './starter-chips'
import { ToolAccess } from './tool-access'
import { useUpdateReview } from './update-review'
import type { useMarketAgents } from './use-market-agents'

const TIER_TONE = { official: 'default', verified: 'success', community: 'muted' } as const

interface HeaderProps {
  recipe: AgentRecipe
  version?: string
  installed: boolean
}

function Header({ recipe, version, installed }: HeaderProps) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const { t } = useI18n()
  const { author, imageUrl, name, tier } = recipe
  return (
    <header className={cn('market-head', SHEET_INSET.x)}>
      <div aria-hidden className="market-avatar">
        <span>{Array.from(name)[0]}</span>
        {imageUrl && <CatalogImage key={imageUrl} src={imageUrl} />}
      </div>
      <div className="market-identity">
        <SheetTitle>{name}</SheetTitle>
        <div className="market-byline">
          {author && <bdi>{copy.by(author)}</bdi>}
          <Badge variant={TIER_TONE[tier]}>
            {tier !== 'community' && <CheckCircle2 aria-hidden />}
            {t.catalog.tierLabels[tier]}
          </Badge>
          {version && <bdi>v{version}</bdi>}
          {installed && <Badge variant="muted">{pack.installed}</Badge>}
        </div>
      </div>
    </header>
  )
}

function SourceLinks({ recipe }: { recipe: AgentRecipe }) {
  const { t } = useI18n()
  const { repo, sha, docsUrl } = recipe
  const pin = /^[a-f0-9]{40}$/i.test(sha) ? sha.slice(0, 7) : null
  if (!repo && !docsUrl && !pin) {
    return null
  }
  return (
    <div className="market-source">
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

function TextCard({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="market-text">
      <h3>{title}</h3>
      <div className="market-card">{children}</div>
    </section>
  )
}

/** An installed copy shows its own prompts, as its empty chat does: the listing can be a release it has
 *  not applied. */
function useStarters(recipe: AgentRecipe, installed: CatalogProfile | undefined, connectionId: string | null) {
  const cached = useStore($agentStarters)
  if (!installed) {
    return recipe.starters
  }
  // Right after Add the receipt is still on its way, so the cache answers.
  const own: readonly AgentStarter[] | undefined =
    installed.starters ?? cached[agentStartersKey(connectionId, installed.name)]
  return installed.recalled ? [] : (own ?? [])
}

function RecipeCards({ recipe, starters }: { recipe: AgentRecipe; starters: readonly AgentStarter[] }) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  const { description, instructions, job, notMyJob, playbooks } = recipe
  const skills = [...playbooks, ...recipe.skills.filter(row => !playbooks.some(book => book.name === row.name))]
  return (
    <>
      <TextCard title={t.catalog.about}>
        <SheetDescription>{description}</SheetDescription>
        <SourceLinks recipe={recipe} />
      </TextCard>
      {(job || notMyJob) && (
        <TextCard title={copy.what}>
          {job && <p>{job}</p>}
          {notMyJob && <p>{notMyJob}</p>}
        </TextCard>
      )}
      {skills.length > 0 && (
        <SectionCard info={copy.about.skills} title={t.skills.tabSkills} value={skills.length}>
          <ChipList
            items={skills.map(({ name, title, description }) => ({
              key: name,
              label: title || catalogLabel(name),
              hint: description
            }))}
          />
        </SectionCard>
      )}
      {starters.length > 0 && (
        <SectionCard title={copy.starters} value={starters.length}>
          <StarterChips starters={starters} />
        </SectionCard>
      )}
      {instructions && (
        <SectionCard
          info={copy.about.instructions}
          title={copy.instructions}
          value={t.assistant.approval.access.readOnly}
        >
          <p className="market-instructions">{instructions}</p>
        </SectionCard>
      )}
    </>
  )
}

/** A successful add can precede the next roster read. Never retry the POST on a chat failure. */
function copiesOf(id: string, listed: readonly CatalogProfile[], created: readonly CatalogProfile[]) {
  const copies = listed.filter(row => row.id === id)
  return [...copies, ...created.filter(row => !copies.some(copy => copy.name === row.name))]
}

type Setup = ReturnType<typeof useMarketSetup>
type Market = ReturnType<typeof useMarketAgents>

interface CopyLeadProps {
  recipe: AgentRecipe
  installed: CatalogProfile
  setup: Setup
  review: ReturnType<typeof useUpdateReview>
  busy: boolean
  setBusy: (value: boolean) => void
}

/** What an added copy still needs, or why the catalog removed it. It leads the sheet. */
function CopyLead({ recipe, installed, setup, review, busy, setBusy }: CopyLeadProps) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  if (installed.recalled) {
    return (
      <>
        <div className="market-recall" role="alert">
          <AlertTriangle aria-hidden />
          <div>
            <strong>{pack.recalled}</strong>
            <p>{installed.recalled}</p>
            <p>{installed.recalled_paused ? copy.recalledRoutines : copy.recalledSkills}</p>
          </div>
        </div>
        {setup.owner && <RemovedRoutines owner={setup.owner} />}
      </>
    )
  }
  const updateWarnings = setup.warnings.filter(warning => !isAnswered(warning, setup.items))
  const hasStatus = setup.failed || setup.items.length > 0 || Boolean(setup.pack.failure)
  return (
    <>
      {review?.trigger}
      {updateWarnings.length > 0 && (
        <div className="market-card market-update">
          {updateWarnings.map(warning => (
            <p key={warning} role="status">
              {warning}
            </p>
          ))}
        </div>
      )}
      {setup.managed && (
        <>
          <SetupTasks items={setup.items} setup={setup} />
          {!review?.open && setup.guides}
          {hasStatus && !setup.outdated && <div className="app-pack">{setup.pack.status}</div>}
        </>
      )}
      <Routines busy={busy} installed={installed} recipe={recipe} setBusy={setBusy} setup={setup} />
    </>
  )
}

interface CopyNotesProps {
  setup: Setup
  /** What Add warned about. It stays until the sheet closes, or until the key it asks for is there. */
  warnings?: readonly string[]
  /** Added while this sheet was open. */
  isNew: boolean
}

/** Whether a warning asks for a key that this copy has by now. */
function isAnswered(warning: string, items: Setup['items']) {
  const key = /(?:environment variable|model needs) ([A-Za-z_][A-Za-z0-9_]*)/.exec(warning)?.[1]
  return items.some(item => item.kind === 'env' && item.name === key && item.status === 'ready')
}

function CopyNotes({ setup, warnings, isNew }: CopyNotesProps) {
  const copy = useMarketCopy()
  const connections = useConnectionsCopy()
  return (
    <>
      {warnings
        ?.filter(warning => !isAnswered(warning, setup.items))
        .map(warning => (
          <p key={warning} role="status">
            {warning}
          </p>
        ))}
      {/* From the copy's own state, so a note goes away once its server is on. */}
      {isNew &&
        setup.off.map(item => (
          <p key={item.name} role="status">
            {copy.offNote(item.title || item.name, connections.page.title)}
          </p>
        ))}
      {!setup.managed && <RequiredItems setup={setup} />}
    </>
  )
}

function CopyProblem({ market, outdated }: { market: Market; outdated: boolean }) {
  const copy = useMarketCopy()
  if (!outdated && !market.error) {
    return null
  }
  return (
    <p className="market-problem" role="alert">
      {outdated ? copy.outdated : copy.offline}{' '}
      {!outdated && (
        <Button onClick={market.refresh} size="inline" variant="textStrong">
          {copy.retry}
        </Button>
      )}
    </p>
  )
}

interface DetailsProps {
  recipe: AgentRecipe
  market: Market
  /** False while the sheet slides out. */
  open: boolean
  busy: boolean
  setBusy: (value: boolean) => void
  onClose: () => void
}

/** One release of an agent on one machine. Keyed by both, so nothing read for another one is left. */
export function AgentDetails({ recipe, market, open, busy, setBusy, onClose }: DetailsProps) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const [selected, setSelected] = useState<string>()
  const [created, setCreated] = useState<CatalogProfile[]>([])
  const [naming, setNaming] = useState({ open: false, taken: true })
  const [taken, setTaken] = useState<string[]>([])
  /** The machine refused this agent for its own Hermes version. */
  const [refused, setRefused] = useState(false)
  const [error, setError] = useState<string>()
  const [warnings, setWarnings] = useState<Record<string, string[]>>({})
  const [useKey, setUseKey] = useState(false)
  const scroll = useRef<HTMLDivElement>(null)
  const primary = useRef<HTMLButtonElement>(null)
  const another = useRef<HTMLButtonElement>(null)
  // The key is copied only by a choice made for this Add, never by one left from an earlier visit.
  if (!open && useKey) {
    setUseKey(false)
  }

  const copies = copiesOf(recipe.id, market.installed, created)
  const installed = copies.find(row => row.name === selected) ?? copies[0]
  const starters = useStarters(recipe, installed, market.connectionId)
  const setup = useMarketSetup(recipe, installed?.name, market, busy, setBusy)
  // What failed while the machine was in trouble says nothing once it is back.
  const trouble = Boolean(market.error || setup.failed)
  const [troubled, setTroubled] = useState(trouble)
  if (trouble !== troubled) {
    setTroubled(trouble)
    if (!trouble) {
      setError(undefined)
      setRefused(false)
    }
  }
  const { recalled } = installed ?? {}
  const setupItems = recalled ? [] : setup.items
  const review = useUpdateReview(
    recalled ? { ...setup.pack, update: undefined } : setup.pack,
    setup.updateItems.map(itemTitle),
    <>
      <SetupTasks items={setup.updateItems} setup={setup} />
      {setup.guides}
    </>
  )
  const names = [...market.names, ...taken, ...copies.flatMap(row => [row.name, profileIdFor(row.display_name ?? '')])]
  const suggestion = suggestedName(recipe, names)
  const copyName = (row: CatalogProfile) => {
    const title = row.display_name || recipe.name
    return copies.some(other => other.name !== row.name && (other.display_name || recipe.name) === title)
      ? `${title} · ${row.name}`
      : title
  }

  function settle() {
    setBusy(false)
    // The button is disabled while it works, which drops the focus it had.
    requestAnimationFrame(() => {
      if (document.activeElement === document.body) {
        // Something still to set up can have taken the button away.
        const target = primary.current ?? scroll.current?.closest<HTMLElement>('[role=dialog]')
        target?.focus({ preventScroll: true })
      }
    })
  }

  function show(name: string) {
    setSelected(name)
    setError(undefined)
    if (scroll.current) {
      scroll.current.scrollTop = 0
    }
  }

  async function add({ title, id }: AgentName) {
    if (busy || market.loading || market.error || setup.blocked) {
      return
    }
    setBusy(true)
    setError(undefined)
    try {
      const result = await market.add(recipe.id, id, title, {
        ...setup.release,
        ...(market.modelKey && useKey ? { use_model_key: true } : {})
      })
      setAgentStarters(market.connectionId, result.name, recipe.starters)
      setCreated(rows => [...rows, { id: recipe.id, name: result.name, display_name: title }])
      show(result.name)
      setWarnings(all => ({ ...all, [result.name]: result.warnings }))
      setUseKey(false)
      setNaming(old => ({ ...old, open: false }))
    } catch (reason) {
      if (reason instanceof AgentNameTaken) {
        setTaken(rows => [...rows, id])
        setNaming(old => (old.open ? old : { open: true, taken: true }))
        return
      }
      const answer = refusal(reason)
      if (answer?.status === 400 && setup.refusesMinimum) {
        setRefused(true)
        setNaming(old => ({ ...old, open: false }))
        return
      }
      const why = errorPageText(reason) ?? (unanswered(reason) ? pack.noAnswer : (answer?.detail ?? ''))
      setError(`${copy.addFail} ${why}`.trim())
    } finally {
      settle()
    }
  }

  async function chat() {
    setBusy(true)
    setError(undefined)
    try {
      if (await market.chat(installed.name)) {
        onClose()
      }
    } catch (reason) {
      setError(errorPageText(reason) || copy.fail)
    } finally {
      settle()
    }
  }

  function askName(taken: boolean) {
    setError(undefined)
    setNaming({ open: true, taken })
  }

  function problem() {
    if (setup.outdated || refused) {
      return { message: copy.outdated }
    }
    if (market.error) {
      return { message: copy.offline, retry: market.refresh }
    }
    if (setup.failed) {
      return { message: setup.failure, retry: setup.retry, retrying: setup.retrying }
    }
  }

  const failure = error && !naming.open && (
    <p className="text-destructive" role="alert">
      {error}
    </p>
  )
  const modelKey = <ModelKeyOption checked={useKey} disabled={busy} modelKey={market.modelKey} onChange={setUseKey} />

  function renderFooter() {
    const blocker = problem()
    if (!installed) {
      return (
        <AddFooter
          busy={busy && !naming.open}
          community={recipe.tier === 'community'}
          loading={market.loading || (setup.blocked && !blocker)}
          market={market}
          notes={
            <>
              {failure}
              <RequiredItems setup={setup} />
              {!blocker && modelKey}
            </>
          }
          onAdd={() => (suggestion.title === recipe.name ? void add(suggestion) : askName(true))}
          primary={primary}
          problem={blocker}
        />
      )
    }
    if (review?.open) {
      return review.footer
    }
    return (
      <CopyFooter
        another={another}
        busy={busy}
        canChat={!recalled && !setupItems.some(item => item.required && setup.pack.isUnset(item))}
        copies={copies}
        copyName={copyName}
        installed={installed}
        market={market}
        notes={
          <CopyNotes
            isNew={created.some(row => row.name === installed.name)}
            setup={setup}
            warnings={warnings[installed.name]}
          />
        }
        onAnother={() => askName(suggestion.title !== recipe.name)}
        onChat={() => void chat()}
        onSelect={show}
        primary={primary}
        problem={
          <>
            <CopyProblem market={market} outdated={setup.outdated} />
            {failure}
          </>
        }
      />
    )
  }

  return (
    <>
      <div className="market-scroll" data-sheet-scroll="" ref={scroll}>
        <Header
          installed={Boolean(installed)}
          recipe={recipe}
          version={
            installed && !created.some(row => row.name === installed.name)
              ? (installed.version ?? setup.installedVersion)
              : recipe.version
          }
        />
        {review?.open && <div className={cn('market-body', SHEET_INSET.x)}>{review.body}</div>}
        {/* Hidden, not removed: a half-typed key and the open cards are still there afterwards. */}
        <div className={cn('market-body', SHEET_INSET.x)} hidden={review?.open}>
          {installed && (
            <CopyLead
              busy={busy}
              installed={installed}
              recipe={recipe}
              review={review}
              setBusy={setBusy}
              setup={setup}
            />
          )}
          <RecipeCards key={`about:${installed?.name}`} recipe={recipe} starters={starters} />
          {/* An older machine cannot set up an added copy. Its items then only say what the agent declares. */}
          {(!installed || !setup.managed) && !recalled && <OptionalSetup setup={setup} />}
          {!installed && <Routines busy={busy} recipe={recipe} setBusy={setBusy} setup={setup} />}
          <ToolAccess granted={setup.toolsets} installed={Boolean(installed)} loading={setup.waiting} recipe={recipe} />
        </div>
      </div>
      {renderFooter()}
      <NameDialog
        busy={busy}
        error={error}
        // Once added, the copy itself has the name. The closing dialog says nothing about that.
        isTaken={id => naming.open && names.some(name => name.toLowerCase() === id)}
        onCancel={() => {
          setNaming(old => ({ ...old, open: false }))
          // The choice was made in this dialog. A first Add makes it in the footer and keeps it.
          if (installed) {
            setUseKey(false)
          }
        }}
        onClosed={() => (naming.taken && !installed ? primary : another.current ? another : primary).current?.focus()}
        onSubmit={name => void add(name)}
        open={naming.open}
        suggestion={suggestion}
        taken={naming.taken}
      >
        {installed && modelKey}
      </NameDialog>
    </>
  )
}

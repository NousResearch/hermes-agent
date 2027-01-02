import { useStore } from '@nanostores/react'
import { type ReactNode, type RefObject, useEffect, useEffectEvent, useRef, useState } from 'react'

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
import { newerHermesDetail, refusal, unanswered } from './gateway-support'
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

interface NewCopyProps {
  recipe: AgentRecipe
  /** The copy already here, when there is one. */
  setup: Setup | undefined
  next: Setup
  blocker: Problem | undefined
  modelKey: ReactNode
}

/** What the name dialog says besides the name. A first Add has shown the release in the sheet. */
function NewCopy({ recipe, setup, next, blocker, modelKey }: NewCopyProps) {
  return (
    <>
      {setup && <NewCopyReview next={next} recipe={recipe} setup={setup} />}
      {blocker ? <DialogProblem {...blocker} /> : setup && modelKey}
    </>
  )
}

/** What a further copy brings. It gets the listed release, which can ask for more than the copy already here. */
function NewCopyReview({ recipe, setup, next }: { recipe: AgentRecipe; setup: Setup; next: Setup }) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const { version } = recipe
  const known = new Set(setup.items.map(identityOf))
  if (version === setup.installedVersion && next.items.every(item => known.has(identityOf(item)))) {
    return null
  }
  return (
    <div className="market-new-copy">
      {version && <p>{setup.installedVersion ? pack.versions(setup.installedVersion, version) : `v${version}`}</p>}
      {recipe.tier === 'community' && <p role="note">{copy.caution}</p>}
      <RequiredItems setup={next} />
      <OptionalSetup setup={next} />
    </div>
  )
}

const identityOf = ({ kind, name, ref, required }: Setup['items'][number]) =>
  JSON.stringify([kind, name, ref, Boolean(required)])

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
  if (setup.heldUpdate) {
    updateWarnings.unshift(setup.heldUpdate)
  }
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

interface Problem {
  message: string
  retry?: () => void
  retrying?: boolean
  /** The agent's format is too new, so there is no Add at all. */
  noAdd?: boolean
}

/** Why nothing can be added now, and whether asking again can help. */
function useProblem(
  market: Market,
  next: Setup,
  refused: string | undefined,
  newerFormat?: boolean
): Problem | undefined {
  const copy = useMarketCopy()
  const newer = refused || next.newerHermes
  if (newer) {
    return { message: newer, noAdd: true }
  }
  if (next.outdated || refused === '') {
    return { message: copy.outdated, noAdd: newerFormat }
  }
  if (market.error) {
    return { message: copy.offline, retry: market.refresh }
  }
  return next.failed ? { message: next.failure, retry: next.retry, retrying: next.retrying } : undefined
}

/** Calls `onRecover` once the machine is back. What failed meanwhile then says nothing any more. */
function useRecovery(trouble: boolean, onRecover: () => void) {
  const [troubled, setTroubled] = useState(trouble)
  if (trouble !== troubled) {
    setTroubled(trouble)
    if (!trouble) {
      onRecover()
    }
  }
}

function DialogProblem({ message, retry, retrying }: Problem) {
  const copy = useMarketCopy()
  return (
    <p className="market-problem" role="alert">
      {message}{' '}
      {retry && (
        <Button disabled={retrying} onClick={retry} size="inline" type="button" variant="textStrong">
          {copy.retry}
        </Button>
      )}
    </p>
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

/** To Start chat, or to the first thing to set up when that has to come first. */
function focusNextStep(content: HTMLElement | null, primary: HTMLElement | null) {
  const sheet = content?.closest<HTMLElement>('[role=dialog]')
  const next = primary ?? sheet?.querySelector<HTMLElement>('[data-required] button[data-variant=default]') ?? sheet
  next?.focus({ preventScroll: next === primary })
}

/** Runs `onArrive` once after `landing` turns true, when none of `waits` holds any more. */
function useLanding(landing: boolean, waits: readonly (boolean | undefined)[], onArrive: () => void) {
  const arrived = landing && !waits.some(Boolean)
  const land = useEffectEvent(onArrive)
  useEffect(() => {
    if (arrived) {
      land()
    }
  }, [arrived])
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

interface SheetBodyProps extends Omit<CopyLeadProps, 'installed'> {
  installed: CatalogProfile | undefined
  isNew: boolean
  starters: readonly AgentStarter[]
  scroll: RefObject<HTMLDivElement | null>
}

function SheetBody({ recipe, installed, isNew, setup, review, starters, scroll, busy, setBusy }: SheetBodyProps) {
  return (
    <div className="market-scroll" data-sheet-scroll="" ref={scroll}>
      <Header
        installed={Boolean(installed)}
        recipe={recipe}
        version={installed && !isNew ? (installed.version ?? setup.installedVersion) : recipe.version}
      />
      {review?.open && <div className={cn('market-body', SHEET_INSET.x)}>{review.body}</div>}
      {/* Hidden, not removed: a half-typed key and the open cards are still there afterwards. */}
      <div className={cn('market-body', SHEET_INSET.x)} hidden={review?.open}>
        {installed && (
          <CopyLead busy={busy} installed={installed} recipe={recipe} review={review} setBusy={setBusy} setup={setup} />
        )}
        <RecipeCards key={`about:${installed?.name}`} recipe={recipe} starters={starters} />
        {/* An older machine cannot set up an added copy. Its items then only say what the agent declares. */}
        {(!installed || !setup.managed) && !installed?.recalled && <OptionalSetup setup={setup} />}
        {!installed && <Routines busy={busy} recipe={recipe} setBusy={setBusy} setup={setup} />}
        <ToolAccess granted={setup.toolsets} installed={Boolean(installed)} loading={setup.waiting} recipe={recipe} />
      </div>
    </div>
  )
}

/** One release of an agent on one machine. Keyed by both, so nothing read for another one is left. */
export function AgentDetails({ recipe, market, open, busy, setBusy, onClose }: DetailsProps) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const [selected, setSelected] = useState<string>()
  const [created, setCreated] = useState<CatalogProfile[]>([])
  const [naming, setNaming] = useState({ open: false, taken: true })
  const [taken, setTaken] = useState<string[]>([])
  /** The machine refused this agent for its own Hermes version: its reason, or '' when it gave none. */
  const [refused, setRefused] = useState<string>()
  const [error, setError] = useState<string>()
  const [warnings, setWarnings] = useState<Record<string, string[]>>({})
  const [useKey, setUseKey] = useState(false)
  /** An Add or an update has just worked. The focus goes to what comes next once the setup says what that is. */
  const [landing, setLanding] = useState(false)
  const [asking, setAsking] = useState(false)
  const scroll = useRef<HTMLDivElement>(null)
  const primary = useRef<HTMLButtonElement>(null)
  const another = useRef<HTMLButtonElement>(null)
  // The key is copied only by a choice made for this Add, never by one left from an earlier visit.
  if (!open && useKey) {
    setUseKey(false)
  }

  const copies = copiesOf(recipe.id, market.installed, created)
  const installed = copies.find(row => row.name === selected) ?? copies[0]
  /** Added while this sheet was open. */
  const isNew = created.some(row => row.name === installed?.name)
  const starters = useStarters(recipe, installed, market.connectionId)
  const setup = useMarketSetup(recipe, installed?.name, market, busy, setBusy, {
    onUpdated: () => setLanding(true)
  })
  // The page keeps showing the copy that is here. Only the dialog looks at the release a new one gets.
  const preview = useMarketSetup(recipe, undefined, market, busy, setBusy, {
    active: Boolean(installed) && naming.open
  })
  const next = installed ? preview : setup
  const blocker = useProblem(market, next, refused, recipe.newerFormat)
  useRecovery(Boolean(market.error || setup.failed || (naming.open && next.failed)), () => {
    setError(undefined)
    setRefused(undefined)
  })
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

  useLanding(landing, [busy, asking, setup.waiting, market.loading, review?.open], () => {
    focusNextStep(scroll.current, primary.current)
    setLanding(false)
  })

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
    if (busy || market.loading || market.error || next.blocked || refused !== undefined) {
      return
    }
    setBusy(true)
    setError(undefined)
    try {
      const result = await market.add(recipe.id, id, title, {
        ...next.release,
        ...(market.modelKey && useKey ? { use_model_key: true } : {})
      })
      setAgentStarters(market.connectionId, result.name, recipe.starters)
      setCreated(rows => [...rows, { id: recipe.id, name: result.name, display_name: title }])
      show(result.name)
      setWarnings(all => ({ ...all, [result.name]: result.warnings }))
      setUseKey(false)
      setNaming(old => ({ ...old, open: false }))
      setLanding(true)
    } catch (reason) {
      if (reason instanceof AgentNameTaken) {
        setTaken(rows => [...rows, id])
        setNaming(old => (old.open ? old : { open: true, taken: true }))
        setAsking(true)
        return
      }
      const answer = refusal(reason)
      const newer = newerHermesDetail(reason)
      if (newer || (answer?.status === 400 && next.refusesMinimum)) {
        setRefused(newer ?? '')
        // A further copy says so in its dialog. The copy already here is fine.
        setNaming(old => ({ ...old, open: old.open && Boolean(installed) }))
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
    setRefused(undefined)
    setNaming({ open: true, taken })
    setAsking(true)
  }

  const failure = error && !naming.open && (
    <p className="text-destructive" role="alert">
      {error}
    </p>
  )
  const modelKey = <ModelKeyOption checked={useKey} disabled={busy} modelKey={market.modelKey} onChange={setUseKey} />

  function renderFooter() {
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
        canAdd={!recipe.newerFormat}
        canChat={!recalled && !setupItems.some(item => item.required && setup.pack.isUnset(item))}
        copies={copies}
        copyName={copyName}
        installed={installed}
        market={market}
        notes={<CopyNotes isNew={isNew} setup={setup} warnings={warnings[installed.name]} />}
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
      <SheetBody
        busy={busy}
        installed={installed}
        isNew={isNew}
        recipe={recipe}
        review={review}
        scroll={scroll}
        setBusy={setBusy}
        setup={setup}
        starters={starters}
      />
      {renderFooter()}
      <NameDialog
        blocked={market.loading || next.blocked || Boolean(blocker)}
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
        onClosed={() => {
          setAsking(false)
          if (!landing) {
            const opener = installed && another.current ? another : primary
            opener.current?.focus()
          }
        }}
        onSubmit={name => void add(name)}
        open={naming.open}
        suggestion={suggestion}
        taken={naming.taken}
      >
        {naming.open && (
          <NewCopy blocker={blocker} modelKey={modelKey} next={next} recipe={recipe} setup={installed && setup} />
        )}
      </NameDialog>
    </>
  )
}

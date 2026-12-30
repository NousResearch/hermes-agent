import { useStore } from '@nanostores/react'
import { type ReactNode, useRef, useState } from 'react'

import type { AgentStarter, CatalogProfile } from '@/api/profiles'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { SHEET_INSET, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'
import { errorPageText } from '@/lib/error-page-text'
import { ExternalLink } from '@/lib/external-link'
import { CheckCircle2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $agentStarters, agentStartersKey, setAgentStarters } from '@/store/agent-starters'

import { CatalogImage } from '../catalog/catalog-card'
import { catalogLabel } from '../catalog/catalog-data'
import { useConnectionsCopy } from '../connectors/redesign/connections-copy'

import { AddFooter, CopyFooter } from './agent-footer'
import { useAppPackCopy } from './app-pack-copy'
import { AgentNameTaken, type AgentRecipe, profileIdFor, suggestedName } from './catalog'
import { useMarketCopy } from './market-copy'
import { useMarketSetup } from './market-setup'
import { ModelKeyOption } from './model-key-option'
import { type AgentName, NameDialog } from './name-dialog'
import { ChipList, SectionCard } from './section-card'
import { OptionalSetup, RequiredItems, RoutinesCard } from './setup-cards'
import { StarterChips } from './starter-chips'
import { ToolAccess } from './tool-access'
import type { useMarketAgents } from './use-market-agents'

const TIER_TONE = { official: 'default', verified: 'success', community: 'muted' } as const

function Header({ recipe }: { recipe: AgentRecipe }) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  const { author, imageUrl, name, tier, version } = recipe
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

interface DetailsProps {
  recipe: AgentRecipe
  market: ReturnType<typeof useMarketAgents>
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
  const connections = useConnectionsCopy()
  const { t } = useI18n()
  const [selected, setSelected] = useState<string>()
  const [created, setCreated] = useState<CatalogProfile[]>([])
  const [naming, setNaming] = useState({ open: false, taken: true })
  const [refused, setRefused] = useState<string[]>([])
  const [error, setError] = useState<string>()
  const [warnings, setWarnings] = useState<string[]>([])
  const [useKey, setUseKey] = useState(false)
  const scroll = useRef<HTMLDivElement>(null)
  const primary = useRef<HTMLButtonElement>(null)
  const another = useRef<HTMLButtonElement>(null)
  // The key is copied only by a choice made for this Add, never by one left from an earlier visit.
  if (!open && useKey) {
    setUseKey(false)
  }

  // A successful add can precede the next roster read. Never retry the POST on a chat failure.
  const copies = market.installed.filter(row => row.id === recipe.id)
  for (const row of created) {
    if (!copies.some(copy => copy.name === row.name)) {
      copies.push(row)
    }
  }
  const installed = copies.find(row => row.name === selected) ?? copies[0]
  const starters = useStarters(recipe, installed, market.connectionId)
  const setup = useMarketSetup(recipe, installed?.name, market, busy, setBusy)
  const names = [
    ...market.names,
    ...refused,
    ...copies.flatMap(row => [row.name, profileIdFor(row.display_name ?? '')])
  ]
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
        primary.current?.focus({ preventScroll: true })
      }
    })
  }

  function show(name: string) {
    setSelected(name)
    setWarnings([])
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
      setWarnings(result.warnings)
      setUseKey(false)
      setNaming(old => ({ ...old, open: false }))
    } catch (reason) {
      if (reason instanceof AgentNameTaken) {
        setRefused(rows => [...rows, id])
        setNaming(old => (old.open ? old : { open: true, taken: true }))
      } else {
        setError(errorPageText(reason) || copy.fail)
      }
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
    if (setup.outdated) {
      return { message: copy.outdated }
    }
    if (market.error) {
      return { message: copy.offline, retry: market.refresh }
    }
    if (setup.failed) {
      return { message: pack.refreshError, retry: setup.retry, retrying: setup.retrying }
    }
  }

  const failure = error && !naming.open && (
    <p className="text-destructive" role="alert">
      {error}
    </p>
  )
  const modelKey = <ModelKeyOption checked={useKey} disabled={busy} modelKey={market.modelKey} onChange={setUseKey} />
  const skills = [...recipe.playbooks, ...recipe.skills.filter(row => !recipe.playbooks.some(p => p.name === row.name))]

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
    return (
      <CopyFooter
        another={another}
        busy={busy}
        copies={copies}
        copyName={copyName}
        installed={installed}
        market={market}
        notes={
          <>
            {warnings.map(warning => (
              <p key={warning} role="status">
                {warning}
              </p>
            ))}
            {/* From the copy's own state, so a note goes away once its server is on. */}
            {created.some(row => row.name === installed.name) &&
              setup.off.map(item => (
                <p key={item.name} role="status">
                  {copy.offNote(item.title || item.name, connections.page.title)}
                </p>
              ))}
            <RequiredItems setup={setup} />
          </>
        }
        onAnother={() => askName(suggestion.title !== recipe.name)}
        onChat={() => void chat()}
        onSelect={show}
        primary={primary}
        problem={
          <>
            {(setup.outdated || market.error) && (
              <p className="market-problem" role="alert">
                {setup.outdated ? copy.outdated : copy.offline}{' '}
                {!setup.outdated && (
                  <Button onClick={market.refresh} size="inline" variant="textStrong">
                    {copy.retry}
                  </Button>
                )}
              </p>
            )}
            {setup.failed && !setup.outdated && <div className="app-pack">{setup.pack.status}</div>}
            {failure}
          </>
        }
      />
    )
  }

  return (
    <>
      <div className="market-scroll" data-sheet-scroll="" ref={scroll}>
        <Header recipe={recipe} />
        <div className={cn('market-body', SHEET_INSET.x)}>
          {installed?.recalled && (
            <div className="market-card market-recall" role="alert">
              <strong>{copy.recalled(copyName(installed))}</strong>
              <p>{installed.recalled}</p>
              <p>{installed.recalled_paused ? copy.recalledPaused : copy.recalledChat}</p>
            </div>
          )}
          {(setup.pack.update || setup.pendingUpdate || setup.warnings.length > 0) && (
            <div className="market-card market-update app-pack">
              {setup.pendingUpdate && <p>{copy.requiredUpdate}</p>}
              {setup.pack.update}
              {setup.warnings.map(warning => (
                <p key={warning} role="status">
                  {warning}
                </p>
              ))}
            </div>
          )}
          <TextCard title={t.catalog.about}>
            <SheetDescription>{recipe.description}</SheetDescription>
            <SourceLinks recipe={recipe} />
          </TextCard>
          {(recipe.job || recipe.notMyJob) && (
            <TextCard title={copy.what}>
              {recipe.job && <p>{recipe.job}</p>}
              {recipe.notMyJob && <p>{recipe.notMyJob}</p>}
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
              <StarterChips key={installed?.name} starters={starters} />
            </SectionCard>
          )}
          {recipe.instructions && (
            <SectionCard
              info={copy.about.instructions}
              title={copy.instructions}
              value={t.assistant.approval.access.readOnly}
            >
              <p className="market-instructions">{recipe.instructions}</p>
            </SectionCard>
          )}
          <OptionalSetup key={`setup:${installed?.name}`} setup={setup} />
          <RoutinesCard busy={busy} installed={installed} recipe={recipe} setBusy={setBusy} setup={setup} />
          <ToolAccess granted={setup.toolsets} installed={Boolean(installed)} loading={setup.waiting} recipe={recipe} />
          {setup.managed && (
            <div className="app-pack">
              {setup.guides}
              {!setup.failed && setup.pack.items.length > 0 && setup.pack.status}
            </div>
          )}
        </div>
      </div>
      {renderFooter()}
      <NameDialog
        busy={busy}
        error={error}
        // Once added, the copy itself has the name. The closing dialog says nothing about that.
        isTaken={id => naming.open && names.some(name => name.toLowerCase() === id)}
        onCancel={() => setNaming(old => ({ ...old, open: false }))}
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

import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useEffect, useId, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { getGlobalModelOptions } from '@/hermes'
import type { CronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { PORTAL_AGENT_MASKS } from '@/lib/portal-profile-color'
import { useRootAttribute } from '@/lib/root-attribute'
import { asText } from '@/lib/text'
import { setMainModelAssignment } from '@/store/model-assignment'
import { $portalAgentAvatars, resolvePortalAgentAvatar } from '@/store/portal-agent-avatar'
import { persistPortalAgentAppearance } from '@/store/portal-agent-avatar-sync'
import { $profileColors, profileLabel } from '@/store/profile'
import type { ProfileInfo } from '@/types/hermes'

import { CRON_ROUTE } from '../routes'
import { useAgentRoutineList, useRoutinesPageLinks, useScheduleWords } from '../routines/agent-routines'
import { routineIssue, routineTitle } from '../routines/routine-model'
import { StatusChip } from '../routines/routine-parts'
import { enumOptionsFor, getNested } from '../settings/helpers'

import { useAgentDialogs } from './agent-dialogs'
import { agentPageHref } from './agent-page-route'
import type { AgentRouteOwner } from './data'
import { useAgentOverviewCopy } from './overview-copy'
import { PortalAvatarRow } from './settings-general'
import { agentSettingsFullHref } from './settings-routes'
import { useConfigFieldSave } from './use-config-field-save'

interface SheetFrameProps {
  children: ReactNode
  description: string
  onClose: () => void
  title: string
}

/** The shared 640px slide-over: it covers the Overview, a close button sits top-right, and its
 *  blocks follow the same 524px column inside the panel. */
function SheetFrame({ children, description, onClose, title }: SheetFrameProps) {
  const { t } = useI18n()
  useRootAttribute('data-agent-sheet', true)

  return (
    <Sheet onOpenChange={open => !open && onClose()} open>
      <SheetContent className="agent-sheet" data-page-surface="" showCloseButton={false}>
        <div className="agent-sheet-toprow">
          <SheetCloseButton
            aria-label={t.common.close}
            asDialogClose
            className="agent-sheet-close"
            srLabel={t.common.close}
          />
        </div>
        <header className="agent-sheet-header">
          <SheetTitle className="agent-sheet-title">{title}</SheetTitle>
          <p className="agent-sheet-description">{description}</p>
        </header>
        <div className="agent-sheet-body">{children}</div>
      </SheetContent>
    </Sheet>
  )
}

/** A sheet's list while its query is in flight: same row geometry, never the empty copy. */
function SheetSkeletonRows() {
  return (
    <div aria-busy="true" className="agent-sheet-card">
      {Array.from({ length: 3 }, (_, index) => (
        <div aria-hidden className="agent-choice-option" key={index}>
          <span className="agent-choice-text">
            <span className="agent-overview-skeleton" style={{ width: '9rem' }} />
            <span className="agent-overview-skeleton mt-2" style={{ width: '6rem' }} />
          </span>
        </div>
      ))}
    </div>
  )
}

interface SheetErrorProps {
  message: string
  onRetry: () => void
  retryLabel: string
}

/** The failure banner under the sheet header: the Connections error anatomy, with its own Try again
 *  button, never a toast that leaves the failed option ambiguous. */
export function SheetError({ message, onRetry, retryLabel }: SheetErrorProps) {
  return (
    <div className="conn-banner conn-banner-error agent-sheet-banner" role="alert">
      <div className="conn-banner-text">
        <strong>{message}</strong>
      </div>
      <button className="conn-retry" onClick={onRetry} type="button">
        {retryLabel}
      </button>
    </div>
  )
}

interface ChoiceOption {
  value: string
  label: string
  description?: string
}

interface ChoiceSheetProps {
  description: string
  moreHref?: string
  onClose: () => void
  onSelect: (value: string) => Promise<unknown>
  options: readonly ChoiceOption[]
  title: string
  value: string
}

/** One option per row; picking one saves at once, and a failed write puts the previous choice back
 *  while the failure banner offers a retry. A sheet that stands in for a fuller page links to it. */
export function ChoiceSheet({ description, moreHref, onClose, onSelect, options, title, value }: ChoiceSheetProps) {
  const copy = useAgentOverviewCopy()
  const name = useId()
  const [selected, setSelected] = useState(value)
  const [pending, setPending] = useState<null | typeof selected>(null)
  const [error, setError] = useState(false)
  const [saving, setSaving] = useState(false)
  useEffect(() => {
    if (!saving) {
      setSelected(value)
    }
  }, [saving, value])

  async function choose(next: string) {
    if (saving || next === selected) {
      return
    }

    const previous = selected
    setSelected(next)
    setSaving(true)
    setError(false)
    setPending(null)

    try {
      await onSelect(next)
    } catch {
      setSelected(previous)
      setPending(next)
      setError(true)
    } finally {
      setSaving(false)
    }
  }

  return (
    <SheetFrame description={description} onClose={onClose} title={title}>
      {error && (
        <SheetError
          message={copy.sheetCouldNotSave}
          onRetry={() => pending !== null && void choose(pending)}
          retryLabel={copy.tryAgain}
        />
      )}
      <div className="agent-sheet-card" role="radiogroup">
        {options.map(option => (
          <label className="agent-choice-option" data-selected={selected === option.value ? '' : undefined} key={option.value}>
            <input
              checked={selected === option.value}
              className="sr-only"
              disabled={saving}
              name={name}
              onChange={() => void choose(option.value)}
              type="radio"
              value={option.value}
            />
            <span className="agent-choice-text">
              <span className="agent-choice-title">{option.label}</span>
              {option.description && <span className="agent-choice-description">{option.description}</span>}
            </span>
            <span aria-hidden className="agent-choice-radio">
              {selected === option.value && <Codicon name="check" />}
            </span>
          </label>
        ))}
      </div>
      {moreHref && <SheetMoreLink href={moreHref} label={copy.moreSettings} />}
    </SheetFrame>
  )
}

/** The sheet's quiet way out: the one-row choice stays the fast path, the full editor is one click. */
function SheetMoreLink({ href, label }: { href: string; label: string }) {
  const navigate = useNavigate()

  return (
    <button className="agent-sheet-more" onClick={() => navigate(href)} type="button">
      {label}
      <Codicon aria-hidden name="chevron-right" />
    </button>
  )
}

export function NameColorSheet({
  onClose,
  onRenamed,
  owner,
  profile
}: {
  onClose: () => void
  onRenamed?: (name: string) => Promise<void>
  owner: AgentRouteOwner
  profile?: ProfileInfo
}) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const colors = useStore($profileColors)
  const storedAvatars = useStore($portalAgentAvatars)
  const current = resolvePortalAgentAvatar(
    owner.profile,
    storedAvatars,
    colors,
    undefined,
    owner.connectionId
  ).mask.id
  const [selected, setSelected] = useState(current)
  const [pending, setPending] = useState<null | string>(null)
  const [error, setError] = useState(false)
  const [saving, setSaving] = useState(false)
  const { open, dialogs } = useAgentDialogs({ onRenamed })

  useEffect(() => {
    if (!saving) {
      setSelected(current)
    }
  }, [current, saving])

  async function choose(color: string, id: typeof selected) {
    if (saving || id === selected) {
      return
    }

    const previous = selected
    setSelected(id)
    setSaving(true)
    setError(false)

    try {
      await persistPortalAgentAppearance(owner, { color }, { throwOnFailure: true })
    } catch {
      setSelected(previous)
      setPending(id)
      setError(true)
    } finally {
      setSaving(false)
    }
  }

  return (
    <SheetFrame description={copy.sheetNameColorDescription} onClose={onClose} title={copy.nameColor}>
      {error && (
        <SheetError
          message={copy.sheetCouldNotSave}
          onRetry={() => {
            const mask = PORTAL_AGENT_MASKS.find(candidate => candidate.id === pending)

            if (mask) {
              void choose(mask.hue, mask.id)
            }
          }}
          retryLabel={copy.tryAgain}
        />
      )}
      <section aria-label={copy.nameColor} className="agent-sheet-card agent-name-color-card">
        <div className="agent-name-row">
          <span className="agent-choice-text">
            <span className="agent-choice-title">{profile ? profileLabel(profile) : owner.profile}</span>
            <span className="agent-choice-description">{owner.profile}</span>
          </span>
          <Button
            disabled={!profile}
            onClick={() => profile && open({ kind: 'rename', owner, profile })}
            size="sm"
            variant="secondary"
          >
            {t.profiles.rename}
          </Button>
        </div>
        <div aria-label={copy.nameColor} className="agent-sheet-swatches" role="group">
          {PORTAL_AGENT_MASKS.map(mask => (
            <button
              aria-label={mask.label}
              aria-pressed={selected === mask.id}
              className="agent-sheet-swatch"
              data-selected={selected === mask.id ? '' : undefined}
              disabled={saving}
              key={mask.id}
              onClick={() => void choose(mask.hue, mask.id)}
              style={{ color: mask.token }}
              type="button"
            />
          ))}
        </div>
      </section>
      <div className="agent-sheet-card agent-name-color-card">
        <PortalAvatarRow label={copy.nameColor} owner={owner} />
      </div>
      {dialogs}
    </SheetFrame>
  )
}

export function ConversationStyleSheet({
  onClose,
  owner
}: {
  onClose: () => void
  owner: AgentRouteOwner
}) {
  const copy = useAgentOverviewCopy()
  const { config, saveFields, get } = useConfigFieldSave(owner)
  const options = (enumOptionsFor('display.personality', '', config.data ?? {}) ?? []).map(value => ({
    label: value ? prettify(value) : copy.defaultOption,
    value
  }))

  return (
    <ChoiceSheet
      description={copy.sheetStyleDescription}
      moreHref={agentSettingsFullHref(owner, 'chat')}
      onClose={onClose}
      onSelect={value => saveFields([{ key: 'display.personality', value }])}
      options={options}
      title={copy.conversationStyle}
      value={asText(get('display.personality'))}
    />
  )
}

export function VoiceSheet({ onClose, owner }: { onClose: () => void; owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { config, saveFields, get } = useConfigFieldSave(owner)
  const options = (enumOptionsFor('tts.provider', '', config.data ?? {}) ?? []).map(value => ({
    label: prettify(value),
    value
  }))

  return (
    <ChoiceSheet
      description={copy.sheetVoiceDescription}
      moreHref={agentSettingsFullHref(owner, 'voice')}
      onClose={onClose}
      onSelect={value => saveFields([{ key: 'tts.provider', value }])}
      options={options}
      title={copy.voice}
      value={asText(get('tts.provider'))}
    />
  )
}

export function AskBeforeActingSheet({ onClose, owner }: { onClose: () => void; owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const { saveFields, get } = useConfigFieldSave(owner)
  const copyApproval = t.shell.approvalMode
  const options = (['manual', 'smart', 'off'] as const).map(value => ({
    description: {
      manual: copyApproval.manualDescription,
      off: copyApproval.offDescription,
      smart: copyApproval.smartDescription
    }[value],
    label: copyApproval[value],
    value
  }))

  return (
    <ChoiceSheet
      description={copy.sheetAskDescription}
      moreHref={agentSettingsFullHref(owner, 'safety')}
      onClose={onClose}
      onSelect={value => saveFields([{ key: 'approvals.mode', value }])}
      options={options}
      title={copy.askBeforeActing}
      value={asText(get('approvals.mode')) || 'smart'}
    />
  )
}

export function ModelSheet({
  onClose,
  onMainModelChanged,
  owner
}: {
  onClose: () => void
  onMainModelChanged?: (provider: string, model: string) => void
  owner: AgentRouteOwner
}) {
  const copy = useAgentOverviewCopy()
  const { config } = useConfigFieldSave(owner)
  const models = useQuery({
    queryKey: ['agent-model-options', owner.connectionId, owner.profile],
    queryFn: () => getGlobalModelOptions({}, owner)
  })
  const currentModel = asText(getNested(config.data ?? {}, 'model.default') || getNested(config.data ?? {}, 'model'))
  const currentProvider = asText(getNested(config.data ?? {}, 'model.provider'))
  const options =
    models.data?.providers.flatMap(provider =>
      (provider.models ?? []).map(model => ({
        description: provider.name,
        label: model,
        value: `${provider.slug}\u0000${model}`
      }))
    ) ?? []

  async function choose(value: string) {
    const [provider, model] = value.split('\u0000')
    const row = models.data?.providers.find(candidate => candidate.slug === provider)

    if (!provider || !model) {
      return
    }

    await setMainModelAssignment(
      {
        model,
        provider,
        ...(row?.api_url ? { base_url: row.api_url } : {})
      },
      owner
    )
    await config.refetch()
    onMainModelChanged?.(provider, model)
  }

  if (models.isPending) {
    return (
      <SheetFrame description={copy.sheetModelDescription} onClose={onClose} title={copy.aiModel}>
        <SheetSkeletonRows />
      </SheetFrame>
    )
  }

  if (models.isError) {
    return (
      <SheetFrame description={copy.sheetModelDescription} onClose={onClose} title={copy.aiModel}>
        <SheetError
          message={copy.loadFailed}
          onRetry={() => void models.refetch()}
          retryLabel={copy.retry}
        />
        <SheetMoreLink href={agentSettingsFullHref(owner, 'model')} label={copy.moreSettings} />
      </SheetFrame>
    )
  }

  if (!options.length) {
    // A settled empty list is not a load in flight: say so and open the place that fixes it.
    return (
      <SheetFrame description={copy.sheetModelDescription} onClose={onClose} title={copy.aiModel}>
        <div className="agent-sheet-empty-block" role="status">
          <p>{copy.noModels}</p>
          <SheetMoreLink href={agentPageHref(owner, { kind: 'legacy', section: 'providers' })} label={copy.providers} />
        </div>
        <SheetMoreLink href={agentSettingsFullHref(owner, 'model')} label={copy.moreSettings} />
      </SheetFrame>
    )
  }

  return (
    <ChoiceSheet
      description={copy.sheetModelDescription}
      moreHref={agentSettingsFullHref(owner, 'model')}
      onClose={onClose}
      onSelect={choose}
      options={options}
      title={copy.aiModel}
      value={`${currentProvider}\u0000${currentModel}`}
    />
  )
}

export function RoutinesSheet({ onClose, owner }: { onClose: () => void; owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const routines = useAgentRoutineList(owner)
  const links = useRoutinesPageLinks(owner)
  const schedule = useScheduleWords()
  const jobs = [...(routines.data ?? [])].sort((a, b) => routineTitle(a).localeCompare(routineTitle(b)))

  return (
    <SheetFrame description={copy.routinesSheetDescription} onClose={onClose} title={copy.routines}>
      <div className="agent-routine-notice">
        <span aria-hidden className="agent-routine-notice-icon">
          <Codicon name="edit" />
        </span>
        <p>{copy.routinesNotice}</p>
        <button className="agent-sheet-link" onClick={() => navigate(CRON_ROUTE)} type="button">
          {copy.goToRoutines}
        </button>
      </div>
      {routines.isPending ? (
        <SheetSkeletonRows />
      ) : (
        <div className="agent-sheet-card">
          {routines.isError && (
            <div className="agent-sheet-empty" role="alert">
              <p>{copy.loadFailed}</p>
              <Button onClick={() => void routines.refetch()} size="sm" variant="secondary">
                {copy.retry}
              </Button>
            </div>
          )}
          {!routines.isError && !jobs.length && <p className="agent-sheet-empty">{copy.noRoutines}</p>}
          {jobs.map(job => (
            <RoutineSheetRow job={job} key={job.id} onOpen={() => links.open(job)} schedule={schedule(job)} />
          ))}
        </div>
      )}
    </SheetFrame>
  )
}

function RoutineSheetRow({ job, onOpen, schedule }: { job: CronJob; onOpen: () => void; schedule: string }) {
  const copy = useAgentOverviewCopy()
  const failed = routineIssue(job) !== null

  return (
    <button className="agent-routine-row" onClick={onOpen} type="button">
      <span className="agent-choice-text">
        <span className="agent-choice-title">{routineTitle(job)}</span>
        <span className="agent-choice-description">{schedule}</span>
      </span>
      {failed ? <StatusChip status="failed" /> : null}
      <span className="agent-routine-view">{copy.viewDetails}</span>
    </button>
  )
}

function prettify(value: string) {
  return value
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map(part => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

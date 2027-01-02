import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import {
  memo,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
  useCallback,
  useDeferredValue,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState
} from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { getGlobalModelOptions } from '@/hermes'
import { useI18n } from '@/i18n'
import { catalogProviderMatches } from '@/lib/model-options'
import { PORTAL_AGENT_MASKS } from '@/lib/portal-profile-color'
import { useRootAttribute } from '@/lib/root-attribute'
import { asText } from '@/lib/text'
import { followNewMainModel, setMainModelAssignment } from '@/store/model-assignment'
import { $portalAgentAvatars, resolvePortalAgentAvatar } from '@/store/portal-agent-avatar'
import { persistPortalAgentAppearance } from '@/store/portal-agent-avatar-sync'
import { $profileColors, profileLabel } from '@/store/profile'
import type { ProfileInfo } from '@/types/hermes'

import { enumOptionsFor } from '../settings/helpers'

import { useAgentDialogs } from './agent-dialogs'
import { agentPageHref } from './agent-page-route'
import type { AgentRouteOwner } from './data'
import { useAgentOverviewCopy } from './overview-copy'
import { PortalAvatarRow } from './settings-general'
import { agentSettingsFullHref, agentSettingsSubpageHref } from './settings-routes'
import { useConfigFieldSave } from './use-config-field-save'

interface SheetFrameProps {
  children: ReactNode
  description: string
  headerExtra?: ReactNode
  initialFocusRef?: RefObject<HTMLElement | null>
  onClose: () => void
  /** Return true when Escape was consumed (e.g. clearing an active search query) so the sheet stays open. */
  onEscapeConsume?: () => boolean
  title: string
}

/** The shared 640px slide-over: it covers the Overview, a close button sits top-right, and its
 *  blocks follow the same 524px column inside the panel. */
function SheetFrame({
  children,
  description,
  headerExtra,
  initialFocusRef,
  onClose,
  onEscapeConsume,
  title
}: SheetFrameProps) {
  const { t } = useI18n()
  useRootAttribute('data-agent-sheet', true)

  return (
    <Sheet onOpenChange={open => !open && onClose()} open>
      <SheetContent
        className="agent-sheet"
        data-page-surface=""
        onEscapeKeyDown={
          onEscapeConsume
            ? event => {
                if (onEscapeConsume()) {
                  event.preventDefault()
                }
              }
            : undefined
        }
        onOpenAutoFocus={
          initialFocusRef
            ? event => {
                if (initialFocusRef.current) {
                  event.preventDefault()
                  initialFocusRef.current.focus()
                }
              }
            : undefined
        }
        showCloseButton={false}
      >
        <div className="agent-sheet-toprow">
          <SheetCloseButton
            aria-label={t.common.close}
            asDialogClose
            className="agent-sheet-close"
            srLabel={t.common.close}
          />
        </div>
        <header className="agent-sheet-header" data-has-extra={headerExtra ? '' : undefined}>
          <SheetTitle className="agent-sheet-title">{title}</SheetTitle>
          <p className="agent-sheet-description">{description}</p>
        </header>
        {headerExtra}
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
  emptySearchLabel?: string
  extraLinks?: readonly { href: string; label: string }[]
  moreHref?: string
  onClose: () => void
  onSelect: (value: string) => Promise<unknown>
  options: readonly ChoiceOption[]
  searchPlaceholder?: string
  title: string
  value: string
}

interface ChoiceOptionRowProps {
  name: string
  onChoose: (value: string) => void
  option: ChoiceOption
  selected: boolean
}

const ChoiceOptionRow = memo(function ChoiceOptionRow({ name, onChoose, option, selected }: ChoiceOptionRowProps) {
  return (
    <label className="agent-choice-option" data-selected={selected ? '' : undefined}>
      <input
        checked={selected}
        className="sr-only"
        name={name}
        onChange={() => onChoose(option.value)}
        type="radio"
        value={option.value}
      />
      <span className="agent-choice-text">
        <span className="agent-choice-title">{option.label}</span>
        {option.description && <span className="agent-choice-description">{option.description}</span>}
      </span>
      <span aria-hidden className="agent-choice-radio">
        {selected && <Codicon name="check" />}
      </span>
    </label>
  )
})

/** One option per row; picking one saves at once, and a failed write puts the previous choice back
 *  while the failure banner offers a retry. A sheet that stands in for a fuller page links to it. */
export function ChoiceSheet({
  description,
  emptySearchLabel,
  extraLinks,
  moreHref,
  onClose,
  onSelect,
  options,
  searchPlaceholder,
  title,
  value
}: ChoiceSheetProps) {
  const copy = useAgentOverviewCopy()
  const name = useId()
  const searchInputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLFieldSetElement>(null)
  const [query, setQuery] = useState('')
  const deferredQuery = useDeferredValue(query)
  const [selected, setSelected] = useState(value)
  const [pending, setPending] = useState<null | typeof selected>(null)
  const [error, setError] = useState(false)
  const [saving, setSaving] = useState(false)
  useEffect(() => {
    if (!saving) {
      setSelected(value)
    }
  }, [saving, value])

  const chooseStateRef = useRef({ onSelect, saving, selected })
  chooseStateRef.current = { onSelect, saving, selected }

  const choose = useCallback(async (next: string) => {
    const state = chooseStateRef.current

    if (state.saving || next === state.selected) {
      return
    }

    const previous = state.selected
    setSelected(next)
    setSaving(true)
    setError(false)
    setPending(null)

    try {
      await state.onSelect(next)
    } catch {
      setSelected(previous)
      setPending(next)
      setError(true)
    } finally {
      setSaving(false)
    }
  }, [])

  const handleChoose = useCallback(
    (next: string) => {
      void choose(next)
    },
    [choose]
  )

  const indexedOptions = useMemo(
    () =>
      searchPlaceholder
        ? options.map(option => ({
            option,
            searchText: `${option.label} ${option.description ?? ''}`.toLowerCase()
          }))
        : null,
    [options, searchPlaceholder]
  )

  const visibleOptions = useMemo(() => {
    if (!indexedOptions) {
      return options
    }

    const trimmed = deferredQuery.trim().toLowerCase()

    if (!trimmed) {
      return options
    }

    const tokens = trimmed.split(/\s+/)

    return indexedOptions.filter(entry => tokens.every(token => entry.searchText.includes(token))).map(entry => entry.option)
  }, [deferredQuery, indexedOptions, options])

  const handleSearchKeyDown = useCallback((event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown') {
      const firstRadio = listRef.current?.querySelector<HTMLInputElement>('input[type="radio"]:not(:disabled)')

      if (firstRadio) {
        event.preventDefault()
        firstRadio.focus()
      }
    }
  }, [])

  const consumeEscape = useCallback(() => {
    if (!query) {
      return false
    }

    setQuery('')
    searchInputRef.current?.focus()

    return true
  }, [query])

  const searchBar = searchPlaceholder ? (
    <div className="agent-sheet-search">
      <SearchField
        inputRef={searchInputRef}
        onChange={setQuery}
        onKeyDown={handleSearchKeyDown}
        placeholder={searchPlaceholder}
        value={query}
        variant="box"
      />
    </div>
  ) : undefined

  return (
    <SheetFrame
      description={description}
      headerExtra={searchBar}
      initialFocusRef={searchPlaceholder ? searchInputRef : undefined}
      onClose={onClose}
      onEscapeConsume={searchPlaceholder ? consumeEscape : undefined}
      title={title}
    >
      {error && (
        <SheetError
          message={copy.sheetCouldNotSave}
          onRetry={() => pending !== null && void choose(pending)}
          retryLabel={copy.tryAgain}
        />
      )}
      <fieldset className="agent-sheet-card" disabled={saving} ref={listRef} role="radiogroup">
        {visibleOptions.length > 0 ? (
          visibleOptions.map(option => (
            <ChoiceOptionRow
              key={option.value}
              name={name}
              onChoose={handleChoose}
              option={option}
              selected={selected === option.value}
            />
          ))
        ) : (
          <p className="agent-sheet-search-empty" role="status">
            {emptySearchLabel ?? copy.noItems}
          </p>
        )}
      </fieldset>
      {extraLinks?.map(link => (
        <SheetMoreLink href={link.href} key={link.href} label={link.label} />
      ))}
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
  const { t } = useI18n()
  const copy = useAgentOverviewCopy()
  const { config } = useConfigFieldSave(owner)
  const modelSubpageLinks = [
    { href: agentSettingsSubpageHref(owner, 'model', 'delegation'), label: t.settings.subpages.advancedDelegation },
    { href: agentSettingsSubpageHref(owner, 'model', 'auxiliary'), label: t.settings.subpages.modelAuxiliary }
  ]
  const models = useQuery({
    queryKey: ['agent-model-options', owner.connectionId, owner.profile],
    queryFn: () => getGlobalModelOptions({}, owner)
  })
  // /api/config flattens `model` to its name, so the saved provider comes from the options payload.
  const providers = models.data?.providers
  const currentModel = models.data?.model ?? ''
  const currentSlug =
    providers?.find(provider => catalogProviderMatches(provider, models.data?.provider ?? ''))?.slug ?? ''
  const options = useMemo(
    () =>
      providers?.flatMap(provider =>
        (provider.models ?? []).map(model => ({
          description: provider.name,
          label: model,
          value: `${provider.slug}\u0000${model}`
        }))
      ) ?? [],
    [providers]
  )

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
    await Promise.all([config.refetch(), models.refetch()])

    if (onMainModelChanged) {
      onMainModelChanged(provider, model)
    } else {
      followNewMainModel(owner, provider, model)
    }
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
      emptySearchLabel={t.modelPicker.noModels}
      extraLinks={modelSubpageLinks}
      moreHref={agentSettingsFullHref(owner, 'model')}
      onClose={onClose}
      onSelect={choose}
      options={options}
      searchPlaceholder={t.modelPicker.search}
      title={copy.aiModel}
      value={`${currentSlug}\u0000${currentModel}`}
    />
  )
}

function prettify(value: string) {
  return value
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map(part => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { getGlobalModelOptions, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { ChevronDown, ChevronUp, Plus, X } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $customModels, withCustomModels } from '@/store/custom-models'

import { CONTROL_TEXT } from './constants'
import { ModelSelect } from './model-select'
import { useSettingsRequestScope } from './profile-scope'
import { endpointKey, providerSelectOptions, resolveCatalogProvider } from './provider-identity'
import { SettingsAddRow, SettingsCard, SettingsEmptyRow } from './settings-card'
import { useRefreshModels } from './use-refresh-models'

// An entry is `{provider, model}` plus whatever routing the user hand-wrote
// (`base_url`, `api_key`, `key_env`, `api_mode`, ...). Preserve that routing
// when the provider stays the same, including ordinary edits to local-gateway
// chains (#89184). An explicit provider switch starts a different route.
interface FallbackEntry extends Record<string, unknown> {
  provider: string
  model: string
}

// `owner` is the provider the entry's hidden settings were written for. It stays behind while
// another provider is picked without a model yet, so undoing that pick keeps the settings. It
// is editor state only and is never emitted.
interface FallbackRow {
  entry: FallbackEntry
  id: number
  owner: string
}

// Normalize the raw config value (`fallback_providers`: a list of
// `{provider, model, ...}` dicts) into editor rows. Defensive against legacy
// string entries ("provider/model") so the editor never crashes on odd data.
function normalizeEntries(value: unknown): FallbackEntry[] {
  if (!Array.isArray(value)) {
    return []
  }

  return value.map(item => {
    if (item && typeof item === 'object') {
      const record = item as Record<string, unknown>

      return { ...record, provider: String(record.provider ?? ''), model: String(record.model ?? '') }
    }

    if (typeof item === 'string') {
      const slash = item.indexOf('/')

      return slash > 0
        ? { provider: item.slice(0, slash), model: item.slice(slash + 1) }
        : { provider: '', model: item }
    }

    return { provider: '', model: '' }
  })
}

// A model of only spaces is missing: the runtime drops it.
function hasModel(entry: FallbackEntry): boolean {
  return entry.model.trim() !== ''
}

function completeEntries(rows: FallbackEntry[]): FallbackEntry[] {
  return rows.filter(entry => entry.provider && hasModel(entry))
}

/** The complete `{provider, model}` pairs of a stored chain, extra keys included. */
export function fallbackChain(value: unknown): FallbackEntry[] {
  return completeEntries(normalizeEntries(value))
}

function entriesEqual(a: FallbackEntry[], b: FallbackEntry[]): boolean {
  return a.length === b.length && a.every((entry, index) => JSON.stringify(entry) === JSON.stringify(b[index]))
}

function rowBaseUrl(entry: FallbackEntry): string | undefined {
  return typeof entry.base_url === 'string' ? entry.base_url : undefined
}

const ROW_LAYOUT = {
  card: {
    row: 'fallback-models-row flex items-center gap-2',
    provider: 'fallback-models-select min-w-24 flex-1 [&_[data-slot=select-value]]:truncate',
    model: 'fallback-models-select min-w-0 grow-0 basis-44 [&_[data-slot=select-value]]:truncate'
  },
  dialog: {
    row: 'fallback-models-row grid min-w-0 grid-cols-[auto_auto_minmax(0,1fr)_minmax(0,1fr)_auto] items-center gap-2',
    provider: 'min-w-0 [&_[data-slot=select-value]]:truncate',
    model: 'min-w-0 [&_[data-slot=select-value]]:truncate'
  },
  inline: {
    row: 'fallback-models-row flex flex-wrap items-center gap-2',
    provider: 'min-w-36',
    model: 'min-w-52 flex-1'
  }
} as const

/**
 * Structured editor for the top-level `fallback_providers` config list — a
 * chain of `{provider, model}` pairs tried in order when the default model
 * fails. Replaces the generic comma-string `list` input, which stringified the
 * objects to "[object Object], [object Object]".
 *
 * Mirrors the Auxiliary Models picker in `model-settings.tsx`: provider + model
 * selects sourced from `getGlobalModelOptions()`. Half-filled rows are kept in
 * local state and only complete pairs are emitted upward, so the config
 * autosave never persists a partial `{provider, model: ''}`.
 */
export function FallbackModelsField({
  value,
  onChange,
  onIncompleteChange,
  scope: requestedScope,
  bleed = true,
  variant = 'inline'
}: {
  value: unknown
  onChange: (next: FallbackEntry[]) => void
  /** After each edit: whether a row has only one of provider and model (`onChange` leaves it out). */
  onIncompleteChange?: (incomplete: boolean) => void
  /** Whose provider list to offer; an embedded agent page's owner wins. */
  scope?: ProfileScope
  /** False where the card sits in a dialog and must not bleed past the text edge. */
  bleed?: boolean
  /** `card`: the agent Model page's numbered list card ending in "+ Add fallback" (895:10560).
   *  `dialog`: bordered form controls aligned in equal columns without a nested page card. */
  variant?: 'card' | 'dialog' | 'inline'
}) {
  const { t } = useI18n()
  const m = t.settings.model
  const scope = useSettingsRequestScope(undefined) ?? requestedScope

  const queryKey = scope ? ['model-options', 'global', profileScopeKey(scope)] : ['model-options', 'global']
  const modelOptions = useQuery({ queryKey, queryFn: () => getGlobalModelOptions(undefined, scope) })
  const queryClient = useQueryClient()
  const refreshModels = useRefreshModels(scope, options => queryClient.setQueryData(queryKey, options), {
    ownKey: queryKey
  })

  const customModels = useStore($customModels)

  const providers = withCustomModels(
    (modelOptions.data?.providers ?? []).filter(provider => provider.slug),
    customModels
  )

  const nextRowIdRef = useRef(0)
  const wrapRows = (entries: FallbackEntry[]) =>
    entries.map(entry => {
      nextRowIdRef.current += 1

      return { entry, id: nextRowIdRef.current, owner: entry.provider }
    })

  const [rows, setRows] = useState<FallbackRow[]>(() => wrapRows(normalizeEntries(value)))
  const stepRefs = useRef<Record<string, HTMLButtonElement | null>>({})
  // Last complete chain we emitted (or seeded). Autosave echoes the same
  // filtered list back through `value`; ignore that echo so draft rows stay.
  const lastEmittedRef = useRef(normalizeEntries(value))

  // Resync on real external changes (profile switch / config reload). Skip
  // when `value` is just our own commit echoing through the parent.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const persisted = normalizeEntries(value)

    if (entriesEqual(persisted, lastEmittedRef.current)) {
      return
    }

    lastEmittedRef.current = persisted
    setRows(wrapRows(persisted))
  }, [value])

  const commit = (next: FallbackRow[]) => {
    const complete = completeEntries(next.map(item => item.entry))

    setRows(next)
    lastEmittedRef.current = complete
    onChange(complete)
    onIncompleteChange?.(next.some(({ entry }) => Boolean(entry.provider) !== hasModel(entry)))
  }

  const updateRow = (index: number, patch: Partial<FallbackEntry>) =>
    commit(
      rows.map((item, i) => {
        if (i !== index) {
          return item
        }

        const entry: FallbackEntry = { ...item.entry, ...patch }

        const previous = item.owner
        const lowered = previous.toLowerCase()

        // Resolve the saved name with exact/case-insensitive IDs ahead of aliases and display names,
        // using the row's base_url to disambiguate duplicate names.
        const baseUrl = rowBaseUrl(item.entry)
        const current = resolveCatalogProvider(providers, previous, baseUrl)

        // Bare `custom`, and a name the catalog does not list, are identified by the endpoint on
        // the row: the provider that serves that endpoint is the one the row already calls. Two
        // providers on one endpoint differ by key or protocol, so the endpoint then names neither.
        const endpoint = endpointKey(baseUrl)
        const serving = endpoint ? providers.filter(provider => endpointKey(provider.api_url) === endpoint) : []

        const servesEndpoint =
          (!current || lowered === 'custom') && serving.length === 1 && serving[0].slug === entry.provider

        const sameProvider = entry.provider === previous || current?.slug === entry.provider || servesEndpoint

        // Restore the saved spelling before typing starts: changing it mid-edit closes ModelSelect.
        if (previous && sameProvider && (entry._fallback_key_id || entry.api_key)) {
          entry.provider = previous
        }

        // Keep the original endpoint until the new provider and model are both chosen.
        if (!entry.provider || !hasModel(entry)) {
          return { ...item, entry }
        }

        if (previous && !sameProvider) {
          // These overrides belong to the outgoing endpoint, not the new provider. A row that had
          // no provider yet has no endpoint to leave, so completing it keeps what was written.
          for (const key of [
            'base_url',
            'api_key',
            '_fallback_key_id',
            'api',
            'key_env',
            'api_key_env',
            'api_mode',
            'transport',
            'reasoning_echo'
          ]) {
            delete entry[key]
          }
        }

        return { ...item, entry, owner: entry.provider }
      })
    )

  const moveRow = (index: number, delta: -1 | 1) => {
    const target = index + delta

    if (target < 0 || target >= rows.length) {
      return
    }

    const next = [...rows]
    const [moved] = next.splice(index, 1)
    next.splice(target, 0, moved)
    commit(next)

    const hitBoundary = (delta === -1 && target === 0) || (delta === 1 && target === next.length - 1)
    const focusDir = hitBoundary ? (delta === -1 ? 'down' : 'up') : delta === -1 ? 'up' : 'down'
    requestAnimationFrame(() => stepRefs.current[`${moved.id}:${focusDir}`]?.focus())
  }

  const renderRow = (item: FallbackRow, index: number) => {
    const { entry, id } = item
    const providerRow = resolveCatalogProvider(providers, entry.provider, rowBaseUrl(entry))
    const isCard = variant === 'card'
    const layout = ROW_LAYOUT[variant]

    return (
      <div className={layout.row} key={id}>
        <div className="fallback-models-stepper" data-slot="fallback-reorder">
          <button
            aria-label={`Move fallback ${index + 1} up`}
            className="fallback-models-step"
            disabled={index === 0}
            onClick={() => moveRow(index, -1)}
            ref={node => {
              stepRefs.current[`${id}:up`] = node
            }}
            type="button"
          >
            <ChevronUp aria-hidden className="size-3" />
          </button>
          <button
            aria-label={`Move fallback ${index + 1} down`}
            className="fallback-models-step"
            disabled={index === rows.length - 1}
            onClick={() => moveRow(index, 1)}
            ref={node => {
              stepRefs.current[`${id}:down`] = node
            }}
            type="button"
          >
            <ChevronDown aria-hidden className="size-3" />
          </button>
        </div>
        <span className="fallback-models-rank w-4 shrink-0 text-center font-mono text-xs text-muted-foreground">
          {index + 1}
        </span>
        <Select onValueChange={provider => updateRow(index, { provider, model: '' })} value={entry.provider}>
          <SelectTrigger
            aria-label={`Fallback ${index + 1} ${m.provider}`}
            className={cn(layout.provider, CONTROL_TEXT)}
          >
            <SelectValue placeholder={m.provider} />
          </SelectTrigger>
          <SelectContent>
            {(modelOptions.isPending ? providers : providerSelectOptions(providers, entry.provider, providerRow)).map(
              provider => (
                <SelectItem key={provider.slug} value={provider.slug}>
                  {provider.name}
                </SelectItem>
              )
            )}
          </SelectContent>
        </Select>
        {isCard ? (
          <span aria-hidden className="fallback-models-slash">
            /
          </span>
        ) : null}
        <ModelSelect
          aria-label={`Fallback ${index + 1} ${m.model}`}
          className={layout.model}
          models={providerRow?.models ?? []}
          onRefresh={refreshModels}
          onValueChange={model => updateRow(index, { model })}
          provider={providerRow}
          providerSlug={entry.provider}
          resolvedSlug={providerRow?.slug}
          value={entry.model}
        />
        <Button
          aria-label={t.common.remove}
          className="fallback-models-remove shrink-0"
          onClick={() => commit(rows.filter((_, i) => i !== index))}
          size="icon-xs"
          type="button"
          variant="ghost"
        >
          <X className="size-3.5" />
        </Button>
      </div>
    )
  }

  const addRow = () => commit([...rows, ...wrapRows([{ provider: '', model: '' }])])
  if (variant === 'card') {
    return (
      <SettingsCard className="fallback-models-card" data-bleed={bleed ? undefined : 'false'}>
        {rows.length === 0 && <SettingsEmptyRow title={m.fallbackEmpty} />}
        {rows.map(renderRow)}
        <SettingsAddRow onClick={addRow}>{m.fallbackAdd}</SettingsAddRow>
      </SettingsCard>
    )
  }

  const isDialog = variant === 'dialog'

  return (
    <div className={cn('grid w-full min-w-0', isDialog ? 'gap-2' : 'gap-1.5')}>
      {rows.length === 0 && <p className="text-xs text-muted-foreground">{m.fallbackEmpty}</p>}
      {rows.map(renderRow)}
      <div>
        <Button onClick={addRow} size="sm" type="button" variant={isDialog ? 'outline' : 'textStrong'}>
          <Plus className="size-3.5" />
          {m.fallbackAdd}
        </Button>
      </div>
    </div>
  )
}

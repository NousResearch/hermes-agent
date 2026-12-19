import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Button } from '@/components/ui/button'
import { getMemoryStatus, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import type { MemoryLayersTranslations } from '@/i18n/types_memory_layers'
import { $memoryStatusRevision } from '@/store/memory-status'
import type { MemoryProviderStatus, MemoryStatusResponse } from '@/types/hermes'

import { useOnProfileSwitch } from '../../hooks/use-on-profile-switch'
import { isExternalMemoryProvider } from '../helpers'
import { ListRow, Pill } from '../primitives'
import { useSettingsRequestScope } from '../profile-scope'
import { SettingsCard } from '../settings-card'

import { RememberedDetails } from './remembered-details'

const STATUS_TONE: Record<MemoryProviderStatus, 'destructive' | 'success' | 'warn'> = {
  missing: 'destructive',
  needs_config: 'warn',
  ready: 'success',
  unavailable: 'destructive'
}

interface ProviderRow {
  name: string
  status?: MemoryProviderStatus
}

/** Whether MEMORY.md / USER.md enter sessions (`memory.memory_enabled` /
 *  `memory.user_profile_enabled`); omitted where the config isn't loaded. */
export interface BuiltinToggles {
  memory: boolean
  user: boolean
}

function providerRow(status: MemoryStatusResponse | null, name: unknown): null | ProviderRow {
  if (!isExternalMemoryProvider(name)) {
    return null
  }

  const trimmed = name.trim()

  return { name: trimmed, status: status?.providers.find(row => row.name === trimmed)?.status }
}

/** `active` is what GET /api/memory reports (the saved provider); `selected`
 *  is the Settings draft, set only while it differs from `active` or the
 *  status is unknown. Built-in aliases (`''`, `builtin`, `default`, ...) read
 *  as no external provider. */
export function memoryProviderRows(
  status: MemoryStatusResponse | null,
  provider?: string
): { active: null | ProviderRow; selected?: null | ProviderRow } {
  const active = status ? providerRow(status, status.active) : null

  if (provider === undefined) {
    return { active }
  }

  const selected = providerRow(status, provider)

  return status && selected?.name === active?.name ? { active } : { active, selected }
}

function ProviderName({ m, row }: { m: MemoryLayersTranslations; row: null | ProviderRow }) {
  if (!row) {
    return (
      <span className="text-[length:var(--conversation-text-font-size)] text-(--ui-text-secondary)">
        {m.noProvider}
      </span>
    )
  }

  return (
    <span className="flex min-w-0 items-center gap-2">
      <span className="truncate font-mono text-[length:var(--conversation-text-font-size)]">{row.name}</span>
      {row.status ? <Pill tone={STATUS_TONE[row.status]}>{m.status[row.status]}</Pill> : null}
    </span>
  )
}

// Recall is claimed only for a saved provider the status calls ready.
function activeDescription(m: MemoryLayersTranslations, row: null | ProviderRow): string {
  if (!row) {
    return m.noProviderDesc
  }

  if (!row.status) {
    return m.providerUnknownDesc(row.name)
  }

  return row.status === 'ready' ? m.providerDesc(row.name) : m.providerNotReadyDesc(row.name)
}

function builtinPill(m: MemoryLayersTranslations, builtin?: BuiltinToggles) {
  if (!builtin) {
    return <Pill tone="success">{m.onByDefault}</Pill>
  }

  if (builtin.memory && builtin.user) {
    return <Pill tone="success">{m.on}</Pill>
  }

  if (!builtin.memory && !builtin.user) {
    return <Pill>{m.off}</Pill>
  }

  return <Pill tone="warn">{m.onlyFile(builtin.memory ? 'MEMORY.md' : 'USER.md')}</Pill>
}

interface MemoryLayersSummaryProps {
  builtin?: BuiltinToggles
  /** Settings' remembered-details shortcut; Command Center's summary omits it. */
  details?: ReactNode
  onRetry?: () => void
  provider?: string
  status: MemoryStatusResponse | null
  statusFailed?: boolean
}

/** Which memory provider is active (and, in Settings, which one is selected
 *  but not saved yet), plus the built-in MEMORY.md / USER.md layer that no
 *  provider replaces (#145175). */
export function MemoryLayersSummary({
  builtin,
  details,
  onRetry,
  provider,
  status,
  statusFailed
}: MemoryLayersSummaryProps) {
  const { t } = useI18n()
  const m = t.settings.memoryLayers
  const { active, selected } = memoryProviderRows(status, provider)

  return (
    <SettingsCard classicClassName="grid gap-1" data-testid="memory-layers">
      {selected !== undefined ? (
        <ListRow
          action={<ProviderName m={m} row={selected} />}
          description={status ? m.selectedDesc(active?.name ?? m.builtinMemory) : undefined}
          title={m.selectedProvider}
        />
      ) : null}
      {status ? (
        <ListRow
          action={<ProviderName m={m} row={active} />}
          description={activeDescription(m, active)}
          title={m.activeProvider}
        />
      ) : null}
      {statusFailed ? (
        <ListRow
          action={
            onRetry ? (
              <Button onClick={onRetry} size="xs" type="button" variant="textStrong">
                {m.retry}
              </Button>
            ) : null
          }
          description={m.statusUnavailableDesc}
          title={m.statusUnavailable}
        />
      ) : null}
      <ListRow action={builtinPill(m, builtin)} description={m.builtinDesc} title={m.builtinLayer} />
      {details}
    </SettingsCard>
  )
}

interface MemoryLayersPanelProps {
  builtin?: BuiltinToggles
  profile?: string
  provider: string
}

interface MemoryLayersSlotProps extends MemoryLayersPanelProps {
  sectionId: string
  subpage?: string
}

/** Settings > Memory & Context > Persistent memory (or the whole section). */
export function MemoryLayersSlot({ sectionId, subpage, ...panel }: MemoryLayersSlotProps) {
  if (sectionId !== 'memory' || (subpage !== undefined && subpage !== 'persistent')) {
    return null
  }

  return <MemoryLayersPanel {...panel} />
}

/** The (connection, profile) a request scope resolves to RIGHT NOW: an unpinned page follows the
 *  ambient request scope, which a machine or profile switch moves without any prop changing. The
 *  remembered-details shortcut is keyed and routed by this, so an entry opened (and its edit) stays
 *  on the backend it came from, and any switch remounts it. */
export function pinRequestScope(
  scope: ProfileScope,
  ambient: { connectionId: null | string; profile: null | string }
): Exclude<ProfileScope, null | string | undefined> {
  if (scope && typeof scope === 'object') {
    return scope.connectionId ? scope : { ...scope, connectionId: ambient.connectionId }
  }

  return { connectionId: ambient.connectionId, profile: scope === undefined ? ambient.profile : scope }
}

/** `provider` is the page's live `memory.provider` draft; the active provider
 *  and readiness come from GET /api/memory, refetched whenever
 *  `$memoryStatusRevision` moves (config autosave, provider setup, OAuth). */
export function MemoryLayersPanel({ builtin, profile: requestedProfile, provider }: MemoryLayersPanelProps) {
  const profile = useSettingsRequestScope(requestedProfile)
  const revision = useStore($memoryStatusRevision)
  const ambient = useStore($apiRequestScope)
  const pinned = pinRequestScope(profile, ambient)
  const [status, setStatus] = useState<MemoryStatusResponse | null>(null)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  // An unpinned page follows the active profile, which can switch under it without the prop moving.
  const [switches, setSwitches] = useState(0)

  useOnProfileSwitch(() => setSwitches(n => n + 1))

  useEffect(() => {
    let cancelled = false

    getMemoryStatus(profile)
      .then(next => {
        if (!cancelled) {
          setStatus(next)
          setFailed(false)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatus(null)
          setFailed(true)
        }
      })

    return () => {
      cancelled = true
    }
  }, [attempt, profile, revision])

  return (
    <MemoryLayersSummary
      builtin={builtin}
      // Keyed by the pinned (connection, profile): a profile or machine switch remounts the
      // shortcut, clearing its search, filter, open entry and edit draft, and the unmounted copy
      // drops the old scope's late responses.
      details={<RememberedDetails key={`${profileScopeKey(pinned)}#${switches}`} profile={pinned} />}
      onRetry={() => setAttempt(n => n + 1)}
      provider={provider}
      status={status}
      statusFailed={failed}
    />
  )
}

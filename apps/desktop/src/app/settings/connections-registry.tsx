import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { useRemoteSetup } from '@/components/remote-setup/use-remote-setup'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Input } from '@/components/ui/input'
import { Loader } from '@/components/ui/loader'
import type {
  DesktopConnectionKind,
  DesktopConnectionsRegistry,
  DesktopRegistryConnection,
  DesktopRegistryConnectionInput
} from '@/global'
import { type Translations, useI18n } from '@/i18n'
import {
  CONNECTION_SEARCH_THRESHOLD,
  connectionMatchesQuery,
  sortConnectionsForDisplay
} from '@/lib/connection-display'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import { Globe, Loader2, Plus, RefreshCw, SearchIcon } from '@/lib/icons'
import { confirm } from '@/store/confirm'
import { $activeConnectionId, setConnectionsRegistry } from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $localDeviceOnDemand, setLocalDeviceOnDemand } from '@/store/local-device-on-demand'
import { notify, notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import { cloudMachineLink } from '../../../electron/cloud-machines-types'
import { connectionTargetKey } from '../../../electron/connection-target'

import { useCloudRegistryWiring } from './cloud-machines-panel'
import { ConnectionEditorFields } from './connection-editor'
import { type ConnectionKindMeta, ConnectionRow, ConnectionsEmpty } from './connection-row'
import { disconnectSavedConnection } from './disconnect-connection'
import { SettingsPageHeaderActions } from './page-header-slot'
import { SectionHeading, SettingsBreadcrumbContext, ToggleRow } from './primitives'
import { SettingsAddRow, SettingsCard, SettingsDisclosure, SettingsGroup } from './settings-card'
import { useSettingsPagesCopy } from './settings-pages-copy'

export interface EditorState {
  // null id → creating a new connection.
  id: null | string
  kind: DesktopConnectionKind
  label: string
  host: string
  keyPath: string
  remoteHermesPath: string
  // ssh remote profile, hydrated on edit so the duplicate key matches the
  // main-process one (user@host:port + profile); the editor doesn't expose it.
  remoteProfile: string
  // Extra gateway headers (access proxies such as Cloudflare Access).
  // `value: ''` on a row that came from storage means "keep the saved
  // secret" (sent as null); a typed value replaces it; a removed row clears
  // it. `stored` marks rows hydrated from headerNames so the placeholder can
  // say "saved" instead of demanding a value.
  headers: { name: string; stored: boolean; value: string }[]
}

function editorFromConnection(conn: DesktopRegistryConnection): EditorState {
  return {
    id: conn.id,
    kind: conn.kind,
    label: conn.label,
    // Reconstruct the composite the single ssh host field displays. The save
    // payload sends ONLY this string (never separate user/port), because
    // normalizeSshConfig gives explicit user/port fields precedence over the
    // parsed host string — sending stored user/port alongside a retyped host
    // would silently resurrect the old values.
    host: conn.host ? `${conn.user ? `${conn.user}@` : ''}${conn.host}${conn.port ? `:${conn.port}` : ''}` : '',
    keyPath: conn.keyPath || '',
    remoteHermesPath: conn.remoteHermesPath || '',
    remoteProfile: conn.remoteProfile || '',
    headers: (conn.headerNames || []).map(name => ({ name, stored: true, value: '' }))
  }
}

function emptyEditor(kind: DesktopConnectionKind): EditorState {
  return {
    id: null,
    kind,
    label: '',
    host: '',
    keyPath: '',
    remoteHermesPath: '',
    remoteProfile: '',
    headers: []
  }
}

/** Dedupe key for a remote/cloud gateway URL: trim, drop trailing slashes, lowercase. */
export function normalizeGatewayUrl(url: string): string {
  return url.trim().replace(/\/+$/, '').toLowerCase()
}

/**
 * Dedupe key for the composite ssh host string the editor shows
 * (`user@host:port`, user/port optional): normalized to `user@host:port` with
 * the default port made explicit so `box` and `box:22` collide.
 */
export function sshCompositeKey(composite: string): string {
  const raw = composite.trim().toLowerCase()

  if (!raw) {
    return ''
  }

  const at = raw.lastIndexOf('@')
  const user = at > 0 ? raw.slice(0, at) : ''
  const rest = at >= 0 ? raw.slice(at + 1) : raw
  const portMatch = rest.match(/^(.*?):(\d+)$/)
  const host = portMatch ? portMatch[1] : rest
  const port = portMatch ? portMatch[2] : '22'

  if (!host) {
    return ''
  }

  return `${user}@${host}:${port}`
}

/**
 * The renderer-side duplicate rule, mirrored by the main process
 * (normalizeConnectionInput enforces the same keys in the save path):
 *  - at most ONE local entry, ever;
 *  - remote/cloud entries are duplicates when their normalized URLs match;
 *  - ssh entries are duplicates on user@host:port + remote profile.
 * Returns the existing entry the candidate collides with, or null.
 */
export function findDuplicateConnection(
  editor: Pick<EditorState, 'host' | 'id' | 'kind' | 'remoteProfile'> & { url: string },
  connections: DesktopRegistryConnection[]
): DesktopRegistryConnection | null {
  if (editor.kind === 'local') {
    return connections.find(c => c.kind === 'local' && c.id !== editor.id) ?? null
  }

  if (editor.kind === 'remote' || editor.kind === 'cloud') {
    const key = normalizeGatewayUrl(editor.url)

    if (!key) {
      return null
    }

    return (
      connections.find(
        c =>
          (c.kind === 'remote' || c.kind === 'cloud') && c.id !== editor.id && normalizeGatewayUrl(c.url || '') === key
      ) ?? null
    )
  }

  const key = sshCompositeKey(editor.host)

  if (!key) {
    return null
  }

  const profile = editor.remoteProfile.trim()

  return (
    connections.find(
      c =>
        c.kind === 'ssh' &&
        c.id !== editor.id &&
        sshCompositeKey(`${c.user ? `${c.user}@` : ''}${c.host ?? ''}${c.port ? `:${c.port}` : ''}`) === key &&
        (c.remoteProfile || '').trim() === profile
    ) ?? null
  )
}

function scrollableAncestor(element: HTMLElement): HTMLElement | null {
  let parent = element.parentElement

  while (parent) {
    if (/(auto|scroll)/.test(window.getComputedStyle(parent).overflowY)) {
      return parent
    }

    parent = parent.parentElement
  }

  return null
}

/**
 * Another window, the other host (native Desktop or a Webapp tab: they share one list) or a
 * registry repair changed the list: show it without a spinner or closing an open editor.
 */
function useRegistryChanges(
  bridge: Window['hermesDesktop']['connections'],
  publish: (next: DesktopConnectionsRegistry) => void
): void {
  useEffect(
    () =>
      bridge?.onChanged?.(() => {
        void bridge
          .list()
          .then(publish)
          .catch(() => undefined)
      }),
    [bridge, publish]
  )
}

function duplicateMessage(
  kind: DesktopConnectionKind,
  label: string,
  s: Translations['settings']['connections']
): string {
  return kind === 'local' ? s.duplicateLocal : kind === 'ssh' ? s.duplicateSsh(label) : s.duplicateUrl(label)
}

/** The rows the search shows: only past the threshold does the query filter. */
function searchedConnections(
  sorted: DesktopRegistryConnection[],
  query: string,
  kindMeta: ConnectionKindMeta
): { displayedConnections: DesktopRegistryConnection[]; effectiveSearchQuery: string; showSearch: boolean } {
  const showSearch = sorted.length >= CONNECTION_SEARCH_THRESHOLD
  const effectiveSearchQuery = showSearch ? query : ''

  return {
    displayedConnections: sorted.filter(connection =>
      connectionMatchesQuery(connection, effectiveSearchQuery, [kindMeta[connection.kind].label])
    ),
    effectiveSearchQuery,
    showSearch
  }
}

/** A compose form (`compose` set) re-opens empty after every save or cancel. */
function useComposeEditor(
  compose: 'remote' | 'ssh' | undefined,
  editor: EditorState | null,
  open: (next: EditorState) => void
): void {
  useEffect(() => {
    if (compose && !editor) {
      open(emptyEditor(compose))
    }
  })
}

function ComposeCard({ dialogs, fields }: { dialogs: ReactNode; fields: ReactNode }) {
  return fields ? (
    <>
      <SettingsCard className="gateway-connection-editor">{fields}</SettingsCard>
      {dialogs}
    </>
  ) : null
}

/**
 * The connections registry section of Settings → Gateways: manage the named
 * agent sources (local runtime + any number of remote gateways / Hermes Cloud
 * machines / SSH hosts). Storage-level management — the active/primary
 * switchover UX is the connection-mode controls above this section.
 */
interface ConnectionsRegistrySectionProps {
  /** Page-owned rows the redesign files under Advanced, after the launch policy's own row. */
  advanced?: ReactNode
  /** How many settings `advanced` holds, for the disclosure's count badge. */
  advancedCount?: number
  /** Redesign-only: sections the page files under the saved-connections card, above Advanced
   *  (This computer, the Web access link), so Advanced stays the page's last section. */
  afterMachines?: ReactNode
  /** Only a new-connection form of this kind, kept open (the Webapp's Remote and SSH cards). */
  compose?: 'remote' | 'ssh'
}

export function ConnectionsRegistrySection({
  advanced,
  advancedCount = 0,
  afterMachines,
  compose
}: ConnectionsRegistrySectionProps = {}) {
  const hasBreadcrumb = useContext(SettingsBreadcrumbContext)
  const { t } = useI18n()
  const s = t.settings.connections
  const pages = useSettingsPagesCopy()
  const redesign = usePortalShell()
  const activeConnectionId = useStore($activeConnectionId)
  const [registry, setRegistry] = useState<DesktopConnectionsRegistry | null>(null)
  const [loading, setLoading] = useState(true)
  const [editor, setEditor] = useState<EditorState | null>(null)
  const [saving, setSaving] = useState(false)
  const [busyId, setBusyId] = useState<null | string>(null)
  const [testingId, setTestingId] = useState<null | string>(null)
  const [removeTarget, setRemoveTarget] = useState<DesktopRegistryConnection | null>(null)
  const [plainTextConfirm, setPlainTextConfirm] = useState(false)
  const [launchModeBusy, setLaunchModeBusy] = useState(false)
  const [updatingAll, setUpdatingAll] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const searchInputRef = useRef<HTMLInputElement>(null)
  const pendingSearchTopRef = useRef<null | number>(null)
  // Inline duplicate rejection from the save path (dedupe is also enforced in
  // the main process, so a crafted payload can't slip past the UI check).
  const [dupeError, setDupeError] = useState<null | string>(null)

  // The draft's auth mode lives inside the remote-setup state below; the
  // sign-in identity callback runs at login time (after that state exists),
  // so it reads the mode through this ref rather than the render-time closure.
  const remoteAuthModeRef = useRef<'oauth' | 'token'>('token')

  const remote = useRemoteSetup({
    host: 'registry',
    enabled: editor?.kind === 'remote' || editor?.kind === 'cloud',
    onNotice: notify,
    // The registry draft can sign in BEFORE it is saved: the login carries
    // the draft's identity so the main process settles the id the save will
    // reuse and writes the session into the jar the saved connection reads.
    // The kind/authMode gate in oauth-partition.ts decides WHICH jar that is:
    // a cookie-auth remote draft gets its own; cloud and token drafts share
    // the legacy jar, exactly what they resolve to after the save. Pin the
    // settled id into the draft so Save reuses it.
    oauthLoginIdentity: () => ({
      connectionId: editor?.id ?? null,
      label: editor?.label ?? '',
      kind: editor?.kind,
      authMode: editor?.kind === 'cloud' ? 'oauth' : remoteAuthModeRef.current
    }),
    onOAuthLoginSettled: settledId => {
      setEditor(prev => (prev && !prev.id ? { ...prev, id: settledId } : prev))
    }
  })

  remoteAuthModeRef.current = remote.credentials.authMode

  const bridge = window.hermesDesktop?.connections
  const cloud = useCloudRegistryWiring(editor, s.removeConfirmDesc, registry?.connections)
  const hasLocal = Boolean(registry?.connections.some(c => c.kind === 'local'))

  const publishRegistry = useCallback((next: DesktopConnectionsRegistry) => {
    setRegistry(next)
    setConnectionsRegistry(next)
  }, [])

  const load = useCallback(async () => {
    if (!bridge) {
      setLoading(false)

      return
    }

    setLoading(true)

    try {
      publishRegistry(await bridge.list())
    } catch (err) {
      notifyError(err, s.loadFailed)
    } finally {
      setLoading(false)
    }
  }, [bridge, publishRegistry, s.loadFailed])

  useEffect(() => {
    void load()
  }, [load])
  useRegistryChanges(bridge, publishRegistry)

  const openEditor = (next: EditorState | null, saved?: DesktopRegistryConnection): void => {
    setDupeError(null)
    remote.reset({
      url: saved?.url || '',
      authMode: next?.kind === 'cloud' ? 'oauth' : saved?.authMode || 'token',
      tokenSet: saved?.tokenSet ?? false,
      tokenPreview: saved?.tokenPreview ?? null
    })
    setEditor(next)
  }

  useComposeEditor(compose, editor, openEditor)

  const save = useCallback(
    async (allowPlainTextToken: boolean = false): Promise<void> => {
      if (!bridge || !editor) {
        return
      }

      // Duplicate prevention lives in the save path (not just a disabled
      // button): reject a candidate that collides with an existing entry with
      // an inline error before anything crosses the IPC boundary.
      const dupe = findDuplicateConnection({ ...editor, url: remote.credentials.url }, registry?.connections ?? [])

      if (dupe) {
        setDupeError(duplicateMessage(editor.kind, dupe.label, s))

        return
      }

      setDupeError(null)
      setSaving(true)

      try {
        const payload: DesktopRegistryConnectionInput = {
          kind: editor.kind,
          label: editor.label
        }

        if (editor.id) {
          payload.id = editor.id
        }

        if (editor.kind === 'remote' || editor.kind === 'cloud') {
          payload.url = remote.payload.remoteUrl
          payload.authMode = editor.kind === 'cloud' ? 'oauth' : remote.credentials.authMode

          if (editor.kind === 'remote' && remote.payload.remoteToken) {
            payload.token = remote.payload.remoteToken
          }

          if (allowPlainTextToken) {
            payload.allowPlainTextToken = true
          }

          // Authoritative header map: typed value → new secret; empty value on
          // a stored row → null (keep saved secret); a removed row is simply
          // absent, which clears it server-side.
          const headerEntries = editor.headers
            .map(row => ({ name: row.name.trim(), stored: row.stored, value: row.value.trim() }))
            .filter(row => row.name)

          if (headerEntries.length > 0 || editor.headers.length === 0) {
            payload.headers = Object.fromEntries(
              headerEntries.map(row => [row.name, row.value ? row.value : row.stored ? null : ''])
            )
          }
        } else if (editor.kind === 'ssh') {
          // The composite host string (user@host:port) is the single source
          // of truth — never send separate user/port (see editorFromConnection).
          payload.host = editor.host
          payload.keyPath = editor.keyPath || undefined
          payload.remoteHermesPath = editor.remoteHermesPath.trim()
        }

        const result = await bridge.save(payload)
        publishRegistry(result.registry)
        setEditor(null)
        setPlainTextConfirm(false)
      } catch (err) {
        // Keyring-less machine and the user hasn't consented to plain-text
        // storage yet: raise the same opt-in dialog the connection-mode form
        // uses instead of dead-ending the save.
        if (
          !allowPlainTextToken &&
          registry?.secureTokenStorage === false &&
          editor.kind === 'remote' &&
          remote.credentials.authMode === 'token' &&
          remote.credentials.token.trim()
        ) {
          setPlainTextConfirm(true)

          return
        }

        notifyError(err, s.saveFailed)
      } finally {
        setSaving(false)
      }
    },
    [
      bridge,
      editor,
      remote.credentials,
      remote.payload,
      publishRegistry,
      registry?.connections,
      registry?.secureTokenStorage,
      s
    ]
  )

  const remove = useCallback(async () => {
    if (!bridge || !removeTarget) {
      return
    }

    const target = removeTarget
    setBusyId(target.id)

    try {
      await disconnectSavedConnection(target.id, {
        activeConnectionId,
        onRegistry: publishRegistry
      })

      if (cloud.origins.has(target.id) || target.kind === 'cloud') {
        void cloud.refreshSnapshot()
      }
    } catch (err) {
      notifyError(err, s.removeFailed)
    } finally {
      setBusyId(null)
      setRemoveTarget(null)
    }
  }, [activeConnectionId, bridge, cloud, publishRegistry, removeTarget, s.removeFailed])

  const makePrimary = useCallback(
    async (id: string) => {
      if (!bridge) {
        return
      }

      setBusyId(id)

      try {
        const result = await bridge.setPrimary(id)
        publishRegistry(result.registry)
      } catch (err) {
        notifyError(err, s.saveFailed)
      } finally {
        setBusyId(null)
      }
    },
    [bridge, publishRegistry, s.saveFailed]
  )

  const setLaunchMode = useCallback(
    async (mode: 'last-used' | 'primary') => {
      if (!bridge?.setLaunchMode) {
        return
      }

      setLaunchModeBusy(true)

      try {
        const result = await bridge.setLaunchMode(mode)
        publishRegistry(result.registry)
      } catch (err) {
        notifyError(err, s.saveFailed)
      } finally {
        setLaunchModeBusy(false)
      }
    },
    [bridge, publishRegistry, s.saveFailed]
  )

  const test = useCallback(
    async (conn: DesktopRegistryConnection) => {
      if (!bridge) {
        return
      }

      setTestingId(conn.id)

      try {
        const result = await bridge.test(conn.id)
        const reachable = result.ok === true || result.reachable === true

        if (reachable) {
          notify({ title: conn.label, message: s.testOk })
          // A successful Test may have warmed a cold OAuth session that the
          // roster missed; explicit recovery should bypass its cache window.
          void refreshFleetRoster({ force: true })
        } else {
          notifyError(new Error(result.error || conn.label), s.testFailed)
        }
      } catch (err) {
        notifyError(err, s.testFailed)
      } finally {
        setTestingId(null)
      }
    },
    [bridge, s.testFailed, s.testOk]
  )

  const kindMeta = useMemo<ConnectionKindMeta>(
    () => ({
      cloud: { desc: s.kindCloudDesc, label: s.kindCloud },
      local: { desc: s.kindLocalDesc, label: s.kindLocal },
      remote: { desc: s.kindRemoteDesc, label: s.kindRemote },
      ssh: { desc: s.kindSshDesc, label: s.kindSsh }
    }),
    [s]
  )

  // Fan out `hermes update` to every eligible source; per-connection results
  // land as individual toasts so one dead box doesn't hide the others. Every
  // listed machine updates and restarts, so ask first and name them; Hermes
  // Cloud updates its own agents and is skipped by the fan-out.
  const updateAll = useCallback(async () => {
    if (!bridge?.updateAll) {
      return
    }

    // The plan the dialog names is the plan Electron runs: each listed id rides with the endpoint it
    // led to when the dialog drew. A machine added meanwhile is not in the plan, and a listed id
    // pointed elsewhere meanwhile is refused, so nothing is updated without being named.
    const listed = registry?.connections ?? []
    // A Hermes Cloud machine (by its machine link: an adopted `remote` row too) is updated by the platform.
    const targets = listed.filter(connection => connection.kind !== 'cloud' && !cloudMachineLink(connection))

    const confirmed = await confirm({
      cancelLabel: t.common.cancel,
      confirmLabel: s.updateAll,
      description: s.updateAllConfirmDesc,
      destructive: true,
      // One row per kind, its machines one per line (the dialog keys rows by label).
      details: [...new Set(targets.map(connection => connection.kind))].map(kind => ({
        label: kindMeta[kind].label,
        value: targets
          .filter(connection => connection.kind === kind)
          .map(connection => connection.label)
          .join('\n')
      })),
      title: s.updateAllConfirmTitle
    })

    if (!confirmed) {
      return
    }

    setUpdatingAll(true)

    try {
      const { results } = await bridge.updateAll({
        onlyTargets: listed.map(connection => ({ id: connection.id, target: connectionTargetKey(connection) }))
      })

      for (const row of results) {
        if (row.ok) {
          notify({ title: row.label, message: row.detail || s.updateAllDone })
        } else if (row.skipped && row.reason === 'cloud-managed') {
          notify({ title: row.label, message: s.updateSkippedCloud })
        } else if (row.skipped && row.reason === 'target-changed') {
          notify({ kind: 'warning', title: row.label, message: s.updateSkippedTargetChanged })
        } else if (
          row.skipped &&
          (row.reason === 'darwin-drain-unsupported' || row.reason === 'remote-gateway-attached') &&
          row.detail
        ) {
          // A deliberate per-row skip (a macOS SSH remote whose running serve
          // Desktop cannot safely stop, or a remote whose own gateway Desktop
          // attached to and never restarts) — informational, not a failure.
          notify({ title: row.label, message: row.detail })
        } else {
          notifyError(new Error(row.error || row.detail || row.reason || row.label), s.updateAllFailed)
        }
      }
    } catch (err) {
      notifyError(err, s.updateAllFailed)
    } finally {
      setUpdatingAll(false)
    }
  }, [bridge, kindMeta, registry?.connections, s, t.common.cancel])

  const sortedConnections = useMemo(
    () => sortConnectionsForDisplay(registry?.connections ?? []),
    [registry?.connections]
  )

  const { displayedConnections, effectiveSearchQuery, showSearch } = searchedConnections(
    sortedConnections,
    searchQuery,
    kindMeta
  )

  useLayoutEffect(() => {
    const previousTop = pendingSearchTopRef.current
    const input = searchInputRef.current

    pendingSearchTopRef.current = null

    if (previousTop == null || !input) {
      return
    }

    const scroller = scrollableAncestor(input)

    if (!scroller) {
      return
    }

    const delta = input.getBoundingClientRect().top - previousTop

    if (Math.abs(delta) > 0.5) {
      scroller.scrollTop += delta
    }
  }, [displayedConnections.length, effectiveSearchQuery])

  const updateSearchQuery = (nextQuery: string) => {
    pendingSearchTopRef.current = searchInputRef.current?.getBoundingClientRect().top ?? null
    setSearchQuery(nextQuery)
  }

  if (!bridge) {
    return null
  }

  const searchField = !loading && showSearch && (
    <Input
      aria-label={s.searchPlaceholder}
      containerClassName="mt-3 mb-0 w-full max-w-sm"
      onChange={event => updateSearchQuery(event.target.value)}
      placeholder={s.searchPlaceholder}
      prefix={<SearchIcon className="size-3.5" />}
      ref={searchInputRef}
      size="sm"
      type="search"
      value={searchQuery}
    />
  )

  const connectionRows = loading ? (
    <div className="flex justify-center py-4">
      <Loader className="size-6 text-(--ui-text-tertiary)" label={t.common.loading} type="rose-curve" />
    </div>
  ) : !registry || registry.connections.length === 0 ? (
    <ConnectionsEmpty title={s.empty} />
  ) : displayedConnections.length === 0 ? (
    <ConnectionsEmpty title={s.noSearchResults} />
  ) : (
    displayedConnections.map(conn => (
      <ConnectionRow
        busy={busyId === conn.id}
        cloudOrigin={cloud.origins.get(conn.id)}
        conn={conn}
        isCurrent={activeConnectionId === conn.id}
        isPrimary={registry.primary === conn.id}
        key={conn.id}
        kindMeta={kindMeta}
        onEdit={() => openEditor(editorFromConnection(conn), conn)}
        onMakePrimary={() => void makePrimary(conn.id)}
        onRemove={() => setRemoveTarget(conn)}
        onTest={() => void test(conn)}
        peers={sortedConnections}
        testing={testingId === conn.id}
      />
    ))
  )

  const editorFields = editor && (
    <ConnectionEditorFields
      cloud={cloud.editorCloud}
      dupeError={dupeError}
      editor={editor}
      hasLocal={hasLocal}
      kindLocked={Boolean(compose)}
      kindMeta={kindMeta}
      onCancel={() => openEditor(null)}
      onDupeErrorChange={setDupeError}
      onEditorChange={setEditor}
      onSave={() => void save()}
      remote={remote}
      saving={saving}
    />
  )

  const launchPolicy = (
    <ConnectionLaunchPolicy
      available={Boolean(bridge?.setLaunchMode)}
      busy={launchModeBusy}
      loading={loading}
      onChange={setLaunchMode}
      registry={registry}
    />
  )

  const dialogs = (
    <>
      <ConfirmDialog
        confirmLabel={s.removeConnection}
        description={removeTarget ? cloud.removeDescription(removeTarget) : ''}
        destructive
        onClose={() => setRemoveTarget(null)}
        onConfirm={() => remove()}
        open={Boolean(removeTarget)}
        title={s.removeConfirmTitle}
      />

      {/* Keyring-less opt-in: same consent flow as the connection-mode form. */}
      <ConfirmDialog
        confirmLabel={t.settings.gateway.plainTextConfirmAction}
        description={t.settings.gateway.plainTextConfirmDesc}
        destructive
        onClose={() => setPlainTextConfirm(false)}
        onConfirm={() => save(true)}
        open={plainTextConfirm}
        title={t.settings.gateway.plainTextConfirmTitle}
      />
    </>
  )

  if (compose) {
    return <ComposeCard dialogs={dialogs} fields={editorFields} />
  }

  if (!redesign) {
    return (
      <div className={hasBreadcrumb ? undefined : 'mt-8 border-t border-border/60 pt-6'}>
        <SectionHeading icon={Globe} page title={s.title} />
        <p className="mb-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{s.intro}</p>
        {/* Source selection lives in Sessions. Primary is the registry fallback,
            not an immediate workspace switch. */}
        <p className="mb-4 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {s.stagedNote}
        </p>

        {searchField}

        <SettingsCard>{connectionRows}</SettingsCard>

        {editor ? (
          <div className="mt-4 space-y-3 rounded-lg border border-border/60 p-4">{editorFields}</div>
        ) : (
          <div className="mt-4 flex items-center gap-2">
            <Button
              onClick={() => {
                triggerHaptic('selection')
                openEditor(emptyEditor('remote'))
              }}
              size="sm"
              variant="outline"
            >
              <Plus className="size-3.5" /> {s.addConnection}
            </Button>
            {bridge?.updateAll && (registry?.connections.length ?? 0) > 1 && (
              <Button
                disabled={updatingAll}
                onClick={() => {
                  triggerHaptic('selection')
                  void updateAll()
                }}
                size="sm"
                variant="outline"
              >
                {updatingAll ? (
                  <>
                    <Loader2 className="animate-spin" /> {s.updateAllRunning}
                  </>
                ) : (
                  <>
                    <RefreshCw /> {s.updateAll}
                  </>
                )}
              </Button>
            )}
          </div>
        )}

        {launchPolicy}

        {dialogs}
      </div>
    )
  }

  const updateAllRow = bridge.updateAll && (registry?.connections.length ?? 0) > 1 && (
    <SettingsAddRow
      disabled={updatingAll}
      icon="refresh"
      onClick={() => {
        triggerHaptic('selection')
        void updateAll()
      }}
    >
      {updatingAll ? s.updateAllRunning : s.updateAll}
    </SettingsAddRow>
  )

  // Redesign (856:5142): the saved connections as one list card, the editor as its own card under
  // it, and the launch policy plus page extras under Advanced. Adding machine is the page header's
  // action (HADESK-627), and the fleet-wide restart rides inside Advanced with the other machine
  // chores instead of a footer bar on the list.
  return (
    <>
      <SettingsPageHeaderActions>
        <Button
          disabled={editor !== null}
          onClick={() => {
            triggerHaptic('selection')
            openEditor(emptyEditor('remote'))
          }}
          type="button"
          variant="secondary"
        >
          <Plus className="size-4" />
          {s.addConnection}
        </Button>
      </SettingsPageHeaderActions>
      <SettingsGroup>
        {searchField}
        <SettingsCard>{connectionRows}</SettingsCard>
        {editor && <SettingsCard className="gateway-connection-editor">{editorFields}</SettingsCard>}
      </SettingsGroup>
      {afterMachines}
      <SettingsDisclosure
        count={advancedCount + 1 + Number(hasLocalStartupSwitch()) + (updateAllRow ? 1 : 0)}
        description={pages.gateway.advancedDesc}
        title={t.settings.sections.advanced}
      >
        {advanced}
        {launchPolicy}
        {updateAllRow && <SettingsCard>{updateAllRow}</SettingsCard>}
      </SettingsDisclosure>
      {dialogs}
    </>
  )
}

/** The This device startup switch drives native Desktop's gateway keeper; a Webapp tab has no
 *  This device of its own. */
const hasLocalStartupSwitch = () => hostHas('gatewayManagement')

function ConnectionLaunchPolicy({
  available,
  busy,
  loading,
  onChange,
  registry
}: {
  available: boolean
  busy: boolean
  loading: boolean
  onChange: (mode: 'last-used' | 'primary') => Promise<void>
  registry: DesktopConnectionsRegistry | null
}) {
  const { t } = useI18n()
  const s = t.settings.connections
  const localOnDemand = useStore($localDeviceOnDemand)
  const localStartupSwitch = hasLocalStartupSwitch()

  // A registry reduced to local-only still needs its launch policy editable (#90174).
  if (loading || !registry) {
    return null
  }

  return (
    <SettingsCard classicClassName="mt-6 border-t border-border/60 pt-4">
      <ToggleRow
        checked={registry.launchMode === 'last-used'}
        description={s.launchModeDesc}
        disabled={busy || !available}
        label={s.launchModeTitle}
        onChange={enabled => void onChange(enabled ? 'last-used' : 'primary')}
      />
      {localStartupSwitch && (
        <ToggleRow
          checked={!localOnDemand}
          description={s.localStartupDesc}
          label={s.localStartupTitle}
          onChange={enabled => setLocalDeviceOnDemand(!enabled)}
        />
      )}
    </SettingsCard>
  )
}

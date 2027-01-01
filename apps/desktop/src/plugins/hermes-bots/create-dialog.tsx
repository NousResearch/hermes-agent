import type { ProfilesCreateResult } from '@hermes/plugin-sdk'
import * as sdk from '@hermes/plugin-sdk'
import {
  Badge,
  Button,
  Checkbox,
  cn,
  Codicon,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DisclosureCaret,
  GlyphSpinner,
  host,
  Input,
  PROFILE_ID_ARG_RE,
  queryClient,
  RowButton,
  SearchField,
  SegmentedControl,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Textarea,
  Tip,
  useI18n,
  useValue
} from '@hermes/plugin-sdk'
/**
 * The two creation dialogs: New Bot, and the group-chat creation flow the
 * roster's group button opens (plus the per-bot group membership dialog it
 * sits beside).
 *
 * New Bot creates its profile LAZILY, so it owns the single-flight guard and
 * the name pattern that gates the draft.
 */
import { useEffect, useRef, useState } from 'react'

import { avatarColor, blobatarSvg, botAppearance, BotBadge } from './avatar'
import { isBackfilledFacePng } from './avatar-image'
import { AvatarEditorPreview, AvatarPicker } from './avatar-picker'
import { $selectedBot } from './bot-state'
import { $botsPaneHosted } from './bots-pane-host'
import { createCanonicalChat } from './canonical-chat'
import { canonicalMemberName } from './canonical-group-activity'
import { botOnConnection, connectionName, seatableGroupBots, useGroupCapability } from './canonical-group-capabilities'
import type { GroupCreationPlan } from './canonical-group-capabilities'
import { canCreateGroup, revalidateGroupHost, useGroupHost } from './canonical-group-host'
import { createGroupAcrossConnections, currentSetupKey, needsSignIn, peerSetupText } from './canonical-group-peers'
import { refreshGatewayGroupRooms, registerCanonicalGroup } from './canonical-group-registry'
import type { CanonicalGroupOrigin } from './canonical-group-registry'
import { canonicalGroupCreateError, canonicalGroupCreateNotice, createCanonicalGroup } from './canonical-groups'
import type { GroupCreationIntent } from './canonical-groups'
import {
  $botMeta,
  $lastRoster,
  botHandle,
  botRosterKey,
  filterBots,
  mirrorOrbAppearanceToPortal,
  ROSTER_KEY,
  saveBotMeta
} from './data'
import { AGENT_DIALOG_CLASS, FieldHint, labeled } from './dialog-parts'
import { $groupChats, GROUP_CHAT_MAX_MEMBERS, uniqueGroupChatName } from './group-chat'
import { sharedGroupName } from './group-chat-identity'
import { memberMachineOffline, setGroupMembership } from './group-chat-view-members'
import {
  botGroups,
  durableGroupChatMembers,
  groupChatNames,
  isSeatedByName,
  knownGroups,
  liveGroupChatNames
} from './group-membership'
import { useBots } from './i18n'
import { botProfileIdentity, displayName } from './labels'
import { ModelPicker } from './model-picker'
import type { CapabilityEntry, ProfileConfigurePayload, ProfileDescribeResponse } from './profile-config'
import { CapabilitiesView, CheckList } from './profile-config'
import { deleteBot } from './profile-ops'
import { botRosterMeta } from './routing'
import { composeSoul } from './soul'
import type { BotMeta, ConnectionRow, RosterRow } from './types'

/** Share one in-flight async operation across concurrent callers. Failures
 * clear the slot so a later attempt can retry. */
export function singleFlight<T>(ref: { current: null | Promise<T> }, start: () => Promise<T> | T): Promise<T> {
  if (ref.current) {
    return ref.current
  }

  let flight: Promise<T>

  try {
    flight = Promise.resolve(start())
  } catch (err) {
    flight = Promise.reject(err)
  }

  ref.current = flight
  flight.catch(() => {
    if (ref.current === flight) {
      ref.current = null
    }
  })

  return flight
}

// ── create dialog ────────────────────────────────────────────────────────────

/** The clone source's capability catalog, staged before the profile exists. */
interface CapabilityCatalog {
  /** The machine + clone source this catalog was read for (`capsKey`). */
  key: string
  mcp: CapabilityEntry[]
  /** Catalog plugins (and the connectors they ship) to install once Create made the profile. */
  plugins: CapabilityEntry[]
  skills: CapabilityEntry[]
  source: string
  toolsets: CapabilityEntry[]
}
interface CreateAgentDialogProps {
  onClose: () => void
  /** Opens the editor for a just-created local bot whose model is not ready. */
  onConfigureModel?: (bot: RosterRow) => void
  open: boolean
  roster: RosterRow[]
}

type CapabilityPicks = Pick<ProfileConfigurePayload, 'disabled_skills' | 'enabled_mcp_servers' | 'enabled_toolsets'>

/** The `profiles.configure` fields for the Advanced-tab picks the user changed. */
function capabilityPayload(
  caps: CapabilityCatalog | null,
  dirty: { mcp: boolean; skills: boolean; toolsets: boolean }
): CapabilityPicks {
  const payload: CapabilityPicks = {}

  if (!caps) {
    return payload
  }

  if (dirty.skills) {
    payload.disabled_skills = caps.skills.filter(s => !s.enabled).map(s => s.name)
  }

  if (dirty.toolsets) {
    const en = caps.toolsets.filter(t => t.enabled)
    payload.enabled_toolsets = en.length === caps.toolsets.length || en.length === 0 ? [] : en.map(t => t.name)
  }

  if (dirty.mcp) {
    payload.enabled_mcp_servers = caps.mcp.filter(m => m.enabled).map(m => m.name)
  }

  return payload
}

type CreatedAgentRequest = <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

type CapabilityKind = 'mcp' | 'plugins' | 'skills' | 'toolsets'

/** A failed create's text for the dialog: a proxy's HTML error page as one sentence, never its
 *  markup. The box shows it selectable (the body is not), so it can be copied into a report. */
function createErrorText(err: unknown): string {
  return sdk.errorPageText(err) ?? (err instanceof Error ? err.message : String(err))
}

/** Gateway RPC on a create target: `target` is a registry connection id (its
 *  default backend, no gateway switch) or '' for the active gateway. */
function requestOnTarget<T>(
  target: string,
  method: string,
  params: Record<string, unknown> = {},
  timeoutMs?: number
): Promise<T> {
  const route = { connectionId: target, mode: 'remote', profile: 'default', targetProfile: 'default' } as const

  if (timeoutMs !== undefined) {
    return target ? host.requestProfile(route, method, params, timeoutMs) : host.request(method, params, timeoutMs)
  }

  return target ? host.requestProfile(route, method, params) : host.request(method, params)
}

/** A catalog install can clone a repository and resolve dependencies: the
 *  ordinary 30 s RPC deadline can expire on an install that succeeds. */
const PLUGIN_INSTALL_TIMEOUT_MS = 120_000

/** The installable catalog plugins the target machine runs (`plugins.manage
 *  onboarding`), as unticked rows; an older backend offers none. */
function loadStagedPlugins(request: CreatedAgentRequest): Promise<CapabilityEntry[]> {
  return request<{ onboarding?: { description?: string; name: string; title?: string }[] }>('plugins.manage', {
    action: 'onboarding'
  })
    .then(res =>
      (res?.onboarding || []).map(row => ({
        name: row.name,
        description: [row.title, row.description].filter(Boolean).join(' — '),
        enabled: false
      }))
    )
    .catch(() => [])
}

/** Install the staged plugin picks into the profile Create just made, one at a
 *  time on its own machine. Returns a line per failure: the agent exists either
 *  way, so a failed install is a warning on it, never a failed Create. */
async function installStagedPlugins(
  request: CreatedAgentRequest,
  profile: string,
  picks: string[],
  failed: (name: string) => string
): Promise<string[]> {
  const problems: string[] = []

  for (const name of picks) {
    try {
      const res = await request<{ error?: string; ok?: boolean }>(
        'plugins.manage',
        { action: 'install', catalog_name: name, enable: true, profile },
        PLUGIN_INSTALL_TIMEOUT_MS
      )

      if (res && res.ok === false) {
        problems.push(`${failed(name)}: ${res.error || ''}`.trim())
      }
    } catch (err) {
      problems.push(`${failed(name)}: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  return problems
}

/** Delete a draft profile the New Agent dialog minted, on the `target` it was
 *  created on: a remote connection (`cli.exec`) or '' for local. Fire-and-forget
 *  with a toast. A cancel while profiles.create is still in flight is caught by
 *  that flight itself (the dialog's draftGenRef), since the draft is only
 *  recorded once the RPC returns (#141623). */
function discardDraftProfile(draft: string, target: string) {
  const discard = target
    ? requestOnTarget(target, 'cli.exec', { argv: ['profile', 'delete', draft, '--yes'] })
    : deleteBot({ name: draft })

  void Promise.resolve(discard)
    .then(() => host.notify({ kind: 'success', message: `Draft agent "${draft}" discarded` }))
    .catch(err => host.notifyError(err, `Could not clean up draft profile "${draft}"`, { durationMs: 0 }))
}

/** The Advanced tab's staged Skills / Tools / MCP checklists: the clone
 *  source's catalog, toggled in memory and applied when Create runs. Nothing
 *  here touches a profile, so backing out leaves nothing behind. */
function StagedCapabilities({
  caps,
  failed,
  filter,
  kind,
  noSkills,
  onFilter,
  onToggle
}: {
  caps: CapabilityCatalog | null
  failed: boolean
  filter: string
  kind: string
  noSkills: boolean
  onFilter: (value: string) => void
  onToggle: (kind: CapabilityKind, name: string, enabled: boolean) => void
}) {
  const b = useBots()

  return failed ? (
    <div className="px-2 py-3 text-center text-xs text-(--ui-text-tertiary)">{b.editor.newerGateway}</div>
  ) : !caps ? (
    <div className="flex justify-center py-4">
      <GlyphSpinner className="text-(--ui-text-tertiary)" spinner="breathe" />
    </div>
  ) : kind === 'skills' ? (
    noSkills ? (
      <div className="px-2 py-3 text-center text-xs text-(--ui-text-tertiary)">{b.editor.emptySkillsHint}</div>
    ) : (
      <div className="grid gap-1.5">
        <Input
          className="h-7 text-xs"
          onChange={event => onFilter(event.target.value)}
          placeholder={b.tools.filterSkills}
          value={filter}
        />
        <div
          className="overflow-y-auto overscroll-contain"
          style={{
            maxHeight: 200
          }}
        >
          <CheckList
            columns={2}
            items={
              filter.trim()
                ? caps.skills.filter(s => s.name.toLowerCase().includes(filter.trim().toLowerCase()))
                : caps.skills
            }
            onToggle={(name, enabled) => onToggle('skills', name, enabled)}
          />
        </div>
        <div className="text-[0.65rem] leading-4 text-(--ui-text-quaternary)">{b.editor.catalogHint(caps.source)}</div>
      </div>
    )
  ) : kind === 'toolsets' ? (
    <div className="grid gap-1.5">
      <div
        className="overflow-y-auto overscroll-contain"
        style={{
          maxHeight: 200
        }}
      >
        <CheckList
          columns={2}
          items={caps.toolsets}
          onToggle={(name, enabled) => onToggle('toolsets', name, enabled)}
        />
      </div>
      <div className="text-[0.65rem] leading-4 text-(--ui-text-quaternary)">{b.editor.defaultToolsHint}</div>
    </div>
  ) : kind === 'plugins' ? (
    caps.plugins.length === 0 ? (
      <div className="px-2 py-3 text-center text-xs text-(--ui-text-tertiary)">{b.editor.noPlugins}</div>
    ) : (
      <div className="grid gap-1.5">
        <div className="overflow-y-auto overscroll-contain" style={{ maxHeight: 200 }}>
          <CheckList
            columns={2}
            items={caps.plugins}
            onToggle={(name, enabled) => onToggle('plugins', name, enabled)}
          />
        </div>
        <div className="text-[0.65rem] leading-4 text-(--ui-text-quaternary)">{b.editor.pluginsHint}</div>
      </div>
    )
  ) : caps.mcp.length === 0 ? (
    <div className="px-2 py-3 text-center text-xs text-(--ui-text-tertiary)">{b.tools.noMcpServers}</div>
  ) : (
    <div className="grid gap-1.5">
      <div
        className="overflow-y-auto overscroll-contain"
        style={{
          maxHeight: 200
        }}
      >
        <div className="grid gap-1">
          {caps.mcp.map(m => (
            <label className="flex items-start gap-2 text-xs text-(--ui-text-secondary)" key={m.name}>
              <Checkbox checked={!!m.enabled} onCheckedChange={value => onToggle('mcp', m.name, Boolean(value))} />
              <span className="min-w-0">
                <span>{m.name}</span>
                {m.description ? (
                  <div className="truncate text-[0.65rem] leading-4 text-(--ui-text-quaternary)">{m.description}</div>
                ) : null}
              </span>
            </label>
          ))}
        </div>
      </div>
      <div className="text-sm leading-5 text-(--ui-text-tertiary)">{b.editor.mcpHint}</div>
    </div>
  )
}

/** Mirror of hermes_cli.profiles._RESERVED_NAMES (`default` is the main
 *  profile, so it reads as taken instead): profiles.create refuses these, so
 *  the form says so while typing rather than in a toast after Create. */
const RESERVED_PROFILE_NAMES = new Set(['hermes', 'test', 'tmp', 'root', 'sudo'])

/** Why the typed name cannot be created, shown under the Name field. */
function NameNotice({
  reserved,
  slug,
  taken,
  targetLabel
}: {
  reserved: boolean
  slug: string
  taken: boolean
  targetLabel: string
}) {
  const b = useBots()
  const text = reserved
    ? b.editor.nameReserved(slug)
    : taken
      ? targetLabel
        ? b.editor.nameTakenOn(slug, targetLabel)
        : b.editor.nameTaken(slug)
      : null

  return text ? <div className="text-sm text-(--ui-accent)">{text}</div> : null
}

/** Is `slug` already a bot on the create target (`target`: a remote connection
 *  id, or '' for local)? The dialog's own materialized draft never counts. */
function slugTaken(roster: RosterRow[], slug: string, target: string, draft: null | string): boolean {
  return roster.some(
    b =>
      b.name === slug &&
      b.name !== draft &&
      (target ? Boolean(b.remoteSource) && b.connectionId === target : !b.remoteSource)
  )
}

/** Draft-profile ledger for the New Agent dialog. Opening Capabilities
 *  materializes a DRAFT profile so the live config surfaces have a
 *  backend; discarding deletes it on the machine it was CREATED on
 *  (`draftTargetRef`, recorded with it): the "Create on" picker may point
 *  elsewhere by then, and a same-named bot there is not the draft. Each discard,
 *  and the dialog unmounting, bumps `draftGenRef` so an in-flight create
 *  deletes its own draft and configures nothing. `draftReceiptRef` is what
 *  the flight that recorded the draft learned: the connection it was created
 *  on and its creation warnings. Every discard drops it, and a submit
 *  publishes the warnings only while the receipt is still the recorded one. */
interface DraftReceipt {
  owner: string
  warning: null | { message: string; title: string }
}

/** A creation warning names the profile and the machine it was created on
 *  (no machine on a legacy gateway without connection ids: never guess 'local'). */
function creationWarningTitle(profile: string, connectionId: string, connections: ConnectionRow[] | null) {
  const machine = (connections || []).find(c => c.id === connectionId)?.label

  return connectionId ? `${profile} — ${machine ? `${machine} (${connectionId})` : connectionId}` : profile
}

/** The bot's live roster row on the connection it was created on (what Edit
 *  Profile gets from the roster). Until the roster lists it: `fallback` while
 *  that connection is still the active one, else a row pinned to it, so a
 *  same-named bot on the gateway switched to is never the one edited. */
function liveRosterRow(name: string, connectionId: string, fallback: RosterRow): RosterRow {
  const key = botRosterKey({ connectionId: connectionId || undefined, name })
  const live = $lastRoster.get().find(row => botRosterKey(row) === key)
  const active = String(host.state?.connectionId?.get?.() || '').trim()

  return (
    live ?? (connectionId && connectionId !== active ? { ...fallback, connectionId, sourceScoped: true } : fallback)
  )
}

function useDraftProfile(
  createdRef: { current: null | string },
  flightRef: { current: Promise<null | string> | null }
) {
  const draftGenRef = useRef(0)
  const draftTargetRef = useRef('')
  const draftReceiptRef = useRef<DraftReceipt | null>(null)

  const discardDraft = () => {
    const draft = createdRef.current
    draftGenRef.current += 1
    draftReceiptRef.current = null
    createdRef.current = flightRef.current = null

    if (draft) {
      discardDraftProfile(draft, draftTargetRef.current)
    }
  }

  useEffect(
    () => () => {
      draftGenRef.current += 1
    },
    []
  )

  return { discardDraft, draftGenRef, draftTargetRef, draftReceiptRef }
}

interface CreatedAgentAppearance {
  activeConnectionId: string
  color: null | string
  createTarget: string
  image: null | string
  /** What the dialog's automatic look was drawn from (see `newLookSeed`). */
  lookName: string
  portal: boolean
  remoteTarget: boolean
  requestForTarget: CreatedAgentRequest
  shape: string
  slug: string
  title: string
}

/** Persist a newly created bot's look: the remote profile's ui_meta + asset,
 *  or the local Bot Mode record (which mirrors to Redesign itself). */
function resolveCreatedShape(portal: boolean, image: null | string, shape: string, slug: string): string {
  if (!portal || image || (shape !== 'blobatar' && shape !== 'circle')) {
    return shape
  }

  const defaultIndex =
    typeof sdk !== 'undefined' && 'defaultAvatarIndexFor' in sdk ? sdk.defaultAvatarIndexFor : undefined
  const formatOrb = typeof sdk !== 'undefined' && 'formatOrbShape' in sdk ? sdk.formatOrbShape : undefined

  return formatOrb && defaultIndex ? formatOrb(defaultIndex(slug), false) : shape
}

function saveCreatedAgentAppearance({
  activeConnectionId,
  color: pickedColor,
  createTarget,
  image,
  lookName,
  portal,
  remoteTarget,
  requestForTarget,
  shape,
  slug,
  title
}: CreatedAgentAppearance): void {
  // Redesign's artwork sheet: materialize the orb and colour the preview showed
  // when unpicked, so the agent keeps the look the dialog offered it.
  const savedShape = resolveCreatedShape(portal, image, shape, lookName)
  const color = pickedColor ?? (portal ? avatarColor(null, lookName) : null)

  if (!remoteTarget) {
    saveBotMeta(
      activeConnectionId && activeConnectionId !== 'local' ? { connectionId: activeConnectionId, name: slug } : slug,
      {
        shape: savedShape,
        color: color ?? undefined,
        image,
        imageKind: image ? 'photo' : 'shape',
        title,
        created: Date.now()
      }
    )

    return
  }

  // The bot lives on ANOTHER machine — local bot-meta is scoped to the active
  // gateway, so write appearance/title into the remote profile's ui_meta (and
  // asset store) directly. Best-effort: the profile exists either way.
  const { image: avatarImage, ...look } = {
    shape: savedShape,
    color,
    image,
    imageKind: image ? 'photo' : 'shape',
    title,
    created: Date.now()
  }

  mirrorOrbAppearanceToPortal(
    slug,
    { color: color ?? undefined, image, shape: savedShape },
    createTarget || activeConnectionId || undefined
  )

  try {
    void requestForTarget('profiles.configure', {
      name: slug,
      ui_meta: {
        'hermes-bots': look
      }
    }).catch(() => undefined)

    if (avatarImage) {
      void requestForTarget('profiles.set_asset', {
        name: slug,
        asset: 'avatar',
        data: avatarImage
      }).catch(() => undefined)
    }
  } catch {
    /* older remote gateway */
  }
}

function useCreateDialogTarget(open: boolean) {
  const [targetConnection, setTargetConnection] = useState('')
  const [connections, setConnections] = useState<ConnectionRow[] | null>(null)

  useEffect(() => {
    if (
      !open ||
      connections !== null ||
      typeof host.connections !== 'function' ||
      typeof host.requestProfile !== 'function'
    ) {
      return
    }

    host
      .connections()
      .then((value: ConnectionRow[] | { connections?: ConnectionRow[] }) =>
        setConnections(Array.isArray(value) ? value : Array.isArray(value?.connections) ? value.connections : [])
      )
      .catch(() => setConnections([]))
  }, [open, connections])

  const activeConnectionId = String(host.state?.connectionId?.get?.() || '').trim()
  const remoteTarget = Boolean(targetConnection) && targetConnection !== (activeConnectionId || 'local')
  const targetLabel = remoteTarget
    ? (connections || []).find(c => c.id === targetConnection)?.label || targetConnection
    : ''
  const createTarget = remoteTarget ? targetConnection : ''
  const requestForTarget: CreatedAgentRequest = (method, params = {}, timeoutMs) =>
    requestOnTarget(createTarget, method, params, timeoutMs)

  return {
    activeConnectionId,
    connections,
    createTarget,
    remoteTarget,
    requestForTarget,
    setTargetConnection,
    targetConnection,
    targetLabel
  }
}

/** Birth the new agent's forever chat and open it: it introduces itself as
 *  the first thing the user sees, and the pin exists from minute one. This is
 *  the ONE caller allowed to request the intro turn — genuine New Agent
 *  creation. Click-path resolution (openBotCanonicalChat) mints silently so a
 *  resolution miss never burns a turn (ScottFive). */
async function openCreatedAgentChat(slug: string, kickoff: boolean): Promise<void> {
  try {
    if (await createCanonicalChat(slug, { kickoff })) {
      return
    }
  } catch {
    // Fall through to a plain new chat with the agent.
  }

  if (typeof host.newChat === 'function') {
    // Resolves once the fresh draft is on screen; that reset clears ordinary
    // notices, so the confirmation waits for it.
    await host.newChat(slug)
  }
}

/** The new agent's id, its Title, the name it is shown by and the seed of its
 *  automatic look. The name as the user typed it ("Inbox Triage", "iOS
 *  helper") is what the agent is called everywhere when Title is blank; only
 *  its id is the slug. */
function newAgentIdentity(name: string, title: string, portal: boolean, lookSeed: string) {
  const { slug, title: botTitle } = botProfileIdentity(name, title)
  const enteredName = name.trim()

  return {
    botTitle,
    lookName: portal ? lookSeed : slug || 'agent',
    shownTitle: botTitle || (enteredName && enteredName !== slug ? enteredName : ''),
    slug
  }
}

/** Redesign's automatic orb and colour come from a seed fixed when the dialog
 *  opens, not from the Name being typed: keyed off the name, every keystroke
 *  re-rolled the preview, the pressed swatch and the tinted grid. Create saves
 *  that look, so the agent gets what the preview showed. */
function newLookSeed(): string {
  return `new-agent-${Math.random().toString(36).slice(2, 10)}`
}

export function CreateAgentDialog({ open, onClose, onConfigureModel, roster }: CreateAgentDialogProps) {
  const { t } = useI18n()
  const b = useBots()
  const portal = (typeof sdk !== 'undefined' && 'usePortalShell' in sdk ? sdk.usePortalShell : undefined)?.() ?? false
  const [name, setName] = useState('')
  // Nothing is written until Create: capability toggles are staged in component
  // state and applied by ensureAgentCreated() right after profiles.create.
  const createdRef = useRef<null | string>(null)
  // In-flight profiles.create shared across concurrent triggers (Create
  // button + Capabilities tab). Distinct from createdRef on purpose:
  // createdRef must stay a slug string for its sibling consumers.
  const flightRef = useRef<Promise<null | string> | null>(null)
  const { discardDraft, draftGenRef, draftTargetRef, draftReceiptRef } = useDraftProfile(createdRef, flightRef)
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  // Default shapes mode: deterministic blob face drawn from the agent's name
  // (falls back to the legacy shape vocabulary on older SDKs).
  const [shape, setShape] = useState(blobatarSvg ? 'blobatar' : 'circle')
  const [color, setColor] = useState<null | string>(null)
  const [image, setImage] = useState<null | string>(null)
  const [lookSeed, setLookSeed] = useState(newLookSeed)
  const [advanced, setAdvanced] = useState(false)
  const [cloneFrom, setCloneFrom] = useState('default')
  const [model, setModel] = useState('')
  const [provider, setProvider] = useState('')
  const [soul, setSoul] = useState('')
  const [noSkills, setNoSkills] = useState(false)
  const [shareAuth, setShareAuth] = useState(true)
  const [advTab, setAdvTab] = useState('general')
  const {
    activeConnectionId,
    connections,
    createTarget,
    remoteTarget,
    requestForTarget,
    setTargetConnection,
    targetConnection,
    targetLabel
  } = useCreateDialogTarget(open)
  const [capKind, setCapKind] = useState('skills')
  const capsKeyRef = useRef('')
  const capsLoadRef = useRef<null | string>(null)
  const [caps, setCaps] = useState<CapabilityCatalog | null>(null)
  const [capsFailed, setCapsFailed] = useState(false)

  const [dirtyCaps, setDirtyCaps] = useState({
    skills: false,
    toolsets: false,
    mcp: false
  })

  const [capFilter, setCapFilter] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const { botTitle, lookName, shownTitle, slug } = newAgentIdentity(name, title, portal, lookSeed)
  const descriptionText = [botTitle, description].filter(Boolean).join(' — ')
  const reserved = RESERVED_PROFILE_NAMES.has(slug)
  const valid = slug.length > 0 && PROFILE_ID_ARG_RE.test(slug) && !reserved

  // Once Create has made the profile it shows up in the roster — its OWN slug
  // must not read as "taken" while the rest of Create runs.
  // A remote-target create is gated by the TARGET machine's roster: a local
  // name clash is fine there, and the remote's own duplicate check rejects
  // real collisions at profiles.create time.
  const taken = slugTaken(roster, slug, createTarget, createdRef.current)

  const reset = () => {
    setName('')
    setTitle('')
    setDescription('')
    setShape(blobatarSvg ? 'blobatar' : 'circle')
    setColor(null)
    setImage(null)
    setLookSeed(newLookSeed())
    setAdvanced(false)
    // Same default as the initial useState — resetting to '__none__' made
    // the second agent you create silently start from a fresh profile
    // instead of cloning the main one like the first dialog open did.
    setCloneFrom('default')
    setModel('')
    setProvider('')
    setSoul('')
    setNoSkills(false)
    setShareAuth(true)
    setAdvTab('general')
    setCapKind('skills')
    setCaps(null)
    setCapsFailed(false)
    setDirtyCaps({
      skills: false,
      toolsets: false,
      mcp: false
    })
    setCapFilter('')
    setTargetConnection('')
    setBusy(false)
    setError(null)
    createdRef.current = flightRef.current = draftReceiptRef.current = capsLoadRef.current = null
  }

  // Capability catalog for the tabs: the profile doesn't exist yet, so show
  // what it WILL have — the clone source's catalog, else the main profile's.
  // Same rule as the `clone_from` payload below: a remote target can only
  // clone ITS default, so a local roster name picked before the target
  // switched must not key the preview (or the describe call) either.
  const capSource = cloneFrom === '__none__' || remoteTarget ? 'default' : cloneFrom

  // One catalog load per machine + clone source: a second door (Advanced,
  // then a tab) shares the pending one, and a reply for a key the dialog has
  // left (machine or clone change, reset) never replaces newer picks.
  const capsKey = `${createTarget}\u0000${capSource}`
  capsKeyRef.current = capsKey

  const ensureCaps = () => {
    if ((caps && caps.key === capsKey) || capsFailed || capsLoadRef.current === capsKey) {
      return
    }

    const key = capsKey
    const stale = () => {
      if (capsLoadRef.current !== key || capsKeyRef.current !== key) {
        if (capsLoadRef.current === key) {
          capsLoadRef.current = null
        }

        return true
      }

      capsLoadRef.current = null

      return false
    }

    capsLoadRef.current = key
    Promise.all([
      requestForTarget<ProfileDescribeResponse>('profiles.describe', { name: capSource }),
      loadStagedPlugins(requestForTarget)
    ])
      .then(([res, plugins]) => {
        if (stale()) {
          return
        }

        setCaps({
          key,
          source: capSource,
          skills: res.skills || [],
          toolsets: res.toolsets || [],
          mcp: res.mcp_servers || [],
          plugins
        })
      })
      .catch(() => !stale() && setCapsFailed(true))
  }

  const toggleCap = (kind: CapabilityKind, name: string, enabled: boolean) => {
    if (kind !== 'plugins') {
      setDirtyCaps(prev => ({ ...prev, [kind]: true }))
    }

    setCaps(prev =>
      prev
        ? {
            ...prev,
            [kind]: prev[kind].map(x =>
              x.name === name
                ? {
                    ...x,
                    enabled
                  }
                : x
            )
          }
        : prev
    )
  }

  // Materialize the profile exactly once. createdRef stores the finished slug
  // (the taken check and draft discard on cancel read a string); flightRef
  // shares the in-flight creation promise so simultaneous Capabilities / Create clicks fire
  // ONE profiles.create. A failed flight clears its slot so a retry can run.
  const ensureAgentCreated = (): Promise<null | string> => {
    // Renamed since the draft materialized? The old draft is orphaned —
    // discard it and create fresh under the new slug.
    if (createdRef.current && createdRef.current !== slug) {
      discardDraft()
    }

    if (createdRef.current) {
      return Promise.resolve(createdRef.current)
    }

    // Never start a flight for an unusable name: singleFlight only clears its
    // slot on failure, so a null result would be returned to every later
    // caller and the draft could never be created once a name is typed.
    if (!valid || taken) {
      return Promise.resolve(null)
    }

    const generation = draftGenRef.current
    const target = createTarget

    const flight = singleFlight(flightRef, async () => {
      const created = await requestForTarget<ProfilesCreateResult>('profiles.create', {
        name: slug,
        description: descriptionText,
        // Clone sources are profiles of the TARGET backend. The picker's
        // roster is the local one, so a remote create always starts from the
        // remote machine's default (or fresh) — never a local profile name
        // the remote box doesn't have.
        clone_from: cloneFrom === '__none__' ? null : remoteTarget ? 'default' : cloneFrom,
        no_skills: noSkills,
        // Shared (not copied) auth keeps ONE OAuth/token pool with the default
        // profile, so refreshes can't invalidate each other. A named clone source (for a
        // fresh profile: a named launch profile) with its own auth.json has its logins copied
        // instead (single-use OAuth read from the default profile unless the copy's
        // saved logins (auth.json) kept another credential for that provider). Older gateways
        // ignore the param and copy.
        share_auth: shareAuth,
        soul: composeSoul({
          name: slug,
          title: botTitle,
          description,
          roster,
          customSoul: soul
        }),
        ...(model.trim() && provider.trim()
          ? {
              model: model.trim(),
              provider: provider.trim()
            }
          : {})
      })

      // Prefs a deleted profile left under this name must not become the new
      // bot's. Older builds without the door keep them, as before.
      if (typeof host.dropLeftoverProfilePrefs === 'function') {
        host.dropLeftoverProfilePrefs(slug, target || null)
      }

      // Discarded mid-create: delete the profile this flight minted, configure nothing.
      if (generation !== draftGenRef.current) {
        discardDraftProfile(slug, target)

        return null
      }

      createdRef.current = slug
      draftTargetRef.current = target
      const owner = target || activeConnectionId
      draftReceiptRef.current = {
        owner,
        warning: created?.warnings?.length
          ? { title: creationWarningTitle(slug, owner, connections), message: created.warnings.join('\n') }
          : null
      }

      // Apply capability picks from the Advanced tabs (best-effort; the
      // profile exists either way and Edit Profile can finish the job).
      try {
        const capPayload = capabilityPayload(caps, dirtyCaps)

        if (Object.keys(capPayload).length) {
          await requestForTarget('profiles.configure', { name: slug, ...capPayload })
        }
      } catch {
        /* capability application is best-effort */
      }

      // Plugin and connector installs need the profile, so they run here, on
      // the machine Create used; a failure joins the creation warnings.
      const pluginPicks = (caps?.plugins || []).filter(p => p.enabled).map(p => p.name)
      const installProblems = await installStagedPlugins(
        requestForTarget,
        slug,
        pluginPicks,
        b.editor.pluginInstallFailed
      )

      if (installProblems.length && generation === draftGenRef.current) {
        const prior = draftReceiptRef.current?.warning?.message
        draftReceiptRef.current = {
          owner,
          warning: {
            title: creationWarningTitle(slug, owner, connections),
            message: [prior, ...installProblems].filter(Boolean).join('\n')
          }
        }
      }

      // Cancelled while configure or an install ran: the discard already deleted the draft,
      // so it gets no bot meta and is not adopted.
      if (generation !== draftGenRef.current) {
        return null
      }

      saveCreatedAgentAppearance({
        activeConnectionId,
        color,
        createTarget,
        image,
        lookName,
        portal,
        remoteTarget,
        requestForTarget,
        shape,
        slug,
        title: shownTitle
      })

      queryClient.invalidateQueries({ queryKey: ROSTER_KEY })

      return slug
    })

    return flight
  }

  const submit = async () => {
    if (!valid || taken || busy) {
      return
    }

    setBusy(true)
    setError(null)

    try {
      const slugCreated = await ensureAgentCreated()

      if (!slugCreated) {
        setBusy(false)
        setError(b.bot.createFailed)

        return
      }

      // Kept even if the dialog closes during readiness; a discard drops it.
      const receipt = draftReceiptRef.current
      const createdOn = receipt?.owner ?? activeConnectionId

      // The intro turn is a real model call. Probe the new profile's route
      // first so a bot whose machine has no usable credential lands as
      // "created, needs a model" instead of a doomed "No LLM provider" turn.
      // Only an explicit `ok: false` counts; older gateways proceed as before.
      const readiness = await requestForTarget<{ error?: string; ok?: boolean }>('setup.runtime_check', {
        profile: slugCreated
      }).catch(() => null)

      const needsModel = readiness?.ok === false
      const who = displayName({ name: slug, title: shownTitle })
      const createdMessage = remoteTarget ? b.editor.createdOn(who, targetLabel) : b.editor.created(who)

      const bot: RosterRow = {
        name: slugCreated,
        description: descriptionText,
        title: shownTitle,
        ...(remoteTarget ? { connectionId: targetConnection, remoteSource: true } : {})
      }

      // Not for a draft a target change discarded while readiness ran.
      if (receipt?.warning && draftReceiptRef.current === receipt) {
        host.notify({
          kind: 'warning',
          title: receipt.warning.title,
          message: receipt.warning.message,
          persistent: true
        })
      }

      // Persistent when it carries an action the user still has to take.
      const notice = needsModel
        ? {
            kind: 'warning' as const,
            title: createdMessage,
            message: b.editor.needsModel,
            persistent: true,
            detail: readiness?.error,
            ...(!remoteTarget && onConfigureModel
              ? {
                  action: {
                    label: b.editor.configureModel,
                    onClick: () => onConfigureModel(liveRosterRow(slugCreated, createdOn, bot))
                  }
                }
              : {})
          }
        : { kind: 'success' as const, message: createdMessage }
      const wasRemote = remoteTarget
      reset()
      onClose()

      if (wasRemote) {
        // The bot lives on another machine: it appears in the roster via the
        // union enumeration; chat routes through its own source. No local
        // canonical chat to birth here.
        host.notify(notice)
        queryClient.invalidateQueries({
          queryKey: ROSTER_KEY
        })

        return
      }

      $selectedBot.set(slug)
      await openCreatedAgentChat(slug, !needsModel)
      // After the switch: opening a chat clears ordinary notices, so one sent
      // before it flashed for a moment and was gone.
      host.notify(notice)
    } catch (err) {
      setBusy(false)
      setError(createErrorText(err))
    }
  }

  return (
    <Dialog
      onOpenChange={value => {
        if (!value && !busy) {
          // Cancel path (esc / overlay click): a materialized draft profile is
          // discarded — preconfigure-then-back-out leaves nothing behind.
          discardDraft()
          reset()
          onClose()
        }
      }}
      open={open}
    >
      <DialogContent className={AGENT_DIALOG_CLASS}>
        <DialogHeader>
          <DialogTitle>{b.bot.newTitle}</DialogTitle>
          <DialogDescription>{b.editor.newDescription}</DialogDescription>
        </DialogHeader>
        <div className="grid gap-3.5">
          <div className="flex justify-center py-1">
            <AvatarEditorPreview color={color} image={image} name={lookName} shape={shape} size={56} />
          </div>
          <AvatarPicker
            color={color}
            generateSeed={{
              name: slug || 'agent',
              title,
              description
            }}
            image={image}
            lookName={lookName}
            onColor={setColor}
            onImage={setImage}
            onShape={setShape}
            shape={shape}
          />
          {labeled(
            b.editor.name,
            <>
              <Input
                autoFocus
                onChange={event => setName(event.target.value)}
                placeholder="inbox-triage"
                value={name}
              />
              <FieldHint>{b.editor.nameHint}</FieldHint>
            </>
          )}
          <NameNotice reserved={reserved} slug={slug} taken={taken} targetLabel={remoteTarget ? targetLabel : ''} />
          {/* Multi-connection desktops choose WHERE the agent lives. Hidden */
          /* on single-connection setups — the active gateway is the only */
          /* possible home, exactly the old behavior. */}
          {Array.isArray(connections) && connections.length > 1
            ? labeled(
                b.editor.createOn,
                <Select
                  onValueChange={value => {
                    // A draft minted on the old home is not this bot anymore.
                    discardDraft()
                    setTargetConnection(value === (activeConnectionId || 'local') ? '' : value)
                    // The capability catalog and clone list belong to the
                    // target backend — refetch for the new home. The live
                    // Capabilities tab re-pins to it via fixedConnection on
                    // builds that route it (staged checklists otherwise).
                    setCaps(null)
                    setCapsFailed(false)
                    setAdvTab('general')
                  }}
                  value={targetConnection || activeConnectionId || 'local'}
                >
                  <SelectTrigger className="h-8 rounded-md">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {connections.map(connection => (
                      <SelectItem key={connection.id} value={connection.id}>
                        {connection.id === (activeConnectionId || 'local')
                          ? b.editor.currentConnection(connection.label || connection.id)
                          : connection.label || connection.id}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )
            : null}
          {remoteTarget ? (
            <div className="text-sm leading-5 text-(--ui-text-tertiary)">{b.editor.remoteHint(targetLabel)}</div>
          ) : null}
          {labeled(
            b.editor.title,
            <>
              <Input onChange={event => setTitle(event.target.value)} placeholder="Inbox Triage" value={title} />
              <FieldHint>{b.editor.titleHint}</FieldHint>
            </>
          )}
          {labeled(
            b.editor.description,
            <Textarea
              className="min-h-16"
              onChange={event => setDescription(event.target.value)}
              placeholder={b.bot.helpPromptPlaceholder}
              value={description}
            />
          )}
          <Button
            className="flex items-center gap-1.5 text-sm font-medium text-(--ui-text-secondary) hover:text-foreground"
            onClick={() => {
              setAdvanced(v => {
                if (!v) {
                  ensureCaps()
                }

                return !v
              })
            }}
            size="inline"
            variant="text"
          >
            <DisclosureCaret open={advanced} />
            {b.bot.advanced}
          </Button>
          {advanced ? (
            <div
              className="grid gap-3 rounded-[var(--portal-radius-card,0.375rem)] border border-(--ui-stroke-secondary) p-[var(--portal-settings-card-pad,0.75rem)]"
              data-slot="advanced-profile-frame"
            >
              <SegmentedControl
                onChange={id => {
                  setAdvTab(id)
                  setCapFilter('')

                  // Staged only: the profile is created by Create, never by a tab.
                  if (id !== 'general') {
                    ensureCaps()
                  }
                }}
                options={
                  CapabilitiesView
                    ? [
                        { id: 'general', label: b.editor.general },
                        { id: 'capabilities', label: b.editor.capabilities }
                      ]
                    : [
                        { id: 'general', label: b.editor.general },
                        { id: 'skills', label: b.editor.skills },
                        { id: 'toolsets', label: b.editor.tools },
                        { id: 'mcp', label: 'MCP' }
                      ]
                }
                value={advTab}
              />
              {advTab === 'general' ? (
                <div className="grid gap-3.5">
                  {labeled(
                    remoteTarget ? b.editor.cloneFromOn(targetLabel) : b.editor.cloneFrom,
                    <Select
                      onValueChange={value => {
                        setCloneFrom(value)
                        setCaps(null)
                        setCapsFailed(false)
                      }}
                      value={remoteTarget && cloneFrom !== '__none__' ? 'default' : cloneFrom}
                    >
                      <SelectTrigger className="h-8 rounded-md">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="__none__">{b.editor.freshProfile}</SelectItem>
                        {/* The roster lists THIS window's profiles; the only clone
                            source guaranteed to exist on another machine is its
                            own default, so a remote target offers that or fresh. */}
                        {(remoteTarget ? [{ name: 'default' }] : roster).map(b => (
                          <SelectItem key={b.name} value={b.name}>
                            {b.name}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  )}
                  <ModelPicker
                    onChange={patch => {
                      if ('provider' in patch) {
                        setProvider(patch.provider)
                      }

                      if ('model' in patch) {
                        setModel(patch.model)
                      }
                    }}
                    placeholderModel={b.editor.inheritedModel}
                    value={{
                      provider,
                      model
                    }}
                  />
                  {labeled(
                    b.editor.soul,
                    <Textarea
                      className="min-h-24 font-mono text-xs leading-5"
                      onChange={event => setSoul(event.target.value)}
                      placeholder={b.avatar.describeHint}
                      value={soul}
                    />
                  )}
                  <label className="flex items-center gap-2 text-xs text-(--ui-text-secondary)">
                    <Checkbox checked={shareAuth} onCheckedChange={value => setShareAuth(Boolean(value))} />
                    {remoteTarget ? b.editor.shareKeysOn(targetLabel) : b.editor.shareKeys}
                  </label>
                  <div className="pl-6 pt-0.5 text-[0.7rem] leading-5 text-(--ui-text-tertiary)">
                    {b.editor.shareKeysHint}
                  </div>
                  <label className="flex items-center gap-2 text-xs text-(--ui-text-secondary)">
                    <Checkbox checked={noSkills} onCheckedChange={value => setNoSkills(Boolean(value))} />
                    {b.editor.createEmpty}
                  </label>
                </div>
              ) : (
                <>
                  {advTab === 'capabilities' ? (
                    <SegmentedControl
                      onChange={id => {
                        setCapKind(id)
                        setCapFilter('')
                      }}
                      options={[
                        { id: 'skills', label: b.editor.skills },
                        { id: 'toolsets', label: b.editor.tools },
                        { id: 'mcp', label: 'MCP' },
                        { id: 'plugins', label: b.editor.plugins }
                      ]}
                      value={capKind}
                    />
                  ) : null}
                  <StagedCapabilities
                    caps={caps}
                    failed={capsFailed}
                    filter={capFilter}
                    kind={advTab === 'capabilities' ? capKind : advTab}
                    noSkills={noSkills}
                    onFilter={setCapFilter}
                    onToggle={toggleCap}
                  />
                </>
              )}
            </div>
          ) : null}
          {error ? (
            <div className="max-h-40 select-text overflow-y-auto rounded-md border border-(--ui-stroke-secondary) px-3 py-2 text-sm wrap-anywhere text-(--ui-accent)">
              {error}
            </div>
          ) : null}
        </div>
        <DialogFooter
          className="border-t border-(--portal-stroke-divider,var(--ui-stroke-secondary)) pt-4"
          data-divider="true"
        >
          <Button
            className="text-sm"
            disabled={busy}
            onClick={() => {
              discardDraft()
              reset()
              onClose()
            }}
            variant="ghost"
          >
            {t.common.cancel}
          </Button>
          <Button className="text-sm" disabled={busy || !valid || taken} onClick={submit}>
            {busy ? b.editor.creating : b.editor.createBot}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

interface GroupDialogProps {
  bot: RosterRow
  onClose: () => void
  /** Called with the group chat New group chat created for a new name. */
  onCreated?: (group: string, origin: CanonicalGroupOrigin) => void
}

/** Assign a bot to a group-chat membership without replacing its others.
 *  Existing groups are independent toggles. A new name is a new group chat, so
 *  Create & join opens New group chat with this bot and the name filled in: a
 *  gateway runs it, and nothing here makes a Desktop-run room. */
export function GroupDialog({ bot, onClose, onCreated }: GroupDialogProps) {
  const b = useBots()
  const meta = useValue($botMeta)
  const [name, setName] = useState('')
  const connectionId = useValue(host.state.connectionId)
  const roster: RosterRow[] = useValue($lastRoster)
  const rooms = useValue($groupChats)
  const known = knownGroups(meta)
  const groups = groupChatNames(meta, rooms).filter(group => known.includes(sharedGroupName(group, rooms[group])))
  const current = groups.filter(group => isSeatedByName(group, bot, botRosterMeta(bot, meta)))
  const botName = displayName(bot, botRosterMeta(bot, meta))
  // Its groups[] also live on its own machine: a change saved while that
  // machine is offline would land only here and be undone on reconnect.
  const row = roster.find(candidate => botRosterKey(candidate) === botRosterKey(bot)) || bot
  const locked = memberMachineOffline(row, connectionId)
  const [creating, setCreating] = useState<null | string>(null)

  if (creating !== null) {
    return (
      <CreateGroupChatDialog
        onClose={onClose}
        onCreated={onCreated}
        open
        roster={roster}
        seed={{ bots: [row], name: creating }}
      />
    )
  }

  const setMembership = async (group: string, enabled: boolean) => {
    try {
      await setGroupMembership(bot, group, enabled)
    } catch (error) {
      host.notify({ kind: 'error', message: error instanceof Error ? error.message : String(error) })

      return false
    }

    host.notify({
      kind: 'info',
      message: enabled ? b.group.memberAdded(botName, group) : b.group.memberRemoved(botName, group)
    })

    return true
  }

  return (
    <Dialog
      onOpenChange={value => {
        if (!value) {
          onClose()
        }
      }}
      open={Boolean(bot)}
    >
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>{b.group.manageTitle}</DialogTitle>
          <DialogDescription>{b.group.manageDesc}</DialogDescription>
        </DialogHeader>
        {groups.length ? (
          <div className="grid gap-1.5">
            {groups.map(group => {
              const enabled = current.includes(group)

              return (
                <label
                  className="flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-sm hover:bg-(--chrome-action-hover)"
                  key={group}
                >
                  <Checkbox
                    checked={enabled}
                    disabled={locked}
                    onCheckedChange={checked => void setMembership(group, checked === true)}
                  />
                  <span>{group}</span>
                </label>
              )
            })}
          </div>
        ) : null}
        {locked ? (
          <div className="text-xs text-(--ui-text-tertiary)" data-testid="group-dialog-locked">
            {b.crossGateway.groupsOffline(connectionName(bot), botName)}
          </div>
        ) : null}
        <form
          className="flex items-center gap-1.5"
          onSubmit={event => {
            event.preventDefault()
            const trimmed = name.trim()

            if (trimmed && !locked) {
              setCreating(trimmed)
            }
          }}
        >
          <Input
            autoFocus
            disabled={locked}
            onChange={event => setName(event.target.value)}
            placeholder={groups.length ? b.group.newGroup : b.group.namePlaceholder}
            value={name}
          />
          <Button disabled={locked || !name.trim()} size="sm" type="submit">
            {b.group.createAndJoin}
          </Button>
        </form>
        {current.length ? (
          <Button
            className="justify-self-start"
            disabled={locked}
            onClick={() =>
              void (async () => {
                // Sequential: each toggle patches groups[] from the current meta;
                // stop at the first one that did not land.
                for (const group of current) {
                  if (!(await setMembership(group, false))) {
                    return
                  }
                }
              })()
            }
            size="sm"
            variant="ghost"
          >
            {b.bot.removeFromAllGroups}
          </Button>
        ) : null}
      </DialogContent>
    </Dialog>
  )
}

interface CreateGroupChatDialogProps {
  onClose: () => void
  onCreated?: (group: string, origin: CanonicalGroupOrigin) => void
  open: boolean
  roster: RosterRow[]
  /** The bots and name a draft opens with (Manage groups' Create & join). */
  seed?: { bots: RosterRow[]; name: string }
}

interface GroupPlanNoteProps {
  connectionId: null | string
  plan: GroupCreationPlan
  /** The machine that runs it (or the window's own, while none can). */
  owner: string
  picked: boolean
}

/** Before creation: where the group chat will run, or exactly what is missing and on which
 *  computer. Every new group chat runs on a gateway; nothing falls back to this Desktop. */
function GroupPlanNote({ connectionId, plan, owner, picked }: GroupPlanNoteProps) {
  const b = useBots()
  const { engine, reason } = plan
  const where = plan.connection || owner
  const local = (plan.connectionId ?? connectionId) === 'local'

  // The dialog's status line already says the owner can't run group chats right now.
  if ((engine === 'gateway' && !picked) || reason === 'owner_unavailable') {
    return null
  }

  const text =
    engine === 'gateway'
      ? b.crossGateway.runsOn(owner, local)
      : engine === 'gateway-peer'
        ? `${b.crossGateway.runsOn(owner, local)} ${b.crossGateway.textOnlyPeers}`
        : engine === 'checking'
          ? b.crossGateway.checkingPeers
          : groupPlanProblem(plan, where, local, b)

  return (
    <p className="text-xs text-(--ui-text-secondary)" data-group-engine={engine} role="note">
      {text}
    </p>
  )
}

function groupPlanProblem(
  { reason = '', outdated }: GroupCreationPlan,
  where: string,
  local: boolean,
  b: ReturnType<typeof useBots>
): string {
  const place = local ? b.bot.thisDevice : where

  const words: Record<string, string> = {
    owner_update_required: b.crossGateway.ownerUpdateRequired(place),
    peer_owner_unavailable: b.crossGateway.ownerCannotSeatPeers(place),
    route_unavailable: b.crossGateway.peerRouteMissing,
    profile_unseatable: b.canonical.createOtherConnection,
    peer_gateway_changed: b.crossGateway.peerGatewayChanged(place)
  }

  if (words[reason]) {
    return words[reason]
  }

  if (needsSignIn(reason)) {
    return b.crossGateway.peerSignInNeeded(place)
  }

  // Setup advice is for an older Hermes, or for what a current one still needs; else it cannot be reached.
  return reason !== 'unreachable' && (outdated || currentSetupKey(reason))
    ? peerSetupText(reason, place, b.canonical, outdated)
    : b.crossGateway.peerCheckFailed(where, local)
}

/** The roster rows the picker does not offer (never an outage placeholder), matching `query`. */
function unseatedGroupBots(
  roster: RosterRow[],
  selectable: RosterRow[],
  allMeta: Record<string, BotMeta>,
  query: string
) {
  return filterBots(
    roster.filter(bot => !bot?.ghost && !selectable.includes(bot)),
    allMeta,
    query
  )
}

/** Bots the group chat cannot seat, each named with the capability reason that keeps it out (not
 *  seated by this connection's gateway, or a computer that isn't connected). */
function GroupPickerUnseated({
  allMeta,
  bots,
  connectionId,
  lead
}: {
  allMeta: Record<string, BotMeta>
  bots: RosterRow[]
  connectionId: null | string
  lead: string
}) {
  const b = useBots()

  return (
    <div className="grid gap-1 px-1.5 py-3 text-xs text-(--ui-text-tertiary)" data-testid="group-picker-unseated">
      <p>{lead}</p>
      <ul className="grid gap-0.5">
        {bots.map(bot => (
          <li key={botRosterKey(bot)}>
            <span className="text-(--ui-text-secondary)">{displayName(bot, botRosterMeta(bot, allMeta))}</span>
            {' — '}
            {botOnConnection(bot, connectionId) ? b.group.unseatableHere : b.crossGateway.peerRouteMissing}
          </li>
        ))}
      </ul>
    </div>
  )
}

/** The picker with nothing to offer: no bots at all, no match for the search, or bots the group
 *  chat cannot seat. Only the redesign names the unseatable bots (a search's matches included, so a
 *  search for an agent the sidebar lists never reads as "no match"); classic keeps its one line. */
function GroupPickerEmpty({
  allMeta,
  connectionId,
  portal,
  query,
  roster,
  selectable
}: {
  allMeta: Record<string, BotMeta>
  connectionId: null | string
  portal: boolean
  query: string
  roster: RosterRow[]
  selectable: RosterRow[]
}) {
  const b = useBots()
  const unseated = unseatedGroupBots(roster, selectable, allMeta, portal ? query : '')

  if (!portal || !unseated.length) {
    return (
      <div className="px-1.5 py-3 text-center text-xs text-(--ui-text-tertiary)">
        {query ? b.group.noBotsMatch(query) : b.group.createBotFirst}
      </div>
    )
  }

  return (
    <GroupPickerUnseated allMeta={allMeta} bots={unseated} connectionId={connectionId} lead={b.group.noSeatableBots} />
  )
}

/** The picked bots as removable chips. The redesign keeps the row in place, empty included, so
 *  the first pick never grows the dialog and moves it under the pointer. */
function GroupPickedRow({
  allMeta,
  onRemove,
  portal,
  selected
}: {
  allMeta: Record<string, BotMeta>
  onRemove: (bot: RosterRow) => void
  portal: boolean
  selected: RosterRow[]
}) {
  const b = useBots()

  if (!selected.length && !portal) {
    return null
  }

  return (
    <div className={cn('flex flex-wrap gap-1', portal && 'min-h-5 items-center')} data-slot="group-picked">
      {!selected.length && <span className="text-[0.6875rem] text-(--ui-text-quaternary)">{b.group.nonePicked}</span>}
      {selected.map(bot => (
        <Badge
          asChild
          className="rounded-full bg-(--chrome-action-hover) pl-2 pr-1.5 text-[0.6875rem] text-(--ui-text-secondary) transition-colors hover:text-foreground"
          key={botRosterKey(bot)}
          variant="muted"
        >
          <Tip label={b.group.removeFromSelection}>
            <RowButton onClick={() => onRemove(bot)}>
              {displayName(bot, botRosterMeta(bot, allMeta))}
              <Codicon className="text-[0.6rem]" name="close" />
            </RowButton>
          </Tip>
        </Badge>
      ))}
    </div>
  )
}

function groupMachineFilter(
  selectableRoster: readonly RosterRow[],
  connectionId: string | null,
  machine: string,
  thisDevice: string
) {
  const machineId = (bot: RosterRow) => `machine:${bot.connectionId || bot.route?.connectionId || connectionId || ''}`
  const fallback = (bot: RosterRow) =>
    botOnConnection(bot, connectionId) ? thisDevice : bot.connectionId || bot.route?.connectionId || thisDevice
  const machines = new Map<string, { label: string; count: number }>()
  for (const bot of selectableRoster) {
    const id = machineId(bot)
    const existing = machines.get(id)
    machines.set(id, {
      label: bot.connectionLabel || existing?.label || fallback(bot),
      count: (existing?.count ?? 0) + 1
    })
  }
  const machineName = (bot: RosterRow) => machines.get(machineId(bot))?.label ?? fallback(bot)
  const scope = machines.size > 1 && machines.has(machine) ? machine : 'all'
  const inScope = (bot: RosterRow) => scope === 'all' || machineId(bot) === scope

  return { machines, machineName, scope, inScope }
}

/** Discord-style group chat creation: pick 2+ routable bots via checkboxes
 *  (with search), name the group, create. A gateway runs every group chat, so it
 *  keeps running with Desktop closed; the dialog picks the machine that reaches
 *  every picked bot's (canonical-group-host.ts) and says which one it is. When none
 *  does it says which computer cannot be reached and offers Retry. */
export function CreateGroupChatDialog({ open, roster, onClose, onCreated, seed }: CreateGroupChatDialogProps) {
  const { t } = useI18n()
  const b = useBots()
  const allMeta: Record<string, BotMeta> = useValue($botMeta)
  const [peerCheck, setPeerCheck] = useState(0)
  const { capability, connectionId, mode, observedRoute, seatable, source } = useGroupCapability(open, peerCheck)
  // The redesign (Bots live on its Agents page, no pane) names the agents the picker leaves out.
  const portal = !useValue($botsPaneHosted)

  const intent = useRef<GroupCreationIntent>({})
  const search = useRef<HTMLInputElement>(null)
  const [machine, setMachine] = useState('all')
  const [query, setQuery] = useState('')
  const [checked, setChecked] = useState<Record<string, boolean>>({})
  const [name, setName] = useState('')
  const [notice, setNotice] = useState('')
  // A notice speaks for the draft that asked; a late answer must not land on a newer one.
  const draft = useRef(0)

  const newDraft = () => {
    draft.current += 1
    setNotice('')
  }

  // Reset per open so a cancelled draft doesn't leak into the next one.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- Clears a dialog-owned request intent; no reactive state is copied.
  useEffect(() => {
    if (open) {
      intent.current = {}
      newDraft()
      setQuery('')
      setMachine('all')
      setChecked(Object.fromEntries((seed?.bots ?? []).map(bot => [botRosterKey(bot), true])))
      setName(seed?.name ?? '')
    }
    // The seed is read once per open: a re-render must not wipe the person's picks.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  // An outage placeholder or a bot the authority will not seat is never offered.
  const selectableRoster = seatableGroupBots(roster, { connectionId, mode, seatable })

  const selected = selectableRoster.filter(bot => checked[botRosterKey(bot)])
  const plan = useGroupHost(selected, capability, mode, observedRoute, peerCheck)
  const engine = plan.engine
  const hostId = plan.host?.connectionId ?? connectionId

  const owner =
    connectionName(roster.find(bot => (bot.connectionId ?? connectionId) === hostId && bot.connectionLabel)) ||
    (hostId === 'local' ? b.bot.thisDevice : hostId || b.bot.thisDevice)

  const { machines, machineName, scope, inScope } = groupMachineFilter(
    selectableRoster,
    connectionId,
    machine,
    b.bot.thisDevice
  )
  const candidates = selectableRoster.filter(inScope)
  const visible = filterBots(candidates, allMeta, query)
  const unseated = unseatedGroupBots(roster, selectableRoster, allMeta, query).filter(inScope)
  const atCap = selected.length >= GROUP_CHAT_MAX_MEMBERS

  const placeholder = selected.length
    ? selected.map(bot => displayName(bot, botRosterMeta(bot, allMeta))).join(', ')
    : b.group.nameLabel

  const canCreate = selected.length >= 2 && canCreateGroup(plan)

  const select = (bot: RosterRow, value: boolean) => {
    newDraft()
    setChecked(prev => ({ ...prev, [botRosterKey(bot)]: value }))
  }

  const creating = useRef(false)

  const create = async () => {
    if (creating.current) {
      return
    }
    creating.current = true
    const submitted = draft.current
    setNotice('')

    try {
      const entered = name.trim().slice(0, 64)

      if (selected.length < 2) {
        return
      }

      const route = observedRoute

      if (!route) {
        throw new Error(b.canonical.driverUnavailable)
      }

      const {
        engine: fresh,
        host: home,
        selection,
        targets,
        sourceCurrent
      } = await revalidateGroupHost(route, capability, source, selected, plan, b.canonical.driverUnavailable).catch(
        error => {
          setPeerCheck(value => value + 1)
          throw error
        }
      )

      if (!sourceCurrent()) {
        throw new Error(b.canonical.driverUnavailable)
      }

      const members = durableGroupChatMembers(selection)

      // Keyed on the name as entered, blank included: the Bots' names that fill a blank one change
      // with the roster, so the sent name is chosen once, inside the frozen request.
      const fallback = placeholder.slice(0, 64)

      const created =
        fresh === 'gateway-peer'
          ? await createGroupAcrossConnections(
              home,
              entered,
              members,
              targets,
              intent.current,
              typed => typed || fallback
            )
          : {
              ...(await createCanonicalGroup(home, entered, members, intent.current, typed =>
                uniqueGroupChatName(typed || fallback, new Set(liveGroupChatNames()))
              )),
              unjoined: []
            }

      // Creation already succeeded; leave it on its owner without adopting a stale result.
      if (!sourceCurrent()) {
        return
      }
      intent.current = {}

      const key = registerCanonicalGroup(home, created.room, { created: true })
      refreshGatewayGroupRooms()
      onClose()
      onCreated?.(key, 'key')

      // The room is made either way; say who is missing so a seat that failed is never silent.
      if (created.unjoined.length) {
        host.notify({
          kind: 'warning',
          message: b.canonical.createdNotJoined.replace(
            '{names}',
            created.unjoined.map(({ member }) => canonicalMemberName(member)).join(', ')
          )
        })
      }
    } catch (error) {
      const next = canonicalGroupCreateNotice(error, b.canonical)

      if (!next) {
        host.notify({ kind: 'error', message: canonicalGroupCreateError(error, b.canonical) })
      } else if (draft.current === submitted) {
        setNotice(next)
      }
    } finally {
      creating.current = false
    }
  }

  return (
    <Dialog
      onOpenChange={value => {
        if (!value) {
          onClose()
        }
      }}
      open={open}
    >
      <DialogContent
        className="max-w-md"
        onOpenAutoFocus={event => {
          if (search.current) {
            event.preventDefault()
            search.current.focus()
          }
        }}
      >
        <DialogHeader>
          <DialogTitle>{b.group.newTitle}</DialogTitle>
          <DialogDescription>
            {b.crossGateway.pickBots(GROUP_CHAT_MAX_MEMBERS)} {b.crossGateway.gatewayMembership}
          </DialogDescription>
        </DialogHeader>
        {plan.reason === 'owner_unavailable' && <p role="status">{b.canonical.driverUnavailable}</p>}
        <GroupPlanNote connectionId={hostId} owner={owner} picked={selected.length > 1} plan={plan} />
        {engine === 'unavailable' && (
          <Button onClick={() => setPeerCheck(value => value + 1)} size="sm" variant="ghost">
            {t.common.retry}
          </Button>
        )}
        <div className="flex items-center gap-2">
          <SearchField
            aria-label={b.group.searchToAdd}
            containerClassName="min-w-0 flex-1"
            inputClassName="w-full"
            inputRef={search}
            onChange={setQuery}
            placeholder={b.group.searchToAddPlaceholder}
            value={query}
          />
          {machines.size > 1 && (
            <Select onValueChange={setMachine} value={scope}>
              <SelectTrigger aria-label={b.roster.allGateways} className="h-8 max-w-[45%] rounded-md">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">{b.roster.allGateways}</SelectItem>
                {Array.from(machines, ([id, { label, count }]) => (
                  <SelectItem key={id} value={id}>
                    {label} ({count})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
          <span aria-live="polite" className="shrink-0 text-xs text-(--ui-text-secondary) tabular-nums">
            {selected.length} / {GROUP_CHAT_MAX_MEMBERS}
          </span>
        </div>
        <GroupPickedRow allMeta={allMeta} onRemove={bot => select(bot, false)} portal={portal} selected={selected} />
        <div className="max-h-64 min-h-0 overflow-y-auto overscroll-contain">
          <div className="grid gap-0.5 pr-2">
            {visible.length ? (
              visible.map(bot => {
                const meta = botRosterMeta(bot, allMeta)
                const { shape, color, image } = botAppearance(bot.name, meta)
                const isChecked = Boolean(checked[botRosterKey(bot)])
                const disabled = !isChecked && atCap
                const currentGroups = botGroups(meta)

                return (
                  <label
                    className={cn(
                      'flex min-w-0 cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 transition-colors hover:bg-(--chrome-action-hover)',
                      disabled && 'cursor-not-allowed opacity-50'
                    )}
                    key={botRosterKey(bot)}
                  >
                    <BotBadge
                      color={avatarColor(color, bot.name)}
                      image={image && !isBackfilledFacePng(image) ? image : null}
                      name={bot.name}
                      shape={shape}
                      size={24}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs text-foreground">{displayName(bot, meta)}</div>
                      <div className="truncate text-[0.625rem] text-(--ui-text-quaternary)">
                        {currentGroups.length
                          ? `@${botHandle(bot.name, bot)} · ${b.group.memberGroups(currentGroups.map(group => `“${group}”`).join(', '))}`
                          : `@${botHandle(bot.name, bot)}`}
                      </div>
                    </div>
                    {(machines.size > 1 || !botOnConnection(bot, connectionId)) && (
                      <Badge className="shrink-0 rounded-full px-1.5 text-[0.625rem]" data-device-badge variant="muted">
                        {machineName(bot)}
                      </Badge>
                    )}
                    <Checkbox
                      checked={isChecked}
                      disabled={disabled}
                      onCheckedChange={value => select(bot, Boolean(value))}
                    />
                  </label>
                )
              })
            ) : (
              <GroupPickerEmpty
                allMeta={allMeta}
                connectionId={connectionId}
                portal={portal}
                query={query.trim()}
                roster={roster.filter(inScope)}
                selectable={candidates}
              />
            )}
            {/* The redesign names the agents it leaves out, so "Pick 2" never hides why only one is offered. */}
            {portal && visible.length > 0 && unseated.length > 0 && (
              <GroupPickerUnseated
                allMeta={allMeta}
                bots={unseated}
                connectionId={connectionId}
                lead={b.group.cannotJoinHere}
              />
            )}
          </div>
        </div>
        <div className="grid gap-2">
          <form
            onSubmit={event => {
              event.preventDefault()
              create()
            }}
          >
            <Input
              aria-label={b.group.nameLabel}
              maxLength={64}
              onChange={event => {
                setName(event.target.value)
                newDraft()
              }}
              placeholder={placeholder}
              value={name}
            />
          </form>
        </div>
        {notice && (
          <p className="text-xs text-(--ui-text-secondary)" role="status">
            {notice}
          </p>
        )}
        <DialogFooter>
          <Button onClick={onClose} variant="secondary">
            {t.common.cancel}
          </Button>
          <Button
            disabled={!canCreate}
            onClick={create}
          >{`${b.group.createAction}${selected.length ? ` (${selected.length})` : ''}`}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

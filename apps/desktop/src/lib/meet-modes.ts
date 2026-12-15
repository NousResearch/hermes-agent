/**
 * Meeting-notes modes for the Meet menu: what this machine can offer, where
 * each mode sends what it hears, what it needs, and why a mode is off.
 *
 * Pure: the backend inventory (installed capture plugins and whether local
 * transcription is guaranteed) comes in, rows come out. Nothing here opens a
 * mic, installs a plugin, enables a provider or sends anything.
 *
 * Privacy defaults are fixed here, not configurable from the menu: a joining
 * bot and cloud transcription are never offered as a start route. The mic
 * route is a plain in-memory recording on this device (no transcription, no
 * upload, no inference), so it does not depend on speech-to-text at all: it
 * is on only when an in-memory recorder is wired. Typed notes are always
 * available.
 */

export type MeetModeId = 'typed-notes' | 'local-mic' | 'local-call' | 'cloud-transcription' | 'joining-bot'

export type MeetDestination = 'this-device' | 'external-service' | 'meeting-participants'

export type MeetPermission = 'microphone' | 'system-audio' | 'meeting-admission' | 'external-account'

export type MeetUnavailableReason =
  | 'no-local-recorder'
  | 'no-call-capture-plugin'
  | 'call-capture-in-plugin'
  | 'cloud-off-by-default'
  | 'bot-off-by-default'

/** Backend inventory. `null` = the backend has not answered (or predates it). */
export interface MeetInventory {
  /** Local transcription the backend can guarantee for THIS profile right now. */
  localTranscription?: {
    guaranteed: boolean
    provider?: string
    /** Where the built-in route's audio is transcribed. `gateway` = the Hermes
     *  gateway's own Whisper: hosted from this device's view, never on-device. */
    where?: MeetTranscriptionWhere
  } | null
  /** Installed meeting plugins. Never installed from here. */
  plugins?: readonly MeetPluginInfo[]
}

export type MeetTranscriptionWhere = 'on-device' | 'gateway' | 'hosted' | 'unknown'

export interface MeetPluginInfo {
  id: string
  name: string
  installed: boolean
  modes: readonly MeetModeId[]
  /** Where the plugin's own route sends what it hears, from the backend's
   *  reported destinations. Absent = not reported: never treated as local. */
  destination?: MeetDestination
}

export interface MeetModeRow {
  id: MeetModeId
  available: boolean
  destination: MeetDestination
  permissions: readonly MeetPermission[]
  /** Installed provider/plugin this mode would reuse, if any. */
  provider: null | string
  reason: MeetUnavailableReason | null
}

const DESTINATION: Record<MeetModeId, MeetDestination> = {
  'typed-notes': 'this-device',
  'local-mic': 'this-device',
  'local-call': 'this-device',
  'cloud-transcription': 'external-service',
  'joining-bot': 'meeting-participants'
}

const PERMISSIONS: Record<MeetModeId, readonly MeetPermission[]> = {
  'typed-notes': [],
  'local-mic': ['microphone'],
  'local-call': ['microphone', 'system-audio'],
  'cloud-transcription': ['microphone', 'external-account'],
  'joining-bot': ['meeting-admission', 'external-account']
}

export const MEET_MODE_ORDER: readonly MeetModeId[] = [
  'typed-notes',
  'local-mic',
  'local-call',
  'cloud-transcription',
  'joining-bot'
]

function installedPlugin(inventory: MeetInventory | null, mode: MeetModeId): MeetPluginInfo | undefined {
  return inventory?.plugins?.find(p => p.installed && p.modes.includes(mode))
}

/** A row a plugin would run carries the plugin's own destination: the fixed
 *  per-mode value describes Hermes' route, not a hosted plugin's. */
function rowDestination(id: MeetModeId, plugin: MeetPluginInfo | undefined): MeetDestination {
  if (!plugin || id !== 'local-call') {
    return DESTINATION[id]
  }

  return plugin.destination ?? 'external-service'
}

function rowState(
  id: MeetModeId,
  inventory: MeetInventory | null,
  recorderWired: boolean
): Pick<MeetModeRow, 'available' | 'provider' | 'reason'> {
  const provider = installedPlugin(inventory, id)?.name ?? null

  switch (id) {
    case 'typed-notes':
      return { available: true, provider: null, reason: null }
    case 'local-mic':
      // A recording kept in memory, never transcribed or sent: speech-to-text
      // (local, gateway or hosted) has no say here. Off until a recorder is wired.
      return recorderWired
        ? { available: true, provider: null, reason: null }
        : { available: false, provider: null, reason: 'no-local-recorder' }
    case 'local-call':
      // Remote-participant audio is a plugin's job; this menu never starts it.
      return { available: false, provider, reason: provider ? 'call-capture-in-plugin' : 'no-call-capture-plugin' }
    case 'cloud-transcription':
      return { available: false, provider, reason: 'cloud-off-by-default' }
    case 'joining-bot':
      return { available: false, provider, reason: 'bot-off-by-default' }
  }
}

export function buildMeetModes(inventory: MeetInventory | null, recorderWired = false): MeetModeRow[] {
  return MEET_MODE_ORDER.map(id => ({
    id,
    destination: rowDestination(id, installedPlugin(inventory, id)),
    permissions: PERMISSIONS[id],
    ...rowState(id, inventory, recorderWired)
  }))
}

/** Route object from `GET /api/meetings/routes` (schema 1), the fields read here. */
export interface MeetRoutesResponse {
  ok?: boolean
  schema?: number
  local_stt?: { provider?: string; private?: boolean } | null
  routes?: ReadonlyArray<{
    id: string
    source?: string
    title?: string
    installed?: boolean
    available?: boolean
    modes?: readonly string[]
    joins_call?: boolean
    captures_system_audio?: boolean
    /** `unknown` covers local_command / custom STT the backend cannot classify. */
    destinations?: ReadonlyArray<{ id: string; label?: string; kind: 'local' | 'hosted' | 'unknown' }>
  }>
}

const BUILTIN_ROUTE_ID = 'builtin:local-dictation'

type MeetRouteDestinations = NonNullable<MeetRoutesResponse['routes']>[number]['destinations']

/** On this device only when every reported destination is local; a hosted or
 *  unknown one, or none reported, means it leaves the device. */
function pluginDestination(destinations: MeetRouteDestinations): MeetDestination {
  return destinations?.length && destinations.every(d => d.kind === 'local') ? 'this-device' : 'external-service'
}

/** Built-in route destination → where it transcribes. Only `local_stt` of kind
 *  `local` is on-device; `gateway_stt` is the gateway's Whisper (hosted). */
function builtinTranscriptionWhere(response: MeetRoutesResponse): MeetTranscriptionWhere {
  const destination = response.routes?.find(route => route.id === BUILTIN_ROUTE_ID)?.destinations?.[0]

  if (!destination) {
    return 'unknown'
  }

  if (destination.id === 'gateway_stt') {
    return 'gateway'
  }

  if (destination.kind === 'hosted') {
    return 'hosted'
  }

  return destination.id === 'local_stt' && destination.kind === 'local' ? 'on-device' : 'unknown'
}

/**
 * Backend routes → inventory. Only `local_stt.private === true` (built-in
 * local Whisper on the same device) counts as guaranteed-local; catalog
 * routes are named as providers only when installed AND available, and are
 * never treated as private. `available` is NOT permission or recording
 * readiness (the backend probes neither): it only names a provider on a row
 * that stays disabled here. An unknown schema yields `null` (everything off).
 */
export function meetInventoryFromRoutes(
  response: MeetRoutesResponse | null,
  /** True only when THIS Desktop talks to a gateway on this machine. A remote
   *  gateway behind its own loopback proxy reports `private: true` about its
   *  own host, which says nothing about this device. */
  clientIsLocal: boolean
): MeetInventory | null {
  if (!response || response.ok !== true || response.schema !== 1) {
    return null
  }

  const plugins = (response.routes ?? [])
    .filter(route => route.source === 'catalog' && route.installed === true && route.available === true)
    .map(route => {
      const modes = route.modes ?? []
      const mapped: MeetModeId[] = []

      if (modes.includes('local_capture') && route.captures_system_audio === true) {
        mapped.push('local-call')
      }

      if (modes.includes('hosted_processing') || modes.includes('hosted_import')) {
        mapped.push('cloud-transcription')
      }

      if (modes.includes('joining_bot') || route.joins_call === true) {
        mapped.push('joining-bot')
      }

      return {
        id: route.id,
        name: route.title || route.id,
        installed: true,
        modes: mapped,
        destination: pluginDestination(route.destinations)
      }
    })

  const where = builtinTranscriptionWhere(response)

  return {
    localTranscription: {
      // All three must agree: the backend says private, its built-in route
      // transcribes on-device, and this Desktop is on that same machine.
      guaranteed: clientIsLocal && where === 'on-device' && response.local_stt?.private === true,
      provider: response.local_stt?.provider,
      // A remote client's "on-device" is the gateway's device, not this one.
      where: where === 'on-device' && !clientIsLocal ? 'gateway' : where
    },
    plugins
  }
}

/** Where the people in the conversation are. Only `in-room` may start notes. */
export type MeetSetting = 'in-room' | 'remote' | 'unsure'

/** Who owned the notes when consent was given, and which route captures them. */
export interface MeetConsentSnapshot {
  owner: string
  mode: MeetModeId
  provider: null | string
}

export type MeetStartRefusal =
  | 'no-consent'
  | 'not-in-room'
  | 'mode-unavailable'
  | 'owner-changed'
  | 'provider-changed'
  | 'audio-not-ready'

/**
 * The one gate every start passes through: an explicit in-room answer, a
 * consent given in THIS dialog session, an available mode, and the same owner
 * and provider as when consent was given. Any drift refuses; nothing retries.
 */
export function meetStartRefusal(input: {
  consent: MeetConsentSnapshot | null
  current: { owner: string; row: MeetModeRow | undefined }
  setting: MeetSetting | null
  /** Readiness card's `canStart`. Gates audio capture only, never typed notes. */
  audioReady?: boolean
}): MeetStartRefusal | null {
  const { audioReady = false, consent, current, setting } = input

  if (setting !== 'in-room') {
    return 'not-in-room'
  }

  if (!consent) {
    return 'no-consent'
  }

  if (!current.row || !current.row.available || current.row.id !== consent.mode) {
    return 'mode-unavailable'
  }

  if (current.owner !== consent.owner) {
    return 'owner-changed'
  }

  if ((current.row.provider ?? null) !== consent.provider) {
    return 'provider-changed'
  }

  if (consent.mode !== 'typed-notes' && !audioReady) {
    return 'audio-not-ready'
  }

  return null
}

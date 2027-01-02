import type { ConnectorAccountRow } from '@hermes/shared'

import type { McpToolsFilter } from '@/lib/mcp-tool-filter'

export type ConnectorAuthType = 'apiKey' | 'none' | 'oauth'

export type ConnectorResidency = 'hosted' | 'local'

export type LocalServerStatus = 'error' | 'needs-auth' | 'off' | 'ok' | 'probing' | 'unknown'

/** One hosted account; `disabled` marks an account a reconnect replaced. */
export type AccountRow = ConnectorAccountRow

export interface HostedConnectorInput {
  accountLabel?: string
  /** The app's live accounts, active first, then newest. */
  accounts?: readonly AccountRow[]
  connected: boolean
  connectedAt?: string
  connectionStatus?: string
  description?: string
  disabledTools?: readonly string[]
  enabled: boolean
  inCatalog?: boolean
  orgLocked?: boolean
  /** Accounts a reconnect replaced: listed, never counted, never offered for reconnect. */
  retiredAccounts?: readonly AccountRow[]
  slug: string
  statusReason?: string
  toolsOff?: number
}

export interface LocalServerInput {
  authType?: ConnectorAuthType
  canAuthenticate?: boolean
  enabled: boolean
  name: string
  plugin?: string
  status: LocalServerStatus
  target: string
  title?: string
  toolsFilter?: McpToolsFilter
  toolsOn?: number
  toolsTotal?: number
  unused?: boolean
}

export interface ToolInput {
  categories: string[]
  deprecated: boolean
  description: string
  facet: string
  hints: string[]
  name: string
  slug: string
}

export type ConnectorState = 'available' | 'broken' | 'connected' | 'connecting' | 'expired' | 'off' | 'unknown'

export type ConnectorOffBy = 'me' | 'org'

export type ConnectorStateWord =
  | 'accessExpired'
  | 'available'
  | 'connected'
  | 'connecting'
  | 'connectionUnknown'
  | 'couldNotConnect'
  | 'offByYourOrganisation'
  | 'offForYou'
  | 'serverConnecting'
  | 'serverError'
  | 'serverNeedsAuth'
  | 'serverOff'
  | 'serverOn'
  | 'serverOnUnused'

export type ConnectorFactKey = 'tools' | 'toolsOff' | 'toolsOn' | 'toolsSomeOn'

export interface ConnectorFact {
  count: number
  key: ConnectorFactKey
  on?: number
}

export interface ConnectorReason {
  key: 'finishSignIn' | 'reconnect' | 'serverError' | 'serverNeedsAuth'
  text?: string
}

export type ConnectorVerb =
  'authenticate' | 'connect' | 'openLogs' | 'reconnect' | 'stopWaiting' | 'tryAgain' | 'turnBackOn'

export interface ConnectorWayHosted {
  accountLabel?: string
  accounts: readonly AccountRow[]
  connected: boolean
  connectedAt?: string
  disabledTools?: readonly string[]
  fact?: ConnectorFact
  offBy?: ConnectorOffBy
  reason?: ConnectorReason
  retiredAccounts: readonly AccountRow[]
  state: ConnectorState
  verb?: ConnectorVerb
}

export interface ConnectorWayLocal {
  authType?: ConnectorAuthType
  canAuthenticate?: boolean
  fact?: ConnectorFact
  plugin?: string
  reason?: ConnectorReason
  serverEnabled?: boolean
  serverName?: string
  state: ConnectorState
  target?: string
  toolsFilter?: McpToolsFilter
  unused?: boolean
  verb?: ConnectorVerb
}

export type ConnectorWays = { hosted: ConnectorWayHosted; local: null } | { hosted: null; local: ConnectorWayLocal }

export interface ConnectorCardModel {
  description?: string
  fact?: ConnectorFact
  inCatalog: boolean
  name: string
  offBy?: ConnectorOffBy
  plugin?: string
  /** The model provider this app signs into (`openai-codex` for ChatGPT): its sign-in and sign-out are the
   *  Providers page's, and it lists no tools. */
  provider?: string
  reason?: ConnectorReason
  residency: ConnectorResidency
  slug: string
  state: ConnectorState
  stateWord: ConnectorStateWord
  verb?: ConnectorVerb
  ways: ConnectorWays
}

export type ConnectorGroupId = 'available' | 'connected' | 'local' | 'off'

export interface ConnectorGroupModel {
  cards: ConnectorCardModel[]
  id: ConnectorGroupId
}

export type ConnectorSegmentId = 'all' | ConnectorGroupId

export interface ConnectorSegmentModel {
  count: number
  id: ConnectorSegmentId
}

/** Where an app runs, as the classic page's Source filter names it. */
export type ConnectorSourceId = 'managed' | 'device'

export interface ConnectorsFilter {
  query: string
  segment: ConnectorSegmentId
  /** Classic page: categories picked in the filter bar (none picked means every category). */
  categories?: readonly string[]
  /** Classic page: sources picked in the filter bar (none picked means both). */
  sources?: readonly ConnectorSourceId[]
}

export interface ConnectorPageModel {
  groups: ConnectorGroupModel[]
  hiddenMatches: number
  segment: ConnectorSegmentId
  segments: ConnectorSegmentModel[]
}

export type HostedPhase = 'failed' | 'loading' | 'ready' | 'signedOut' | 'unavailable'

export interface ToolRowModel {
  categories: string[]
  deprecated: boolean
  description: string
  facet: string
  hints: string[]
  lockedBy: 'org' | null
  name: string
  on: boolean
  slug: string
}

export interface ToolsFilter {
  category: null | string
  facet: null | string
  hint: null | string
  query: string
  showDeprecated: boolean
}

export type ToolsEditorPhase =
  'conflict' | 'gone' | 'loading' | 'needsAuth' | 'off' | 'ready' | 'saving' | 'signedOut' | 'unavailable'

export type ToolsEditorStatus = Extract<
  ToolsEditorPhase,
  'gone' | 'loading' | 'needsAuth' | 'off' | 'signedOut' | 'unavailable'
>

export interface FacetSummaryRow {
  facet: string
  locked: boolean
  on: number
  switchState: 'mixed' | 'off' | 'on'
  total: number
}

export interface ToolsEditorCounts {
  backOn: number
  off: number
}

export type QuickActionId = 'everything-on' | 'no-destructive' | 'read-only'

export interface QuickAction {
  facets: readonly string[]
  id: QuickActionId
}

export interface ConflictDifference {
  theyOn: number
  theyOff: number
}

import { randomUuid } from '@hermes/shared'

import { isBrowserHostedDesktop } from '@/lib/platform'
import type { InterfaceMode } from '@/store/interface-mode'

import type { ConnectedProviderCountBucket, ModelPickerFilterState, ModelPickerSort } from './filter-state'
import { connectedProviderCountBucket } from './filter-state'

export const WEB_TELEMETRY_SCHEMA_VERSION = 1 as const
export const MODEL_PICKER_SEARCH_DEBOUNCE_MS = 500

export type PickerInputMethod = 'keyboard' | 'pointer' | 'touch' | 'unknown'

export type WebTelemetryEventName =
  | 'coding_mode_banner_action'
  | 'coding_mode_banner_shown'
  | 'interface_mode_changed'
  | 'interface_mode_observed'
  | 'interface_mode_settings_viewed'
  | 'model_picker_closed'
  | 'model_picker_control_activated'
  | 'model_picker_filter_changed'
  | 'model_picker_help_shown'
  | 'model_picker_model_selection'
  | 'model_picker_opened'
  | 'model_picker_search_completed'

export interface ModelPickerFilterSnapshot {
  favorites_only: boolean
  provider_scope: 'all' | 'specific'
  sort: ModelPickerSort
}

export interface WebTelemetryEventBase {
  analytics_account_id?: string
  app_version: string
  connected_provider_count_bucket: ConnectedProviderCountBucket
  effective_mode: InterfaceMode
  event_id: string
  filter_snapshot?: ModelPickerFilterSnapshot
  input_method: PickerInputMethod
  mode_scope_id: string
  occurred_at: string
  persisted_mode: InterfaceMode
  picker_open_id?: string
  schema_version: typeof WEB_TELEMETRY_SCHEMA_VERSION
  surface: 'web'
  ui_version: string
  web_session_id: string
}

export type ModelPickerControl = 'bench_link' | 'filter' | 'help' | 'provider_selector'
export type SearchMatchType = 'contains' | 'exact' | 'none' | 'prefix'
export type SearchLengthBucket = '0' | '1-2' | '3-5' | '6-10' | '11+'
export type ResultCountBucket = '0' | '1-3' | '11+' | '4-10'
export type SelectionPhase = 'accepted' | 'attempt' | 'cancelled' | 'failed'
export type PickerCloseVia = 'escape' | 'outside' | 'selection' | 'programmatic'

export type WebTelemetryEvent =
  | (WebTelemetryEventBase & {
      control: ModelPickerControl
      help_open_id?: string
      name: 'model_picker_control_activated'
    })
  | (WebTelemetryEventBase & {
      changed_keys: Array<'favorites_only' | 'provider' | 'sort'>
      name: 'model_picker_filter_changed'
    })
  | (WebTelemetryEventBase & {
      help_open_id: string
      name: 'model_picker_help_shown'
      trigger: 'click' | 'focus' | 'hover' | 'touch'
    })
  | (WebTelemetryEventBase & {
      duration_ms_bucket: '1s_to5s' | '5s_to30s' | 'gte30s' | 'lt1s'
      had_search: boolean
      name: 'model_picker_closed'
      via: PickerCloseVia
    })
  | (WebTelemetryEventBase & {
      name: 'model_picker_model_selection'
      phase: SelectionPhase
    })
  | (WebTelemetryEventBase & {
      name: 'model_picker_opened'
    })
  | (WebTelemetryEventBase & {
      length_bucket: SearchLengthBucket
      match_type: SearchMatchType
      name: 'model_picker_search_completed'
      result_count_bucket: ResultCountBucket
    })
  | (WebTelemetryEventBase & {
      banner_id: string
      name: 'coding_mode_banner_shown'
    })
  | (WebTelemetryEventBase & {
      action: 'dismiss' | 'enable' | 'learn_more'
      banner_id: string
      name: 'coding_mode_banner_action'
    })
  | (WebTelemetryEventBase & {
      name: 'interface_mode_settings_viewed'
      source: 'command' | 'settings'
    })
  | (WebTelemetryEventBase & {
      changed: boolean
      name: 'interface_mode_changed'
      next_mode: InterfaceMode
      previous_mode: InterfaceMode
      source: 'hydration' | 'preview' | 'user'
    })
  | (WebTelemetryEventBase & {
      mode: InterfaceMode
      name: 'interface_mode_observed'
    })

export type WebTelemetrySink = (event: WebTelemetryEvent) => void

export interface WebTelemetryContext {
  analytics_account_id?: string
  app_version: string
  effective_mode: InterfaceMode
  mode_scope_id: string
  persisted_mode: InterfaceMode
  ui_version: string
}

export interface PickerIdentity {
  inputMethod?: PickerInputMethod
  pickerOpenId: string
}

export interface PickerTelemetryContext extends PickerIdentity {
  filterState: ModelPickerFilterState
}

const context: WebTelemetryContext = {
  app_version: 'unknown',
  effective_mode: 'advanced',
  mode_scope_id: 'default',
  persisted_mode: 'advanced',
  ui_version: 'unknown'
}

let sink: WebTelemetrySink | null = null
let consent: boolean | null = null
let consentSource: (() => boolean) | null = null
let connectedProviders: ConnectedProviderCountBucket = '0'
const webSessionId = randomId()
let searchTimer: ReturnType<typeof setTimeout> | null = null
const openedPickers = new Set<string>()
const closedPickers = new Set<string>()
const shownHelp = new Set<string>()
const observedModes = new Set<string>()

function randomId(): string {
  return randomUuid()
}

/** QA tooling, a future backend transport, or the host's consent coordinator. */
export function setWebTelemetrySink(next: WebTelemetrySink | null): void {
  sink = next
}

/**
 * Explicit analytics consent for the web surface. `null` defers to the source
 * the hosting wires; absent both, nothing is emitted. Opting out clears the
 * pending debounce so no timer survives the decision.
 */
export function setWebTelemetryConsent(allowed: boolean | null): void {
  consent = allowed

  if (webTelemetryEnabled() === false) {
    cancelModelPickerSearchCompleted()
  }
}

/** Let the hosting read the same consent switch its Privacy UI writes. */
export function setWebTelemetryConsentSource(source: (() => boolean) | null): void {
  consentSource = source
}

export function configureWebTelemetry(next: Partial<WebTelemetryContext>): void {
  Object.assign(context, next)
}

export function webTelemetryEnabled(): boolean {
  if (!isBrowserHostedDesktop()) {
    return false
  }

  return (consent ?? consentSource?.() ?? false) === true
}

export function setWebTelemetryProviderCount(count: number): void {
  connectedProviders = connectedProviderCountBucket(count)
}

function snapshot(state: ModelPickerFilterState): ModelPickerFilterSnapshot {
  return {
    favorites_only: state.favoritesOnly,
    provider_scope: state.providerId === null ? 'all' : 'specific',
    sort: state.sort
  }
}

function emit(name: WebTelemetryEventName, payload: Record<string, unknown>): boolean {
  if (!webTelemetryEnabled() || !sink) {
    return false
  }

  sink({
    ...context,
    app_version: context.app_version,
    analytics_account_id: context.analytics_account_id,
    connected_provider_count_bucket: connectedProviders,
    effective_mode: context.effective_mode,
    event_id: randomId(),
    input_method: (payload.input_method as PickerInputMethod | undefined) ?? 'unknown',
    mode_scope_id: context.mode_scope_id,
    name,
    occurred_at: new Date().toISOString(),
    persisted_mode: context.persisted_mode,
    schema_version: WEB_TELEMETRY_SCHEMA_VERSION,
    surface: 'web',
    ui_version: context.ui_version,
    web_session_id: webSessionId,
    ...payload
  } as WebTelemetryEvent)

  return true
}

export function trackModelPickerOpened({ filterState, inputMethod = 'unknown', pickerOpenId }: PickerTelemetryContext): boolean {
  if (openedPickers.has(pickerOpenId)) {
    return false
  }

  openedPickers.add(pickerOpenId)

  return emit('model_picker_opened', {
    filter_snapshot: snapshot(filterState),
    input_method: inputMethod,
    picker_open_id: pickerOpenId
  })
}

/** Explicit activations only. Hover and mousemove never reach this helper. */
export function trackModelPickerControlActivated({
  control,
  helpOpenId,
  inputMethod = 'unknown',
  pickerOpenId
}: PickerIdentity & { control: ModelPickerControl; helpOpenId?: string }): boolean {
  return emit('model_picker_control_activated', {
    control,
    help_open_id: helpOpenId,
    input_method: inputMethod,
    picker_open_id: pickerOpenId
  })
}

export function trackModelPickerFilterChanged({
  inputMethod = 'unknown',
  next,
  pickerOpenId,
  previous
}: PickerIdentity & {
  next: ModelPickerFilterState
  previous: ModelPickerFilterState
}): boolean {
  const before = snapshot(previous)
  const after = snapshot(next)
  const changed: Array<'favorites_only' | 'provider' | 'sort'> = []

  if (before.provider_scope !== after.provider_scope) {
    changed.push('provider')
  }

  if (before.favorites_only !== after.favorites_only) {
    changed.push('favorites_only')
  }

  if (before.sort !== after.sort) {
    changed.push('sort')
  }

  if (changed.length === 0) {
    return false
  }

  return emit('model_picker_filter_changed', {
    changed_keys: changed,
    filter_snapshot: after,
    input_method: inputMethod,
    picker_open_id: pickerOpenId
  })
}

export function searchLengthBucket(length: number): SearchLengthBucket {
  if (length <= 0) {
    return '0'
  }

  if (length <= 2) {
    return '1-2'
  }

  if (length <= 5) {
    return '3-5'
  }

  return length <= 10 ? '6-10' : '11+'
}

export function resultCountBucket(count: number): ResultCountBucket {
  if (count <= 0) {
    return '0'
  }

  if (count <= 3) {
    return '1-3'
  }

  return count <= 10 ? '4-10' : '11+'
}

/**
 * The only search event the pipeline accepts. It takes bucket enums and a
 * match classification, NEVER the query: raw text has no way into the payload.
 * 500ms of quiet after the last keystroke emits one completion.
 */
export function scheduleModelPickerSearchCompleted({
  inputMethod = 'unknown',
  lengthBucket,
  matchType,
  pickerOpenId,
  resultCountBucket: countBucket
}: {
  inputMethod?: PickerInputMethod
  lengthBucket: SearchLengthBucket
  matchType: SearchMatchType
  pickerOpenId: string
  resultCountBucket: ResultCountBucket
}): void {
  cancelModelPickerSearchCompleted()
  searchTimer = setTimeout(() => {
    searchTimer = null
    emit('model_picker_search_completed', {
      input_method: inputMethod,
      length_bucket: lengthBucket,
      match_type: matchType,
      picker_open_id: pickerOpenId,
      result_count_bucket: countBucket
    })
  }, MODEL_PICKER_SEARCH_DEBOUNCE_MS)
}

export function cancelModelPickerSearchCompleted(): void {
  if (searchTimer !== null) {
    clearTimeout(searchTimer)
    searchTimer = null
  }
}

/** Flush a pending completion immediately (unmount, close). */
export function flushModelPickerSearchCompleted(): void {
  if (searchTimer !== null) {
    clearTimeout(searchTimer)
    searchTimer = null
  }
}

export function trackModelPickerModelSelection({
  inputMethod = 'unknown',
  phase,
  pickerOpenId
}: {
  inputMethod?: PickerInputMethod
  phase: SelectionPhase
  pickerOpenId: string
}): boolean {
  return emit('model_picker_model_selection', {
    input_method: inputMethod,
    phase,
    picker_open_id: pickerOpenId
  })
}

export function trackModelPickerClosed({
  durationMs,
  filterState,
  hadSearch,
  inputMethod = 'unknown',
  pickerOpenId,
  via
}: PickerTelemetryContext & {
  durationMs: number
  hadSearch: boolean
  pickerOpenId: string
  via: PickerCloseVia
}): boolean {
  if (closedPickers.has(pickerOpenId)) {
    return false
  }

  closedPickers.add(pickerOpenId)

  const durationMsBucket =
    durationMs < 1_000 ? 'lt1s' : durationMs < 5_000 ? '1s_to5s' : durationMs < 30_000 ? '5s_to30s' : 'gte30s'

  return emit('model_picker_closed', {
    duration_ms_bucket: durationMsBucket,
    filter_snapshot: snapshot(filterState),
    had_search: hadSearch,
    input_method: inputMethod,
    picker_open_id: pickerOpenId,
    via
  })
}

/** One help_shown per help_open_id, even when hover promotes to focus to click. */
export function trackModelPickerHelpShown({
  helpOpenId,
  inputMethod,
  pickerOpenId,
  trigger
}: {
  helpOpenId: string
  inputMethod: PickerInputMethod
  pickerOpenId: string
  trigger: 'click' | 'focus' | 'hover' | 'touch'
}): boolean {
  if (shownHelp.has(helpOpenId)) {
    return false
  }

  shownHelp.add(helpOpenId)

  return emit('model_picker_help_shown', {
    help_open_id: helpOpenId,
    input_method: inputMethod,
    picker_open_id: pickerOpenId,
    trigger
  })
}

export function trackCodingModeBannerShown(bannerId: string, inputMethod: PickerInputMethod = 'unknown'): boolean {
  return emit('coding_mode_banner_shown', { banner_id: bannerId, input_method: inputMethod })
}

export function trackCodingModeBannerAction(
  bannerId: string,
  action: 'dismiss' | 'enable' | 'learn_more',
  inputMethod: PickerInputMethod = 'unknown'
): boolean {
  return emit('coding_mode_banner_action', { action, banner_id: bannerId, input_method: inputMethod })
}

export function trackInterfaceModeSettingsViewed(source: 'command' | 'settings'): boolean {
  return emit('interface_mode_settings_viewed', { source })
}

/**
 * Stores a real user change only. Hydration, same-value writes, and the
 * developer-view preview are reported as `changed: false` and emit nothing.
 */
export function trackInterfaceModeChanged({
  modeScopeId = context.mode_scope_id,
  nextMode,
  previousMode,
  source
}: {
  modeScopeId?: string
  nextMode: InterfaceMode
  previousMode: InterfaceMode
  source: 'hydration' | 'preview' | 'user'
}): boolean {
  const changed = source === 'user' && previousMode !== nextMode

  if (!changed) {
    return false
  }

  return emit('interface_mode_changed', {
    changed,
    mode_scope_id: modeScopeId,
    next_mode: nextMode,
    previous_mode: previousMode,
    source
  })
}

/** Once per scope + mode, so a re-render cannot inflate the observation. */
export function trackInterfaceModeObserved(mode: InterfaceMode, modeScopeId = context.mode_scope_id): boolean {
  const key = `${modeScopeId}|${mode}`

  if (observedModes.has(key)) {
    return false
  }

  observedModes.add(key)

  return emit('interface_mode_observed', { mode, mode_scope_id: modeScopeId })
}

/** Tests and session teardown only. */
export function resetWebTelemetry(): void {
  cancelModelPickerSearchCompleted()
  openedPickers.clear()
  closedPickers.clear()
  shownHelp.clear()
  observedModes.clear()
  sink = null
  consent = null
  consentSource = null
  connectedProviders = '0'
  Object.assign(context, {
    analytics_account_id: undefined,
    app_version: 'unknown',
    effective_mode: 'advanced',
    mode_scope_id: 'default',
    persisted_mode: 'advanced',
    ui_version: 'unknown'
  })
}

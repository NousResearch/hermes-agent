import { useStore } from '@nanostores/react'
import { type ReactNode, type RefObject, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import {
  activateCustomEndpoint,
  deleteCustomEndpoint,
  getCustomEndpoints,
  saveCustomEndpoint,
  validateCustomEndpoint
} from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Globe, Loader2, Plus, Save, Trash2, Zap } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import type {
  CustomEndpoint,
  CustomEndpointApiMode,
  CustomEndpointModelDetail,
  CustomEndpointUpdate
} from '@/types/hermes'

import { ComboboxInput } from './combobox-input'
import { EmptyState, Pill, SectionHeading, SettingsContent, SettingsSkeleton } from './primitives'
import { SettingsProfileScope, useCredentialScope } from './profile-scope'
import { SettingsCard, SettingsGroup, SettingsOverview } from './settings-card'
import { useUnsavedProviderEdits } from './unsaved-provider-edits'

interface CustomEndpointsSettingsProps {
  /** The standalone Providers page's sub-view switcher (Portal only). */
  header?: ReactNode
  onConfigSaved?: () => void
  onMainModelChanged?: (provider: string, model: string) => void
}

interface EndpointForm {
  apiKey: string
  apiMode: CustomEndpointApiMode
  baseUrl: string
  contextLength: string
  discoverModels: boolean
  // Context as loaded; an unedited field is not sent, so a save keeps the stored scope.
  loadedContextLength: string
  id: string
  makeDefault: boolean
  model: string
  name: string
}

// Same choices as `hermes model`'s custom-provider setup; '' = runtime auto-detect.
const API_MODE_OPTIONS: readonly { id: CustomEndpointApiMode; label: string }[] = [
  { id: '', label: 'Auto-detect' },
  { id: 'chat_completions', label: 'Chat Completions' },
  { id: 'codex_responses', label: 'Responses API' },
  { id: 'anthropic_messages', label: 'Anthropic Messages' }
]

const EMPTY_FORM: EndpointForm = {
  apiKey: '',
  apiMode: '',
  baseUrl: '',
  contextLength: '',
  discoverModels: true,
  loadedContextLength: '',
  id: '',
  makeDefault: true,
  model: '',
  name: ''
}

function formFromEndpoint(endpoint: CustomEndpoint): EndpointForm {
  const contextLength = endpoint.context_length ? String(endpoint.context_length) : ''

  return {
    apiKey: '',
    apiMode: endpoint.api_mode ?? '',
    baseUrl: endpoint.base_url,
    contextLength,
    discoverModels: endpoint.discover_models,
    id: endpoint.id,
    loadedContextLength: contextLength,
    makeDefault: Boolean(endpoint.is_current),
    model: endpoint.model,
    name: endpoint.name
  }
}

export function toPayload(
  form: EndpointForm,
  models?: string[],
  modelDetails?: CustomEndpointModelDetail[]
): CustomEndpointUpdate {
  const contextLength = Number.parseInt(form.contextLength, 10)
  const contextEdited = form.contextLength.trim() !== form.loadedContextLength

  return {
    id: form.id.trim() || undefined,
    name: form.name.trim(),
    base_url: form.baseUrl.trim(),
    model: form.model.trim(),
    api_key: form.apiKey.trim() || undefined,
    api_mode: form.apiMode,
    // Omitted = unchanged on the wire, so an untouched field never rewrites the stored
    // scope (a per-model pin must not become an endpoint-wide one on a rename). A field
    // the user emptied means "Auto": send an explicit 0 so the writer drops the override.
    context_length: !contextEdited
      ? undefined
      : Number.isFinite(contextLength) && contextLength > 0
        ? contextLength
        : 0,
    discover_models: form.discoverModels,
    make_default: form.makeDefault,
    models: models?.length ? models : undefined,
    model_details: modelDetails?.length ? modelDetails : undefined
  }
}

interface RedesignCustomEndpointsProps {
  activating: null | string
  allModelOptions: string[]
  apiModeOptions: readonly { id: CustomEndpointApiMode; label: string }[]
  canSave: boolean
  deleting: null | string
  /** The saved endpoint whose editor is open; null while adding a new one. */
  editingId: null | string
  endpoints: CustomEndpoint[]
  form: EndpointForm
  header?: ReactNode
  nameInputRef: RefObject<HTMLInputElement | null>
  onActivate: (endpoint: CustomEndpoint) => void
  onDelete: (endpoint: CustomEndpoint) => void
  onFormChange: (update: (current: EndpointForm) => EndpointForm) => void
  onNew: () => void
  onSave: () => void
  onSelect: (endpoint: CustomEndpoint) => void
  onTest: () => void
  saving: boolean
  testing: boolean
}

/** Custom endpoints in the redesign: the saved list and the editor, each on one card. */
function RedesignCustomEndpoints({
  activating,
  allModelOptions,
  apiModeOptions,
  canSave,
  deleting,
  editingId,
  endpoints,
  form,
  header,
  nameInputRef,
  onActivate,
  onDelete,
  onFormChange,
  onNew,
  onSave,
  onSelect,
  onTest,
  saving,
  testing
}: RedesignCustomEndpointsProps) {
  const { t } = useI18n()
  const ce = t.settings.customEndpoints

  return (
    <SettingsContent>
      {header}
      <SettingsProfileScope className="mb-5" />
      <SettingsOverview>
        <SettingsGroup
          action={
            endpoints.length > 0 ? (
              <Button onClick={onNew} size="sm" type="button" variant="outline">
                <Plus />
                {ce.newEndpoint}
              </Button>
            ) : undefined
          }
          meta={`${endpoints.length}`}
          title={ce.title}
        >
          <SettingsCard>
            {endpoints.length ? (
              endpoints.map(endpoint => (
                <div
                  className="portal-row-bleed-hover grid gap-3 global-settings-card-body py-4 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center"
                  data-selected={editingId === endpoint.id ? 'true' : undefined}
                  key={endpoint.id}
                >
                  <button
                    aria-current={editingId === endpoint.id ? 'true' : undefined}
                    className="min-w-0 text-left"
                    onClick={() => onSelect(endpoint)}
                    type="button"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-sm font-medium">{endpoint.name}</span>
                      {endpoint.is_current && (
                        <Pill tone="primary">
                          <Check className="size-3" />
                          {ce.active}
                        </Pill>
                      )}
                      {endpoint.source === 'direct-config' && <Pill>config.yaml</Pill>}
                    </div>
                    <div className="mt-1 truncate font-mono text-[0.7rem] text-muted-foreground">
                      {endpoint.base_url}
                    </div>
                    <div className="mt-1 flex flex-wrap gap-2 text-xs text-muted-foreground">
                      <span>{endpoint.model}</span>
                      {endpoint.has_api_key && <span>{endpoint.api_key_preview ?? ce.apiKeySet}</span>}
                    </div>
                  </button>
                  <div className="flex items-center gap-2 sm:justify-end">
                    <Button
                      disabled={endpoint.is_current || activating === endpoint.id}
                      onClick={() => onActivate(endpoint)}
                      size="sm"
                      variant="outline"
                    >
                      {activating === endpoint.id ? <Loader2 className="animate-spin" /> : <Zap />}
                      {ce.use}
                    </Button>
                    {endpoint.source !== 'direct-config' && (
                      <Button
                        aria-label={t.settings.customEndpoints.deleteEndpoint}
                        className="hover:text-destructive"
                        disabled={deleting === endpoint.id}
                        onClick={() => onDelete(endpoint)}
                        size="icon-sm"
                        variant="ghost"
                      >
                        {deleting === endpoint.id ? <Loader2 className="animate-spin" /> : <Trash2 />}
                      </Button>
                    )}
                  </div>
                </div>
              ))
            ) : (
              <EmptyState
                description={t.settings.customEndpoints.emptyDescription}
                title={t.settings.customEndpoints.emptyTitle}
              />
            )}
          </SettingsCard>
        </SettingsGroup>

        <SettingsGroup title={editingId !== null ? ce.editTitle : ce.addTitle}>
          <SettingsCard>
            <div className="grid gap-3 global-settings-card-body py-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="grid gap-1.5 text-xs text-muted-foreground">
                  {ce.fields.name}
                  <Input
                    onChange={event => onFormChange(current => ({ ...current, name: event.target.value }))}
                    placeholder={t.settings.customEndpoints.namePlaceholder}
                    ref={nameInputRef}
                    value={form.name}
                  />
                </label>
                <label className="grid gap-1.5 text-xs text-muted-foreground">
                  {ce.fields.providerId}
                  <Input
                    onChange={event => onFormChange(current => ({ ...current, id: event.target.value }))}
                    placeholder="axet-proxy"
                    value={form.id}
                  />
                </label>
              </div>
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.endpointUrl}
                <Input
                  onChange={event => onFormChange(current => ({ ...current, baseUrl: event.target.value }))}
                  placeholder="http://127.0.0.1:8081/v1"
                  value={form.baseUrl}
                />
              </label>
              <fieldset className="grid min-w-0 gap-1.5 text-xs text-muted-foreground">
                <legend className="mb-1.5">{ce.apiMode}</legend>
                <SegmentedControl
                  className="w-full max-w-full"
                  onChange={apiMode => onFormChange(current => ({ ...current, apiMode }))}
                  options={apiModeOptions}
                  value={form.apiMode}
                />
              </fieldset>
              <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_12rem]">
                <label className="grid gap-1.5 text-xs text-muted-foreground">
                  {ce.fields.defaultModel}
                  <ComboboxInput
                    onChange={model => onFormChange(current => ({ ...current, model }))}
                    options={allModelOptions}
                    placeholder="gpt-5.4"
                    value={form.model}
                  />
                </label>
                <label className="grid gap-1.5 text-xs text-muted-foreground">
                  {ce.fields.context}
                  <Input
                    inputMode="numeric"
                    onChange={event => onFormChange(current => ({ ...current, contextLength: event.target.value }))}
                    placeholder={t.settings.customEndpoints.contextPlaceholder}
                    value={form.contextLength}
                  />
                </label>
              </div>
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.apiKey}
                <Input
                  onChange={event => onFormChange(current => ({ ...current, apiKey: event.target.value }))}
                  placeholder={editingId !== null ? ce.fields.apiKeyNewPlaceholder : ce.fields.apiKeyPlaceholder}
                  type="password"
                  value={form.apiKey}
                />
              </label>
              <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
                <label className="flex items-center gap-2">
                  <Checkbox
                    checked={form.makeDefault}
                    onCheckedChange={checked =>
                      onFormChange(current => ({ ...current, makeDefault: checked === true }))
                    }
                  />
                  {ce.fields.useNewChats}
                </label>
                <label className="flex items-center gap-2">
                  <Checkbox
                    checked={form.discoverModels}
                    onCheckedChange={checked =>
                      onFormChange(current => ({ ...current, discoverModels: checked === true }))
                    }
                  />
                  {ce.fields.discoverModels}
                </label>
              </div>
              <div className="flex flex-wrap justify-end gap-2">
                {editingId !== null && (
                  <Button className="me-auto" onClick={onNew} type="button" variant="ghost">
                    <Plus />
                    {ce.newEndpoint}
                  </Button>
                )}
                <Button disabled={testing || !form.baseUrl.trim()} onClick={onTest} variant="outline">
                  {testing ? <Loader2 className="animate-spin" /> : <Zap />}
                  {ce.test}
                </Button>
                <Button disabled={saving || !canSave} onClick={onSave}>
                  {saving ? <Loader2 className="animate-spin" /> : <Save />}
                  {ce.save}
                </Button>
              </div>
            </div>
          </SettingsCard>
        </SettingsGroup>
      </SettingsOverview>
    </SettingsContent>
  )
}

export function CustomEndpointsSettings({ header, onConfigSaved, onMainModelChanged }: CustomEndpointsSettingsProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const ce = t.settings.customEndpoints
  const copyRef = useRef(ce)
  copyRef.current = ce

  const apiModeOptions = API_MODE_OPTIONS.map(option =>
    option.id === '' ? { ...option, label: ce.autoDetect } : option
  )

  // Shared settings "Applies to" scope: read/write this profile's endpoints,
  // not whichever Bot is active in the left rail. Undefined follows the
  // active profile (request-shaped — never pass null, which retargets primary).
  const requestedProfile = useStore($settingsRequestProfile)
  const scopeProfile = useCredentialScope(requestedProfile)
  const mounted = useRef(false)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [activating, setActivating] = useState<string | null>(null)
  const [deleting, setDeleting] = useState<string | null>(null)
  const [endpoints, setEndpoints] = useState<CustomEndpoint[]>([])
  const [form, setForm] = useState<EndpointForm>(EMPTY_FORM)
  // The saved endpoint the editor is bound to; null means a new endpoint is being added. Kept
  // separate from `form.id`, which the user may also type for a new endpoint's provider id.
  const [editingId, setEditingId] = useState<string | null>(null)
  const nameInputRef = useRef<HTMLInputElement>(null)
  const [discoveredModels, setDiscoveredModels] = useState<string[]>([])
  // Alias metadata from the last Test; the backend resolves a picked alias to its
  // canonical model + reasoning effort on Save (#93622).
  const [discoveredDetails, setDiscoveredDetails] = useState<CustomEndpointModelDetail[]>([])

  // `makeDefault` alone is no typed text, and activating an endpoint changes it behind the form.
  const { makeDefault: _shown, ...typed } = form
  const saved = endpoints.find(endpoint => endpoint.id === editingId)
  const stored = saved ? formFromEndpoint(saved) : EMPTY_FORM

  useUnsavedProviderEdits(
    !loading && Object.entries(typed).some(([field, value]) => value !== stored[field as keyof EndpointForm])
  )

  async function refresh() {
    const data = await getCustomEndpoints(scopeProfile)

    if (mounted.current) {
      setEndpoints(data.endpoints)
    }
  }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle guard drops stale async completions; it does not mirror an atom
  useEffect(() => {
    let cancelled = false
    mounted.current = true
    setLoading(true)
    setForm(EMPTY_FORM)
    setEditingId(null)
    setDiscoveredModels([])
    setDiscoveredDetails([])
    setEndpoints([])

    async function load() {
      try {
        const data = await getCustomEndpoints(scopeProfile)

        if (cancelled) {
          return
        }

        setEndpoints(data.endpoints)
        const current = data.endpoints.find(endpoint => endpoint.is_current) ?? data.endpoints[0]

        if (current) {
          setEditingId(current.id)
          setForm(formFromEndpoint(current))
          setDiscoveredModels(current.models)
        } else {
          setEditingId(null)
        }
      } catch (err) {
        notifyError(err, copyRef.current.couldNotLoad)
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    void load()

    return () => {
      cancelled = true
      mounted.current = false
    }
  }, [scopeProfile])

  async function handleSave() {
    try {
      setSaving(true)
      const saveForm = editingId && !form.id.trim() ? { ...form, id: editingId } : form
      const response = await saveCustomEndpoint(toPayload(saveForm, discoveredModels, discoveredDetails), scopeProfile)

      if (!mounted.current) {
        return
      }

      setEndpoints(response.endpoints)
      const saved = response.endpoints.find(endpoint => endpoint.id === response.id)

      if (saved) {
        setEditingId(saved.id)
        setForm(formFromEndpoint(saved))
        setDiscoveredModels(saved.models)
      }

      if (saved && saved.is_current) {
        onMainModelChanged?.(saved.id, saved.model)
      }

      triggerHaptic('success')
      onConfigSaved?.()
      notify({ kind: 'success', message: ce.endpointSaved })
    } catch (err) {
      if (mounted.current) {
        notifyError(err, ce.saveFailed)
      }
    } finally {
      if (mounted.current) {
        setSaving(false)
      }
    }
  }

  async function handleValidate() {
    try {
      setTesting(true)
      const response = await validateCustomEndpoint(toPayload(form), scopeProfile)

      if (!mounted.current) {
        return
      }

      setDiscoveredModels(response.models)
      setDiscoveredDetails(response.model_details ?? [])

      if (response.ok) {
        // Persist the URL that actually served /models (e.g. "<root>/v1" when the user typed the
        // bare root): chat POSTs {base_url}/chat/completions verbatim, so saving the typed root
        // would 404 every request even though the test looked green (#65488).
        const resolvedBaseUrl = response.resolved_base_url?.trim()

        if (!form.model && response.models[0]) {
          setForm(current => ({ ...current, model: response.models[0] }))
        }

        if (resolvedBaseUrl && resolvedBaseUrl !== form.baseUrl.trim().replace(/\/+$/, '')) {
          setForm(current => ({ ...current, baseUrl: resolvedBaseUrl }))
        }

        // The backend also POSTed the transport the runtime will use; name it so an
        // auto-detected mode is visible before Save (#93622).
        const transport = apiModeOptions.find(option => option.id === response.transport_checked)?.label
        const reachable = transport ? ce.endpointReachableTransport(transport) : ce.endpointReachable
        notify({
          kind: 'success',
          message: response.models.length ? ce.endpointReachableModels(reachable, response.models.length) : reachable
        })
      } else {
        notify({
          kind: response.reachable ? 'warning' : 'error',
          message: response.message || ce.endpointValidationFailed
        })
      }
    } catch (err) {
      if (mounted.current) {
        notifyError(err, ce.validationFailed)
      }
    } finally {
      if (mounted.current) {
        setTesting(false)
      }
    }
  }

  async function handleActivate(endpoint: CustomEndpoint) {
    try {
      setActivating(endpoint.id)
      const response = await activateCustomEndpoint(endpoint.id, scopeProfile)

      if (!mounted.current) {
        return
      }

      await refresh()

      if (!mounted.current) {
        return
      }

      onConfigSaved?.()
      onMainModelChanged?.(response.provider, response.model)
      triggerHaptic('success')
    } catch (err) {
      if (mounted.current) {
        notifyError(err, ce.activationFailed)
      }
    } finally {
      if (mounted.current) {
        setActivating(null)
      }
    }
  }

  async function handleDelete(endpoint: CustomEndpoint) {
    if (!(await confirm({ destructive: true, title: ce.deleteConfirm(endpoint.name) }))) {
      return
    }

    try {
      setDeleting(endpoint.id)
      const response = await deleteCustomEndpoint(endpoint.id, scopeProfile)

      if (!mounted.current) {
        return
      }

      setEndpoints(response.endpoints)

      if (editingId === endpoint.id) {
        setEditingId(null)
        setForm({ ...EMPTY_FORM, makeDefault: response.endpoints.length === 0 })
        setDiscoveredModels([])
        setDiscoveredDetails([])
      }

      onConfigSaved?.()
      triggerHaptic('success')
    } catch (err) {
      if (mounted.current) {
        notifyError(err, ce.deleteFailed)
      }
    } finally {
      if (mounted.current) {
        setDeleting(null)
      }
    }
  }

  /** Switch the editor from a saved endpoint to a draft. Only the first endpoint becomes the chat
   *  default by itself; adding another never silently takes over the active model. */
  function startAdding() {
    setEditingId(null)
    setForm({ ...EMPTY_FORM, makeDefault: endpoints.length === 0 })
    setDiscoveredModels([])
    setDiscoveredDetails([])
    requestAnimationFrame(() => nameInputRef.current?.focus())
  }

  function startEditing(endpoint: CustomEndpoint) {
    setEditingId(endpoint.id)
    setForm(formFromEndpoint(endpoint))
    setDiscoveredModels(endpoint.models)
    setDiscoveredDetails([])
  }

  if (loading) {
    return (
      <SettingsContent>
        {header}
        <SettingsProfileScope className="mb-5" />
        <SettingsSkeleton inline sections={[{ heading: true, rows: 3 }]} />
      </SettingsContent>
    )
  }

  const allModelOptions = Array.from(new Set([...discoveredModels, form.model].filter(Boolean)))
  const canSave = Boolean(form.name.trim() && form.baseUrl.trim() && form.model.trim())

  if (redesign) {
    return (
      <RedesignCustomEndpoints
        activating={activating}
        allModelOptions={allModelOptions}
        apiModeOptions={apiModeOptions}
        canSave={canSave}
        deleting={deleting}
        editingId={editingId}
        endpoints={endpoints}
        form={form}
        header={header}
        nameInputRef={nameInputRef}
        onActivate={endpoint => void handleActivate(endpoint)}
        onDelete={endpoint => void handleDelete(endpoint)}
        onFormChange={update => setForm(update)}
        onNew={startAdding}
        onSave={() => void handleSave()}
        onSelect={startEditing}
        onTest={() => void handleValidate()}
        saving={saving}
        testing={testing}
      />
    )
  }

  return (
    <SettingsContent>
      {header}
      <SettingsProfileScope className="mb-5" />
      <div className="space-y-6">
        <section>
          <SectionHeading
            aside={
              endpoints.length > 0 ? (
                <Button onClick={startAdding} size="sm" type="button" variant="outline">
                  <Plus />
                  {ce.newEndpoint}
                </Button>
              ) : undefined
            }
            icon={Globe}
            meta={`${endpoints.length}`}
            page
            title={t.settings.customEndpoints.title}
          />
          <div className="divide-y divide-border/40 overflow-hidden rounded-md border border-border/50">
            {endpoints.length ? (
              endpoints.map(endpoint => (
                <div
                  className={cn(
                    'grid gap-3 p-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center',
                    editingId === endpoint.id && 'bg-accent/40'
                  )}
                  data-selected={editingId === endpoint.id ? 'true' : undefined}
                  key={endpoint.id}
                >
                  <button
                    aria-current={editingId === endpoint.id ? 'true' : undefined}
                    className="min-w-0 text-left"
                    onClick={() => startEditing(endpoint)}
                    type="button"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-sm font-medium">{endpoint.name}</span>
                      {endpoint.is_current && (
                        <Pill tone="primary">
                          <Check className="size-3" />
                          {ce.active}
                        </Pill>
                      )}
                      {endpoint.source === 'direct-config' && <Pill>config.yaml</Pill>}
                    </div>
                    <div className="mt-1 truncate font-mono text-[0.7rem] text-muted-foreground">
                      {endpoint.base_url}
                    </div>
                    <div className="mt-1 flex flex-wrap gap-2 text-xs text-muted-foreground">
                      <span>{endpoint.model}</span>
                      {endpoint.has_api_key && <span>{endpoint.api_key_preview ?? ce.apiKeySet}</span>}
                    </div>
                  </button>
                  <div className="flex items-center gap-2 sm:justify-end">
                    <Button
                      disabled={endpoint.is_current || activating === endpoint.id}
                      onClick={() => void handleActivate(endpoint)}
                      size="sm"
                      variant="outline"
                    >
                      {activating === endpoint.id ? <Loader2 className="animate-spin" /> : <Zap />}
                      {ce.use}
                    </Button>
                    {endpoint.source !== 'direct-config' && (
                      <Button
                        aria-label={t.settings.customEndpoints.deleteEndpoint}
                        className="hover:text-destructive"
                        disabled={deleting === endpoint.id}
                        onClick={() => void handleDelete(endpoint)}
                        size="icon-sm"
                        variant="ghost"
                      >
                        {deleting === endpoint.id ? <Loader2 className="animate-spin" /> : <Trash2 />}
                      </Button>
                    )}
                  </div>
                </div>
              ))
            ) : (
              <EmptyState
                description={t.settings.customEndpoints.emptyDescription}
                title={t.settings.customEndpoints.emptyTitle}
              />
            )}
          </div>
        </section>

        <section>
          <SectionHeading icon={Plus} title={editingId !== null ? ce.editTitle : ce.addTitle} />
          <div className="grid gap-3 rounded-md border border-border/50 p-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.name}
                <Input
                  onChange={event => setForm(current => ({ ...current, name: event.target.value }))}
                  placeholder={t.settings.customEndpoints.namePlaceholder}
                  ref={nameInputRef}
                  value={form.name}
                />
              </label>
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.providerId}
                <Input
                  onChange={event => setForm(current => ({ ...current, id: event.target.value }))}
                  placeholder="axet-proxy"
                  value={form.id}
                />
              </label>
            </div>
            <label className="grid gap-1.5 text-xs text-muted-foreground">
              {ce.fields.endpointUrl}
              <Input
                onChange={event => setForm(current => ({ ...current, baseUrl: event.target.value }))}
                placeholder="http://127.0.0.1:8081/v1"
                value={form.baseUrl}
              />
            </label>
            <fieldset className="grid min-w-0 gap-1.5 text-xs text-muted-foreground">
              <legend className="mb-1.5">{ce.apiMode}</legend>
              <SegmentedControl
                className="w-full max-w-full"
                onChange={apiMode => setForm(current => ({ ...current, apiMode }))}
                options={apiModeOptions}
                value={form.apiMode}
              />
            </fieldset>
            <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_12rem]">
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.defaultModel}
                <ComboboxInput
                  onChange={model => setForm(current => ({ ...current, model }))}
                  options={allModelOptions}
                  placeholder="gpt-5.4"
                  value={form.model}
                />
              </label>
              <label className="grid gap-1.5 text-xs text-muted-foreground">
                {ce.fields.context}
                <Input
                  inputMode="numeric"
                  onChange={event => setForm(current => ({ ...current, contextLength: event.target.value }))}
                  placeholder={t.settings.customEndpoints.contextPlaceholder}
                  value={form.contextLength}
                />
              </label>
            </div>
            <label className="grid gap-1.5 text-xs text-muted-foreground">
              {ce.fields.apiKey}
              <Input
                onChange={event => setForm(current => ({ ...current, apiKey: event.target.value }))}
                placeholder={editingId !== null ? ce.fields.apiKeyNewPlaceholder : ce.fields.apiKeyPlaceholder}
                type="password"
                value={form.apiKey}
              />
            </label>
            <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
              <label className="flex items-center gap-2">
                <Checkbox
                  checked={form.makeDefault}
                  onCheckedChange={checked => setForm(current => ({ ...current, makeDefault: checked === true }))}
                />
                {ce.fields.useNewChats}
              </label>
              <label className="flex items-center gap-2">
                <Checkbox
                  checked={form.discoverModels}
                  onCheckedChange={checked => setForm(current => ({ ...current, discoverModels: checked === true }))}
                />
                {ce.fields.discoverModels}
              </label>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button
                disabled={testing || !form.baseUrl.trim()}
                onClick={() => void handleValidate()}
                variant="outline"
              >
                {testing ? <Loader2 className="animate-spin" /> : <Zap />}
                {ce.test}
              </Button>
              <Button disabled={saving || !canSave} onClick={() => void handleSave()}>
                {saving ? <Loader2 className="animate-spin" /> : <Save />}
                {ce.save}
              </Button>
              {editingId !== null && (
                <Button className="me-auto" onClick={startAdding} type="button" variant="ghost">
                  <Plus />
                  {ce.newEndpoint}
                </Button>
              )}
            </div>
          </div>
        </section>
      </div>
    </SettingsContent>
  )
}

import { REASONING_EFFORTS } from '@hermes/shared'
import { type FormEvent, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import type { DelegationModelRoute, ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { persistentReasoningOffered } from '@/lib/model-options'
import { offeredEfforts } from '@/lib/reasoning-effort'

import { useOwnerCatalog } from '../delegation-model-provider-field'
import { ModelSelect } from '../model-select'
import { providerSelectOptions, resolveCatalogProvider } from '../provider-identity'

import { RouteFallbacks } from './route-fallbacks'
import {
  draftFromRoute,
  emptyRouteDraft,
  followedAlias,
  type ModelRouteDraft,
  type RouteField,
  routeFromDraft,
  routeModelChoice,
  type RouteModelChoice,
  SERVICE_TIERS,
  validateRouteDraft
} from './routes'

// Radix Select cannot hold an empty value; this item stands for "no override".
const INHERIT = '__inherit__'

interface ModelRouteDialogProps {
  /** The route being edited; null creates a new one. */
  route: DelegationModelRoute | null
  /** Names of the other routes (a new name must not collide with them). */
  taken: readonly string[]
  scope: ProfileScope
  /** Route keys the installed backend declares (`DelegationProvider.route_keys`). */
  routeKeys: readonly string[]
  onClose: () => void
  onSave: (route: DelegationModelRoute) => Promise<boolean>
}

export function ModelRouteDialog({ route, taken, scope, routeKeys, onClose, onSave }: ModelRouteDialogProps) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const { providers, refreshModels } = useOwnerCatalog(scope)
  const [draft, setDraft] = useState<ModelRouteDraft>(() => (route ? draftFromRoute(route) : emptyRouteDraft()))
  // A route opened with Daybreak on keeps the control for the whole edit, so turning it off can be undone.
  const [storedDaybreak] = useState(draft.daybreak)
  const [submitted, setSubmitted] = useState(false)
  const [touched, setTouched] = useState<Partial<Record<RouteField, boolean>>>({})
  const [busy, setBusy] = useState(false)
  const alias = followedAlias(draft, route)
  const errors = validateRouteDraft(draft, taken, Boolean(route?.base_url), Boolean(alias))

  const resolveProvider = (provider: string) =>
    resolveCatalogProvider(providers, provider, provider === (route?.provider ?? '') ? route?.base_url : undefined)

  const selected = resolveProvider(draft.provider)

  // Offered only when the installed backend runs it (an older plugin would ignore the key) and this account's
  // Codex catalog lists Daybreak for the model (the main model menu's gate).
  const daybreakSupported = routeKeys.includes('daybreak')

  const daybreakFor = (provider: string, model: string) =>
    daybreakSupported && resolveProvider(provider)?.capabilities?.[model]?.daybreak === true

  // An alias route shows no model to look up, so a stored opt-in stands; Hermes checks it when a subagent starts.
  const daybreakOffered = alias ? daybreakSupported && storedDaybreak : daybreakFor(draft.provider, draft.model)

  const daybreakHint = !daybreakSupported
    ? r.daybreakNeedsPlugin
    : daybreakOffered
      ? r.daybreakHint
      : r.daybreakUnlisted

  const modelChoice = routeModelChoice(selected, draft.model)
  const persistent = persistentReasoningOffered(selected?.capabilities, draft.model)
  const visibleEffort = draft.reasoning_effort === 'persistent' && !persistent ? '' : draft.reasoning_effort || INHERIT

  const set = (field: RouteField, value: string) => setDraft(current => ({ ...current, [field]: value }))
  const touch = (field: RouteField) => setTouched(current => ({ ...current, [field]: true }))

  const errorFor = (field: RouteField) =>
    (submitted || touched[field]) && errors[field] ? r.errors[errors[field]] : null

  const forRoute = (current: ModelRouteDraft, provider: string, model: string) => {
    const capabilities = resolveProvider(provider)?.capabilities
    const resetEffort = current.reasoning_effort === 'persistent' && !persistentReasoningOffered(capabilities, model)

    return {
      ...current,
      provider,
      model,
      daybreak: current.daybreak && daybreakFor(provider, model),
      reasoning_effort: resetEffort ? '' : current.reasoning_effort
    }
  }

  const chooseProvider = (slug: string) => {
    const models = resolveProvider(slug)?.models ?? []

    // Never carry a model id (or a Daybreak opt-in) over to a provider that does not list it.
    setDraft(current => {
      const model = models.includes(current.model) ? current.model : ''

      return forRoute(current, slug, model)
    })
    touch('provider')
  }

  const chooseModel = (model: string) => {
    setDraft(current => forRoute(current, current.provider, model))
    touch('model')
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setSubmitted(true)

    if (Object.keys(errors).length > 0) {
      return
    }

    setBusy(true)
    const saved = await onSave(routeFromDraft(draft, route ?? undefined))
    setBusy(false)

    if (saved) {
      onClose()
    }
  }

  const tierOptions = [
    { id: INHERIT, label: r.effortInherit },
    { id: SERVICE_TIERS[0], label: r.tierNormal },
    { id: SERVICE_TIERS[1], label: r.tierFast },
    { id: SERVICE_TIERS[2], label: r.tierUltrafast }
  ]

  return (
    <Dialog onOpenChange={open => !open && !busy && onClose()} open>
      <DialogContent
        className="max-w-lg"
        data-slot="delegation-route-dialog"
        onEscapeKeyDown={event => {
          // Escape in a "Custom model…" input only leaves that input; the dialog and its draft stay.
          if (event.target instanceof Element && event.target.closest('[data-custom-model-input]')) {
            event.preventDefault()
          }
        }}
      >
        <DialogHeader>
          <DialogTitle>{route ? r.dialogEdit : r.dialogNew}</DialogTitle>
          <DialogDescription>{r.dialogDesc}</DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" noValidate onSubmit={handleSubmit}>
          <Field htmlFor="delegation-route-name" label={r.nameLabel}>
            <Input
              aria-invalid={Boolean(errorFor('name'))}
              autoFocus={!route}
              className="font-mono sm:max-w-56"
              id="delegation-route-name"
              onBlur={() => touch('name')}
              onChange={event => set('name', event.target.value)}
              placeholder={r.namePlaceholder}
              value={draft.name}
            />
            <FieldHint error={Boolean(errorFor('name'))}>{errorFor('name') ?? r.nameHint}</FieldHint>
          </Field>
          <Field htmlFor="delegation-route-description" label={r.descriptionLabel}>
            <Textarea
              aria-invalid={Boolean(errorFor('description'))}
              className="min-h-14 resize-none"
              id="delegation-route-description"
              onBlur={() => touch('description')}
              onChange={event => set('description', event.target.value)}
              placeholder={r.descriptionPlaceholder}
              rows={2}
              value={draft.description}
            />
            <FieldHint error={Boolean(errorFor('description'))}>
              {errorFor('description') ?? r.descriptionHint}
            </FieldHint>
          </Field>

          <div className="grid items-start gap-4 sm:grid-cols-2">
            <Field htmlFor="delegation-route-provider" label={r.providerLabel}>
              <Select onValueChange={chooseProvider} value={draft.provider || undefined}>
                <SelectTrigger
                  aria-invalid={Boolean(errorFor('provider'))}
                  className="[&_[data-slot=select-value]]:truncate"
                  id="delegation-route-provider"
                >
                  <SelectValue placeholder={r.providerPlaceholder} />
                </SelectTrigger>
                <SelectContent>
                  {providerSelectOptions(providers, draft.provider, selected).map(provider => (
                    <SelectItem key={provider.slug} value={provider.slug}>
                      {provider.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <ProviderHints
                alias={alias}
                baseUrl={draft.provider ? undefined : route?.base_url}
                error={errorFor('provider')}
              />
            </Field>
            <Field htmlFor="delegation-route-model" label={r.modelLabel}>
              <div className="min-w-0" id="delegation-route-model">
                <ModelSelect
                  aria-invalid={Boolean(errorFor('model'))}
                  aria-label={r.modelLabel}
                  className="w-full [&_[data-slot=select-value]]:truncate"
                  // Remount once the catalog lands: a saved `…-900k` id then shows as its base row, and Radix
                  // keeps a blank value when the selected item is swapped out from under a mounted Select.
                  key={selected ? 'catalog' : 'pending'}
                  models={modelChoice.models}
                  onRefresh={refreshModels}
                  onValueChange={chooseModel}
                  provider={selected}
                  providerSlug={draft.provider}
                  resolvedSlug={selected?.slug}
                  value={modelChoice.baseId}
                />
              </div>
              {errorFor('model') && <FieldHint error>{errorFor('model')}</FieldHint>}
            </Field>
          </div>

          <div className="grid items-start gap-4 sm:grid-cols-2">
            <Field htmlFor="delegation-route-effort" label={r.effortLabel} optional optionalLabel={r.optional}>
              <Select
                onValueChange={value => set('reasoning_effort', value === INHERIT ? '' : value)}
                value={visibleEffort}
              >
                <SelectTrigger id="delegation-route-effort">
                  <SelectValue placeholder={draft.reasoning_effort} />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={INHERIT}>{r.effortInherit}</SelectItem>
                  {offeredEfforts(['none', ...REASONING_EFFORTS], persistent).map(effort => (
                    <SelectItem key={effort} value={effort}>
                      {effort}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field htmlFor="delegation-route-tier" label={r.tierLabel} optional optionalLabel={r.optional}>
              <Select
                onValueChange={value => set('service_tier', value === INHERIT ? '' : value)}
                value={draft.service_tier || INHERIT}
              >
                <SelectTrigger id="delegation-route-tier">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {tierOptions.map(option => (
                    <SelectItem key={option.id} value={option.id}>
                      {option.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <FieldHint>{r.tierHint}</FieldHint>
            </Field>
          </div>

          <RouteExtrasRow
            choice={modelChoice}
            daybreak={{
              hint: daybreakHint,
              listed: daybreakOffered,
              on: draft.daybreak,
              onChange: on => setDraft(current => ({ ...current, daybreak: on }))
            }}
            onChooseModel={chooseModel}
            storedDaybreak={storedDaybreak}
          />

          <RouteFallbacks
            error={submitted && errors.fallbacks ? r.errors[errors.fallbacks] : null}
            onChange={patch => setDraft(current => ({ ...current, ...patch }))}
            scope={scope}
            value={draft.fallbacks ?? route?.fallback_providers}
          />

          <DialogFooter>
            <Button disabled={busy} onClick={onClose} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={busy} type="submit">
              {route ? r.saveRoute : r.createRoute}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** What stands in for a provider the route does not name: the alias it follows, or its own endpoint. */
function ProviderHints({ alias, baseUrl, error }: { alias?: string; baseUrl?: string; error: null | string }) {
  const r = useI18n().t.settings.model.subagents.routing

  return (
    <>
      {error && <FieldHint error>{error}</FieldHint>}
      {alias && <FieldHint>{r.aliasRoute(alias)}</FieldHint>}
      {baseUrl && <FieldHint>{r.baseUrlRoute(baseUrl)}</FieldHint>}
    </>
  )
}

interface DaybreakFieldProps {
  hint: string
  listed: boolean
  on: boolean
  onChange: (on: boolean) => void
}

/** The optional per-route row: Daybreak (listed models, or a stored opt-in) beside Context (models with a
 *  `…-900k` sibling). Absent when neither applies. */
function RouteExtrasRow({
  choice,
  daybreak,
  onChooseModel,
  storedDaybreak
}: {
  choice: RouteModelChoice
  daybreak: DaybreakFieldProps
  onChooseModel: (model: string) => void
  storedDaybreak: boolean
}) {
  const showDaybreak = daybreak.listed || daybreak.on || storedDaybreak

  if (!showDaybreak && !choice.contextId) {
    return null
  }

  return (
    <div className="grid items-start gap-4 sm:grid-cols-2">
      {showDaybreak && <DaybreakField {...daybreak} />}
      {choice.contextId && <ContextField choice={choice} onChoose={onChooseModel} />}
    </div>
  )
}

function DaybreakField({ hint, listed, on, onChange }: DaybreakFieldProps) {
  const r = useI18n().t.settings.model.subagents.routing

  return (
    <Field htmlFor="delegation-route-daybreak" label={r.daybreakLabel} optional optionalLabel={r.optional}>
      <Select onValueChange={value => onChange(value === 'on')} value={on ? 'on' : 'off'}>
        <SelectTrigger id="delegation-route-daybreak">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="off">{r.daybreakOff}</SelectItem>
          <SelectItem value="on">{r.daybreakOn}</SelectItem>
        </SelectContent>
      </Select>
      <FieldHint error={!listed}>{hint}</FieldHint>
    </Field>
  )
}

/** Standard / Extended for a model with a `…-900k` sibling: picks which of the two ids the route stores. */
function ContextField({ choice, onChoose }: { choice: RouteModelChoice; onChoose: (model: string) => void }) {
  const r = useI18n().t.settings.model.subagents.routing

  return (
    <Field htmlFor="delegation-route-context" label={r.contextLabel} optional optionalLabel={r.optional}>
      <Select
        onValueChange={value => onChoose(value === 'extended' && choice.contextId ? choice.contextId : choice.baseId)}
        value={choice.extended ? 'extended' : 'standard'}
      >
        <SelectTrigger id="delegation-route-context">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="standard">{r.contextStandard}</SelectItem>
          <SelectItem value="extended">{r.contextExtended(choice.size)}</SelectItem>
        </SelectContent>
      </Select>
      <FieldHint>{r.contextHint}</FieldHint>
    </Field>
  )
}

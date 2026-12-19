import { REASONING_EFFORTS } from '@hermes/shared'
import { type Dispatch, type FormEvent, type SetStateAction, useState } from 'react'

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
import { findCatalogProvider } from '@/lib/model-options'

import { displayProviders, useOwnerCatalog } from '../delegation-model-provider-field'
import { ModelSelect } from '../model-select'

import {
  draftFromRoute,
  draftWorkerKeys,
  emptyRouteDraft,
  type ModelRouteDraft,
  type RouteField,
  routeFromDraft,
  SERVICE_TIERS,
  validateRouteDraft,
  type WorkerKey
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
  /** Core route keys the installed backend hands to the child (`DelegationProvider.forwarded_route_keys`). */
  forwardedKeys?: readonly string[]
  onClose: () => void
  onSave: (route: DelegationModelRoute) => Promise<boolean>
}

export function ModelRouteDialog({
  route,
  taken,
  scope,
  routeKeys,
  forwardedKeys = [],
  onClose,
  onSave
}: ModelRouteDialogProps) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const { providers } = useOwnerCatalog(scope)
  const [draft, setDraft] = useState<ModelRouteDraft>(() => (route ? draftFromRoute(route) : emptyRouteDraft()))
  const [submitted, setSubmitted] = useState(false)
  const [touched, setTouched] = useState<Partial<Record<RouteField, boolean>>>({})
  const [busy, setBusy] = useState(false)
  const errors = validateRouteDraft(draft, taken, Boolean(route?.base_url))
  const selected = findCatalogProvider(providers, draft.provider)

  // Offered only when the installed backend runs it (an older plugin would ignore the key) and this account's
  // Codex catalog lists Daybreak for the model (the main model menu's gate).
  const daybreakSupported = routeKeys.includes('daybreak')

  const daybreakFor = (provider: string, model: string) =>
    daybreakSupported && findCatalogProvider(providers, provider)?.capabilities?.[model]?.daybreak === true

  const daybreakOffered = daybreakFor(draft.provider, draft.model)

  const daybreakHint = !daybreakSupported
    ? r.daybreakNeedsPlugin
    : daybreakOffered
      ? r.daybreakHint
      : r.daybreakUnlisted

  // Worker terms reach the child only through a backend that forwards them; the server refuses the rest, so an
  // unsupported control stays off (a value a stored route already carries can still be cleared).
  const unsupported = draftWorkerKeys(draft).filter(key => !forwardedKeys.includes(key))

  const set = (field: RouteField, value: string) => setDraft(current => ({ ...current, [field]: value }))
  const touch = (field: RouteField) => setTouched(current => ({ ...current, [field]: true }))

  const errorFor = (field: RouteField) =>
    (submitted || touched[field]) && errors[field] ? r.errors[errors[field]] : null

  const chooseProvider = (slug: string) => {
    const models = findCatalogProvider(providers, slug)?.models ?? []

    // Never carry a model id (or a Daybreak opt-in) over to a provider that does not list it.
    setDraft(current => {
      const model = models.includes(current.model) ? current.model : ''

      return { ...current, provider: slug, model, daybreak: current.daybreak && daybreakFor(slug, model) }
    })
    touch('provider')
  }

  const chooseModel = (model: string) => {
    setDraft(current => ({ ...current, model, daybreak: current.daybreak && daybreakFor(current.provider, model) }))
    touch('model')
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setSubmitted(true)

    if (Object.keys(errors).length > 0 || unsupported.length > 0) {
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
      <DialogContent className="max-h-[calc(100vh-2rem)] max-w-lg overflow-y-auto" data-slot="delegation-route-dialog">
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
                  {displayProviders(providers, draft.provider).map(provider => (
                    <SelectItem key={provider.slug} value={provider.slug}>
                      {provider.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {errorFor('provider') && <FieldHint error>{errorFor('provider')}</FieldHint>}
              {route?.base_url && !draft.provider && <FieldHint>{r.baseUrlRoute(route.base_url)}</FieldHint>}
            </Field>
            <Field htmlFor="delegation-route-model" label={r.modelLabel}>
              <div className="min-w-0" id="delegation-route-model">
                <ModelSelect
                  aria-invalid={Boolean(errorFor('model'))}
                  aria-label={r.modelLabel}
                  className="w-full [&_[data-slot=select-value]]:truncate"
                  models={selected?.models ?? []}
                  onValueChange={chooseModel}
                  provider={selected}
                  providerSlug={draft.provider}
                  value={draft.model}
                />
              </div>
              {errorFor('model') && <FieldHint error>{errorFor('model')}</FieldHint>}
            </Field>
          </div>

          <div className="grid items-start gap-4 sm:grid-cols-2">
            <Field htmlFor="delegation-route-effort" label={r.effortLabel} optional optionalLabel={r.optional}>
              <Select
                onValueChange={value => set('reasoning_effort', value === INHERIT ? '' : value)}
                value={draft.reasoning_effort || INHERIT}
              >
                <SelectTrigger id="delegation-route-effort">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={INHERIT}>{r.effortInherit}</SelectItem>
                  {['none', ...REASONING_EFFORTS].map(effort => (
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

          {(daybreakOffered || draft.daybreak) && (
            <div className="grid items-start gap-4 sm:grid-cols-2">
              <Field htmlFor="delegation-route-daybreak" label={r.daybreakLabel} optional optionalLabel={r.optional}>
                <Select
                  onValueChange={value => setDraft(current => ({ ...current, daybreak: value === 'on' }))}
                  value={draft.daybreak ? 'on' : 'off'}
                >
                  <SelectTrigger id="delegation-route-daybreak">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="off">{r.daybreakOff}</SelectItem>
                    <SelectItem value="on">{r.daybreakOn}</SelectItem>
                  </SelectContent>
                </Select>
                <FieldHint error={!daybreakOffered}>{daybreakHint}</FieldHint>
              </Field>
            </div>
          )}

          <WorkerTermsFieldset
            draft={draft}
            forwardedKeys={forwardedKeys}
            onBlurResultChars={() => touch('result_chars')}
            onField={set}
            resultCharsError={errorFor('result_chars')}
            setDraft={setDraft}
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

interface WorkerTermsFieldsetProps {
  draft: ModelRouteDraft
  /** Core route keys the installed backend hands to the child; any other worker control stays off. */
  forwardedKeys: readonly string[]
  resultCharsError: null | string
  onBlurResultChars: () => void
  onField: (field: RouteField, value: string) => void
  setDraft: Dispatch<SetStateAction<ModelRouteDraft>>
}

/** A worker route's terms: vision need, result limit and usage label. Each control is on only where the backend
 *  forwards its key (the server refuses the rest); a value a stored route already carries can still be cleared. */
function WorkerTermsFieldset({
  draft,
  forwardedKeys,
  resultCharsError,
  onBlurResultChars,
  onField,
  setDraft
}: WorkerTermsFieldsetProps) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const forwards = (key: WorkerKey) => forwardedKeys.includes(key)

  return (
    <fieldset className="grid gap-3 rounded-lg border border-border/60 p-3" data-slot="delegation-route-worker">
      <legend className="px-1 text-sm font-medium">{r.workerTitle}</legend>
      <p className="-mt-1 text-xs text-muted-foreground">{r.workerDesc}</p>
      <div className="grid items-start gap-4 sm:grid-cols-2">
        <Field htmlFor="delegation-route-vision" label={r.visionLabel} optional optionalLabel={r.optional}>
          <Select
            disabled={!forwards('requires') && !draft.requires_vision}
            onValueChange={value => setDraft(current => ({ ...current, requires_vision: value === 'on' }))}
            value={draft.requires_vision ? 'on' : 'off'}
          >
            <SelectTrigger id="delegation-route-vision">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="off">{r.visionOff}</SelectItem>
              <SelectItem value="on">{r.visionOn}</SelectItem>
            </SelectContent>
          </Select>
          <WorkerHint
            hint={r.visionHint}
            keyName="requires"
            set={draft.requires_vision}
            supported={forwards('requires')}
          />
        </Field>
        <Field htmlFor="delegation-route-result-chars" label={r.resultCharsLabel} optional optionalLabel={r.optional}>
          <Input
            aria-invalid={Boolean(resultCharsError)}
            disabled={!forwards('result_chars') && !draft.result_chars}
            id="delegation-route-result-chars"
            inputMode="numeric"
            onBlur={onBlurResultChars}
            onChange={event => onField('result_chars', event.target.value)}
            placeholder={r.resultCharsPlaceholder}
            value={draft.result_chars}
          />
          {resultCharsError ? (
            <FieldHint error>{resultCharsError}</FieldHint>
          ) : (
            <WorkerHint
              hint={r.resultCharsHint}
              keyName="result_chars"
              set={Boolean(draft.result_chars.trim())}
              supported={forwards('result_chars')}
            />
          )}
        </Field>
      </div>
      <Field htmlFor="delegation-route-usage-label" label={r.usageLabelLabel} optional optionalLabel={r.optional}>
        <Input
          className="sm:max-w-56"
          disabled={!forwards('usage_label') && !draft.usage_label}
          id="delegation-route-usage-label"
          onChange={event => onField('usage_label', event.target.value)}
          placeholder={r.usageLabelPlaceholder}
          value={draft.usage_label}
        />
        <WorkerHint
          hint={r.usageLabelHint}
          keyName="usage_label"
          set={Boolean(draft.usage_label.trim())}
          supported={forwards('usage_label')}
        />
      </Field>
    </fieldset>
  )
}

/** A worker control's hint: its meaning when the backend applies it, else why it is unavailable (an error when the
 *  route still carries a value the backend would drop, so the save is refused until it is cleared). */
function WorkerHint({
  hint,
  keyName,
  set,
  supported
}: {
  hint: string
  keyName: WorkerKey
  set: boolean
  supported: boolean
}) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing

  if (supported) {
    return <FieldHint>{hint}</FieldHint>
  }

  return (
    <FieldHint error={set}>
      <span data-unsupported={keyName}>{set ? r.workerNeedsPluginSet : r.workerNeedsPlugin}</span>
    </FieldHint>
  )
}

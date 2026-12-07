import { useQuery } from '@tanstack/react-query'
import { type ReactElement, useState } from 'react'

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
import { Switch } from '@/components/ui/switch'
import { addEngineModel, getEngineAddModelForm } from '@/hermes'
import { useI18n } from '@/i18n'
import {
  localModelsKey,
  localModelsNotificationTitle,
  localModelsRequestScope,
  refreshLocalModels
} from '@/store/local-runtime-jobs'
import { notify, readableError } from '@/store/notifications'
import type { LocalEngineField, LocalEngineForm, LocalEngineView } from '@/types/local-engines'

import { type LocalModelsActionScope, useLocalModelsActionScope } from './local-models-actions'
import { LOCAL_MODEL_BROWSE_ID } from './local-models-browse'
import { LLAMACPP_ENGINE } from './local-models-engines-section'

type FieldDraft = Record<string, boolean | string>

/**
 * The engine's own refusal text. The desktop bridge flattens an HTTP error to
 * `... Error: 422: {"detail":"..."}`, so the JSON body starts at the first brace; parsing it keeps quotes
 * and Windows paths exact, which readableError's summarising does not.
 */
function engineErrorMessage(err: unknown, fallback: string): string {
  const raw: string = err instanceof Error ? err.message : ''
  const start: number = raw.indexOf('{')

  if (start >= 0) {
    try {
      const body: unknown = JSON.parse(raw.slice(start))
      const detail: unknown = typeof body === 'object' && body !== null ? (body as { detail?: unknown }).detail : null

      if (typeof detail === 'string' && detail) {
        return detail
      }
    } catch {
      // Not a JSON body: fall through to the generic reader.
    }
  }

  return readableError(err, fallback).message
}

function initialDraft(form: LocalEngineForm): FieldDraft {
  return Object.fromEntries(
    form.fields.map((field: LocalEngineField): [string, boolean | string] => [
      field.key,
      field.type === 'bool' ? field.default === true : field.default == null ? '' : String(field.default)
    ])
  )
}

function isMissing(field: LocalEngineField, draft: FieldDraft): boolean {
  const value = draft[field.key]

  return field.required && field.type !== 'bool' && !String(value ?? '').trim()
}

/** Wire values: ints become numbers; optional fields left blank are omitted so the engine's default applies. */
function submitValues(form: LocalEngineForm, draft: FieldDraft): Record<string, unknown> {
  const values: Record<string, unknown> = {}

  for (const field of form.fields) {
    const value = draft[field.key]

    if (typeof value === 'boolean') {
      values[field.key] = value
    } else if (value.trim()) {
      values[field.key] = field.type === 'int' ? Number(value) : value
    }
  }

  return values
}

interface FieldControlProps {
  field: LocalEngineField
  id: string
  value: boolean | string
  disabled: boolean
  onChange: (value: boolean | string) => void
}

function FieldControl({ field, id, value, disabled, onChange }: FieldControlProps): ReactElement {
  if (field.type === 'bool') {
    return (
      <Switch
        aria-label={field.label}
        checked={value === true}
        disabled={disabled}
        id={id}
        onCheckedChange={onChange}
      />
    )
  }

  if (field.type === 'choice') {
    return (
      <Select disabled={disabled} onValueChange={onChange} value={String(value)}>
        <SelectTrigger aria-label={field.label} id={id}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {field.choices.map((choice: string) => (
            <SelectItem key={choice} value={choice}>
              {choice}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    )
  }

  return (
    <Input
      disabled={disabled}
      id={id}
      inputMode={field.type === 'int' ? 'numeric' : undefined}
      onChange={event => onChange(event.currentTarget.value)}
      step={field.type === 'int' ? 1 : undefined}
      type={field.type === 'int' ? 'number' : 'text'}
      value={String(value)}
    />
  )
}

interface AddModelFormProps {
  engine: LocalEngineView
  form: LocalEngineForm
  onBack: () => void
  onDone: () => void
}

function AddModelForm({ engine, form, onBack, onDone }: AddModelFormProps): ReactElement {
  const scope: LocalModelsActionScope = useLocalModelsActionScope()
  const { client, copy, owner } = scope
  const { t } = useI18n()
  const [draft, setDraft] = useState<FieldDraft>(() => initialDraft(form))
  const [submitting, setSubmitting] = useState<boolean>(false)
  const [error, setError] = useState<null | string>(null)
  const incomplete: boolean = form.fields.some((field: LocalEngineField): boolean => isMissing(field, draft))

  async function submit(): Promise<void> {
    setSubmitting(true)
    setError(null)

    try {
      const { model } = await addEngineModel(engine.name, submitValues(form, draft), localModelsRequestScope(owner))
      notify({
        durationMs: 3_500,
        kind: 'success',
        message: copy.addModelDone(model.display_name),
        title: localModelsNotificationTitle(owner)
      })
      refreshLocalModels(owner, client)
      onDone()
    } catch (err) {
      // The engine words its own 422 (bad path, wrong format…); show it where the user is typing.
      setError(engineErrorMessage(err, copy.addModelFailed))
      setSubmitting(false)
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>{form.title}</DialogTitle>
        <DialogDescription>{engine.display_name}</DialogDescription>
      </DialogHeader>

      <div className="grid gap-4">
        {form.fields.map((field: LocalEngineField) => {
          const id = `add-model-${engine.name}-${field.key}`

          return (
            <Field htmlFor={id} key={field.key} label={field.label}>
              <FieldControl
                disabled={submitting}
                field={field}
                id={id}
                onChange={value => setDraft(current => ({ ...current, [field.key]: value }))}
                value={draft[field.key]}
              />
              {field.help && <FieldHint>{field.help}</FieldHint>}
            </Field>
          )
        })}
      </div>

      {error && <FieldHint error>{error}</FieldHint>}

      <DialogFooter>
        <Button disabled={submitting} onClick={onBack} variant="outline">
          {t.common.back}
        </Button>
        <Button disabled={incomplete || submitting} loading={submitting} onClick={() => void submit()}>
          {form.submit_label}
        </Button>
      </DialogFooter>
    </>
  )
}

function AddModelFormLoader({ engine, onBack, onDone }: Omit<AddModelFormProps, 'form'>): ReactElement {
  const { copy, owner } = useLocalModelsActionScope()
  const { t } = useI18n()

  const { data, error, isLoading } = useQuery({
    queryKey: [...localModelsKey(owner, 'add-model-form'), engine.name],
    queryFn: async () => (await getEngineAddModelForm(engine.name, localModelsRequestScope(owner))).form,
    retry: false
  })

  if (data) {
    return <AddModelForm engine={engine} form={data} onBack={onBack} onDone={onDone} />
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>{engine.display_name}</DialogTitle>
      </DialogHeader>

      {error ? (
        <FieldHint error>{engineErrorMessage(error, copy.addModelFailed)}</FieldHint>
      ) : (
        !isLoading && <FieldHint>{copy.addModelNoOptions}</FieldHint>
      )}

      <DialogFooter>
        <Button onClick={onBack} variant="outline">
          {t.common.back}
        </Button>
      </DialogFooter>
    </>
  )
}

export interface AddModelDialogProps {
  engines: readonly LocalEngineView[]
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function AddModelDialog({ engines, open, onOpenChange }: AddModelDialogProps): ReactElement {
  const { copy } = useLocalModelsActionScope()
  const [chosen, setChosen] = useState<null | string>(null)
  const engine: LocalEngineView | undefined = engines.find(e => e.name === chosen)
  const addable: LocalEngineView[] = engines.filter(e => e.name !== LLAMACPP_ENGINE && e.can_add_models)

  function handleOpenChange(next: boolean): void {
    if (!next) {
      setChosen(null)
    }

    onOpenChange(next)
  }

  function browseCatalog(): void {
    handleOpenChange(false)
    document.getElementById(LOCAL_MODEL_BROWSE_ID)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return (
    <Dialog onOpenChange={handleOpenChange} open={open}>
      <DialogContent className="w-[min(32rem,calc(100vw-2rem))]">
        {engine ? (
          <AddModelFormLoader engine={engine} onBack={() => setChosen(null)} onDone={() => handleOpenChange(false)} />
        ) : (
          <>
            <DialogHeader>
              <DialogTitle>{copy.addModel}</DialogTitle>
              <DialogDescription>{copy.chooseEngine}</DialogDescription>
            </DialogHeader>

            <div className="grid gap-2">
              <Button className="justify-start" onClick={browseCatalog} variant="outline">
                {copy.addModelCatalog}
              </Button>

              {addable.map(candidate => (
                <Button
                  className="justify-start"
                  key={candidate.name}
                  onClick={() => setChosen(candidate.name)}
                  variant="outline"
                >
                  {candidate.display_name}
                </Button>
              ))}
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}

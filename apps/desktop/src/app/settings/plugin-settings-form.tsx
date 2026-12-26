import { type ReactNode, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { Loader2, Plus, Save, SlidersHorizontal, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { PluginSettingField, PluginSettingFieldType, PluginSettingSubfield } from '@/store/agent-plugins'

import { CONTROL_TEXT } from './constants'
import { ListRow, Pill, SectionHeading } from './primitives'
import { SettingsCard } from './settings-card'

// A plugin manifest's `config_schema` rendered as a form. Every non-secret
// value is edited as TEXT (the draft) and coerced to its wire type on save, so a
// half-typed number never fights the input; secrets are drafted separately and
// only ever sent to the `.env` credential route by the caller.

export type PluginSettingsDraft = Record<string, string>

export interface PluginSettingsSave {
  values: Record<string, unknown>
  secrets: Record<string, string>
}

interface ControlProps {
  field: PluginSettingField
  id: string
  raw: string
  disabled: boolean
  onChange: (raw: string) => void
  /** Localised hint for a secret that already has a stored value. */
  secretSetHint: string
}

// Words a humanized key keeps upper-case ("maps_api_key" → "Maps API key").
const KEY_ACRONYMS = new Set([
  'ai',
  'api',
  'cpu',
  'css',
  'dns',
  'gpu',
  'html',
  'http',
  'https',
  'id',
  'ip',
  'json',
  'llm',
  'mcp',
  'oauth',
  'sql',
  'ssh',
  'ssl',
  'tls',
  'tts',
  'ui',
  'uri',
  'url',
  'xml'
])

const ACRONYM_SPELLING: Record<string, string> = { ids: 'IDs', oauth: 'OAuth', urls: 'URLs' }

/** A config key as a sentence-case label: `daily_budget` → "Daily budget",
 *  `maps_api_key` → "Maps API key", `webhookURL` → "Webhook URL". */
export function humanizeSettingKey(key: string): string {
  const words = key
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .split(/[\s_.\-/]+/)
    .filter(Boolean)

  return words
    .map((word, index) => {
      const lower = word.toLowerCase()

      if (ACRONYM_SPELLING[lower]) {
        return ACRONYM_SPELLING[lower]
      }

      if (KEY_ACRONYMS.has(lower)) {
        return lower.toUpperCase()
      }

      return index === 0 ? lower.charAt(0).toUpperCase() + lower.slice(1) : lower
    })
    .join(' ')
}

/** The row label: the manifest's `label`/`title` when it gave one (the backend
 *  falls back to the bare key), else the key humanized. */
export function fieldLabel(field: Pick<PluginSettingField, 'key' | 'label'>): string {
  const label = field.label.trim()

  return label && label !== field.key ? label : humanizeSettingKey(field.key)
}

/** Helper copy from independent sentences (a plugin's description, the secret
 *  storage note): each part ends its sentence before the next begins. */
export function joinSentences(...parts: (null | string | undefined)[]): string {
  const kept = parts.map(part => part?.trim() ?? '').filter(Boolean)

  return kept
    .map((part, index) => (index < kept.length - 1 && !/[.!?。！？…:;]$/.test(part) ? `${part}.` : part))
    .join(' ')
}

interface ObjectListDraftItem {
  id: string
  values: Record<string, string>
  secrets: Record<string, string>
}

const sanitizeEnvPart = (raw: string): string => raw.toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_+|_+$/g, '')

function newObjectListItemId(existingIds: Set<string>): string {
  const randomHex = () => {
    if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
      const bytes = new Uint8Array(4)

      crypto.getRandomValues(bytes)

      return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
    }

    return Math.floor(Math.random() * 0xffffffff)
      .toString(16)
      .padStart(8, '0')
  }

  let candidate = randomHex()

  while (existingIds.has(candidate)) {
    candidate = randomHex()
  }

  return candidate
}

function itemSecretEnv(field: PluginSettingField, itemId: string, subkey: string): string {
  const known = field.item_secrets?.[itemId]?.[subkey]?.env

  if (known) {
    return known
  }

  const prefix = field.env_prefix ? sanitizeEnvPart(field.env_prefix) : sanitizeEnvPart(field.key)

  return `${prefix}_${sanitizeEnvPart(itemId)}_${sanitizeEnvPart(subkey)}`
}

function subfieldToField(sub: PluginSettingSubfield, value: unknown, env?: string, hasValue?: boolean): PluginSettingField {
  return {
    choices: sub.choices,
    default: sub.default,
    description: sub.description,
    env,
    has_value: hasValue,
    key: sub.key,
    label: sub.label,
    required: sub.required,
    type: sub.type,
    value
  }
}

function objectListItemsFromField(field: PluginSettingField): ObjectListDraftItem[] {
  const rawItems = Array.isArray(field.value) ? field.value : []
  const subfields = field.fields ?? []

  return rawItems
    .filter((entry): entry is Record<string, unknown> => entry !== null && typeof entry === 'object' && !Array.isArray(entry))
    .map((entry, idx) => {
      const id = typeof entry.id === 'string' && entry.id.trim() ? entry.id.trim() : `item-${idx + 1}`
      const values: Record<string, string> = {}

      for (const sub of subfields) {
        if (sub.type === 'secret') {
          continue
        }

        const val = sub.key in entry ? entry[sub.key] : sub.default

        values[sub.key] = INITIAL_TEXT[sub.type](subfieldToField(sub, val))
      }

      return { id, secrets: {}, values }
    })
}

function parseObjectListDraft(raw: string): ObjectListDraftItem[] {
  if (!raw.trim()) {
    return []
  }

  const parsed: unknown = JSON.parse(raw)

  if (!Array.isArray(parsed)) {
    return []
  }

  return parsed.filter(
    (entry): entry is ObjectListDraftItem => entry !== null && typeof entry === 'object' && typeof (entry as ObjectListDraftItem).id === 'string'
  )
}

function clearObjectListSecrets(raw: string): string {
  const items = parseObjectListDraft(raw).map(item => ({ ...item, secrets: {} }))

  return JSON.stringify(items)
}

/** What the input shows before the user touches it. */
const INITIAL_TEXT: Record<PluginSettingFieldType, (field: PluginSettingField) => string> = {
  boolean: field => (field.value === true ? 'true' : 'false'),
  enum: field => String(field.value ?? field.choices?.[0] ?? ''),
  json: field => (field.value === undefined || field.value === null ? '' : JSON.stringify(field.value, null, 2)),
  number: field => (field.value === undefined || field.value === null ? '' : String(field.value)),
  object_list: field => JSON.stringify(objectListItemsFromField(field)),
  secret: () => '',
  string: field => String(field.value ?? '')
}

/** Text → wire value; a thrown Error is the field's validation message. */
const COERCE: Record<
  Exclude<PluginSettingFieldType, 'object_list' | 'secret'>,
  (raw: string, field: PluginSettingField) => unknown
> = {
  boolean: raw => raw === 'true',
  enum: (raw, field) => {
    if (!field.choices?.includes(raw)) {
      throw new Error(`${fieldLabel(field)}: not one of ${field.choices?.join(', ') ?? ''}`)
    }

    return raw
  },
  json: (raw, field) => {
    const parsed: unknown = JSON.parse(raw || 'null')

    if (parsed === null || typeof parsed !== 'object') {
      throw new Error(`${fieldLabel(field)}: expected a JSON list or object`)
    }

    return parsed
  },
  number: (raw, field) => {
    const n = Number(raw)

    if (raw.trim() === '' || Number.isNaN(n)) {
      throw new Error(`${fieldLabel(field)}: expected a number`)
    }

    return n
  },
  string: raw => raw
}

const TEXT_CLASS = cn('w-full', CONTROL_TEXT)

function StringControl({ disabled, id, onChange, raw }: ControlProps) {
  return (
    <Input
      className={TEXT_CLASS}
      disabled={disabled}
      id={id}
      onChange={e => onChange(e.currentTarget.value)}
      value={raw}
    />
  )
}

function NumberControl({ disabled, id, onChange, raw }: ControlProps) {
  return (
    <Input
      className={TEXT_CLASS}
      disabled={disabled}
      id={id}
      inputMode="decimal"
      onChange={e => onChange(e.currentTarget.value)}
      type="number"
      value={raw}
    />
  )
}

function BooleanControl({ disabled, field, id, onChange, raw }: ControlProps) {
  return (
    <Switch
      aria-label={fieldLabel(field)}
      checked={raw === 'true'}
      disabled={disabled}
      id={id}
      onCheckedChange={on => onChange(on ? 'true' : 'false')}
    />
  )
}

function EnumControl({ disabled, field, id, onChange, raw }: ControlProps) {
  return (
    <Select disabled={disabled} onValueChange={onChange} value={raw}>
      <SelectTrigger aria-label={fieldLabel(field)} className={TEXT_CLASS} id={id}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {(field.choices ?? []).map(choice => (
          <SelectItem key={choice} value={choice}>
            {choice}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

function SecretControl({ disabled, field, id, onChange, raw, secretSetHint }: ControlProps) {
  return (
    <Input
      autoComplete="off"
      className={TEXT_CLASS}
      data-env={field.env}
      disabled={disabled}
      id={id}
      onChange={e => onChange(e.currentTarget.value)}
      placeholder={field.has_value ? secretSetHint : ''}
      type="password"
      value={raw}
    />
  )
}

function JsonControl({ disabled, id, onChange, raw }: ControlProps) {
  return (
    <Textarea
      className={cn('min-h-28 resize-y bg-background font-mono', CONTROL_TEXT)}
      disabled={disabled}
      id={id}
      onChange={e => onChange(e.currentTarget.value)}
      spellCheck={false}
      value={raw}
    />
  )
}

function ObjectListControl({ disabled, field, id, onChange, raw, secretSetHint }: ControlProps) {
  const { t } = useI18n()
  const s = t.skills.plugins.settingsForm
  const items = parseObjectListDraft(raw)
  const subfields = field.fields ?? []
  const itemLabel = field.item_label?.trim() || 'Item'
  const atLimit = typeof field.max_items === 'number' && items.length >= field.max_items

  const updateItems = (next: ObjectListDraftItem[]) => onChange(JSON.stringify(next))

  const addItem = () => {
    const existingIds = new Set(items.map(item => item.id))
    const newId = newObjectListItemId(existingIds)
    const values: Record<string, string> = {}

    for (const sub of subfields) {
      if (sub.type === 'secret') {
        continue
      }

      values[sub.key] = INITIAL_TEXT[sub.type](subfieldToField(sub, sub.default))
    }

    updateItems([...items, { id: newId, secrets: {}, values }])
  }

  const removeItem = (index: number) => {
    updateItems(items.filter((_, idx) => idx !== index))
  }

  const setSubValue = (index: number, subkey: string, nextRaw: string, isSecret: boolean) => {
    updateItems(
      items.map((item, idx) => {
        if (idx !== index) {
          return item
        }

        return isSecret
          ? { ...item, secrets: { ...item.secrets, [subkey]: nextRaw } }
          : { ...item, values: { ...item.values, [subkey]: nextRaw } }
      })
    )
  }

  return (
    <div className="grid gap-3" data-testid={`${id}-list`}>
      {items.length === 0 ? (
        <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{s.noItems}</p>
      ) : (
        items.map((item, idx) => (
          <div
            className="grid gap-3 rounded-lg border border-(--ui-stroke-tertiary) p-3"
            data-testid={`${id}-item-${idx}`}
            key={item.id}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[length:var(--conversation-text-font-size)] font-medium">
                {itemLabel} {idx + 1}
              </span>
              <Button
                aria-label={`${s.removeItem(itemLabel)} ${idx + 1}`}
                disabled={disabled}
                onClick={() => removeItem(idx)}
                size="sm"
                type="button"
                variant="ghost"
              >
                <Trash2 className="size-3.5" />
                {s.removeItem(itemLabel)}
              </Button>
            </div>
            <div className="grid gap-3">
              {subfields.map(sub => {
                const subId = `${id}-${item.id}-${sub.key}`
                const isSecret = sub.type === 'secret'
                const env = isSecret ? itemSecretEnv(field, item.id, sub.key) : undefined
                const hasValue = isSecret ? Boolean(field.item_secrets?.[item.id]?.[sub.key]?.has_value) : undefined
                const subField = subfieldToField(sub, undefined, env, hasValue)
                const SubControl = FIELD_CONTROLS[sub.type]
                const subLabel = fieldLabel(subField)
                const subDescription =
                  joinSentences(sub.description, isSecret && env ? s.secretStoredAs(env) : '') || undefined

                return (
                  <div className="grid gap-1" key={sub.key}>
                    <div className="inline-flex flex-wrap items-center gap-2">
                      <label className="text-[length:var(--conversation-caption-font-size)] font-medium" htmlFor={subId}>
                        {subLabel}
                      </label>
                      {sub.required && <Pill>{s.required}</Pill>}
                    </div>
                    <SubControl
                      disabled={disabled}
                      field={subField}
                      id={subId}
                      onChange={nextRaw => setSubValue(idx, sub.key, nextRaw, isSecret)}
                      raw={isSecret ? (item.secrets[sub.key] ?? '') : (item.values[sub.key] ?? '')}
                      secretSetHint={secretSetHint}
                    />
                    {subDescription && (
                      <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
                        {subDescription}
                      </p>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        ))
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={disabled || atLimit} onClick={addItem} size="sm" type="button" variant="outline">
          <Plus className="size-3.5" />
          {s.addItem(itemLabel)}
        </Button>
        {atLimit && typeof field.max_items === 'number' && (
          <span className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {s.maxItemsReached(field.max_items)}
          </span>
        )}
      </div>
    </div>
  )
}

/** Field type → control. Adding a manifest type means one row here, one in
 *  INITIAL_TEXT and one in COERCE — never a branch in the renderer. */
export const FIELD_CONTROLS: Record<PluginSettingFieldType, (props: ControlProps) => ReactNode> = {
  boolean: BooleanControl,
  enum: EnumControl,
  json: JsonControl,
  number: NumberControl,
  object_list: ObjectListControl,
  secret: SecretControl,
  string: StringControl
}

export function initialDraft(fields: PluginSettingField[]): PluginSettingsDraft {
  return Object.fromEntries(fields.map(field => [field.key, INITIAL_TEXT[field.type](field)]))
}

function collectObjectListChanges(
  field: PluginSettingField,
  raw: string,
  initialRaw: string,
  secrets: Record<string, string>
): { changed: boolean; value?: Record<string, unknown>[] } {
  const items = parseObjectListDraft(raw)
  const subfields = field.fields ?? []
  const itemLabel = field.item_label?.trim() || 'Item'

  const coerceItems = (list: ObjectListDraftItem[]) =>
    list.map((item, idx) => {
      const coerced: Record<string, unknown> = { id: item.id }

      for (const sub of subfields) {
        if (sub.type === 'secret') {
          continue
        }

        const subField = subfieldToField(sub, undefined)

        try {
          coerced[sub.key] = COERCE[sub.type](item.values[sub.key] ?? '', subField)
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err)

          throw new Error(`${itemLabel} ${idx + 1} · ${message}`)
        }
      }

      return coerced
    })

  // Validate all non-secret values before populating any secrets map.
  const nextCoerced = coerceItems(items)
  const initialCoerced = coerceItems(parseObjectListDraft(initialRaw))

  for (const item of items) {
    for (const sub of subfields) {
      if (sub.type !== 'secret') {
        continue
      }

      const secretVal = item.secrets[sub.key] ?? ''

      if (secretVal) {
        secrets[itemSecretEnv(field, item.id, sub.key)] = secretVal
      }
    }
  }

  const changed = JSON.stringify(nextCoerced) !== JSON.stringify(initialCoerced)

  return changed ? { changed: true, value: nextCoerced } : { changed: false }
}

/** Split a draft into the two payloads: coerced non-secret values that
 *  CHANGED, and non-blank secrets keyed by their `.env` name. Throws the first
 *  field's validation error. */
export function collectChanges(fields: PluginSettingField[], draft: PluginSettingsDraft): PluginSettingsSave {
  const initial = initialDraft(fields)
  const values: Record<string, unknown> = {}
  const secrets: Record<string, string> = {}

  for (const field of fields) {
    const raw = draft[field.key] ?? ''

    if (field.type === 'secret') {
      if (raw && field.env) {
        secrets[field.env] = raw
      }

      continue
    }

    if (field.type === 'object_list') {
      const result = collectObjectListChanges(field, raw, initial[field.key] ?? '[]', secrets)

      if (result.changed && result.value !== undefined) {
        values[field.key] = result.value
      }

      continue
    }

    if (raw !== initial[field.key]) {
      values[field.key] = COERCE[field.type](raw, field)
    }
  }

  return { values, secrets }
}

export function PluginSettingsForm({
  fields,
  idPrefix,
  disabled,
  intro,
  onSave,
  title
}: {
  fields: PluginSettingField[]
  idPrefix: string
  disabled: boolean
  /** Lead copy under the page heading (the plugin's description). */
  intro?: ReactNode
  /** Resolves true when everything landed; the form then re-seeds from `fields`. */
  onSave: (changes: PluginSettingsSave) => Promise<boolean>
  /** Page title; the Settings breadcrumb owns it, embedded callers show it. */
  title: string
}) {
  const { t } = useI18n()
  const s = t.skills.plugins.settingsForm
  const seed = useMemo(() => initialDraft(fields), [fields])
  const [draft, setDraft] = useState<PluginSettingsDraft>(seed)
  const [seedRef, setSeedRef] = useState(seed)
  const [error, setError] = useState<null | string>(null)
  const [saving, setSaving] = useState(false)

  // The row's refreshed copy re-seeds the form (a saved value becomes the new baseline).
  if (seedRef !== seed) {
    setSeedRef(seed)
    setDraft(seed)
  }

  const dirty = fields.some(field => (draft[field.key] ?? '') !== seed[field.key])

  const save = async () => {
    let changes: PluginSettingsSave

    try {
      changes = collectChanges(fields, draft)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))

      return
    }

    setError(null)
    setSaving(true)

    try {
      if (await onSave(changes)) {
        // Secrets are never echoed back; clear them so the placeholder shows "set".
        setDraft(current =>
          Object.fromEntries(
            fields.map(field => {
              if (field.type === 'secret') {
                return [field.key, '']
              }

              if (field.type === 'object_list') {
                return [field.key, clearObjectListSecrets(current[field.key] ?? '[]')]
              }

              return [field.key, current[field.key] ?? '']
            })
          )
        )
      }
    } finally {
      setSaving(false)
    }
  }

  return (
    <form
      data-testid={`${idPrefix}-settings-form`}
      onSubmit={event => {
        event.preventDefault()
        void save()
      }}
    >
      {/* The page's one action rides the heading row, like every Settings page
          with a primary action (Passwords & Logins' Add): never mid-canvas. */}
      <SectionHeading
        aside={
          <Button className="gap-1.5" disabled={disabled || saving || !dirty} size="sm" type="submit">
            {saving ? <Loader2 className="size-3.5 animate-spin" /> : <Save className="size-3.5" />}
            {s.save}
          </Button>
        }
        icon={SlidersHorizontal}
        page
        title={title}
      />
      {intro}
      {error && (
        <p className="mb-1 text-[length:var(--conversation-caption-font-size)] text-destructive" role="alert">
          {error}
        </p>
      )}
      <SettingsCard classicClassName="">
        {fields.map(field => {
          const id = `${idPrefix}-${field.key}`
          const Control = FIELD_CONTROLS[field.type]
          const label = fieldLabel(field)

          const control = (
            <Control
              disabled={disabled || saving}
              field={field}
              id={id}
              onChange={raw => setDraft(current => ({ ...current, [field.key]: raw }))}
              raw={draft[field.key] ?? ''}
              secretSetHint={s.secretSet}
            />
          )

          const description =
            joinSentences(field.description, field.type === 'secret' && field.env ? s.secretStoredAs(field.env) : '') ||
            undefined

          const rowTitle = (
            <span className="inline-flex flex-wrap items-center gap-2">
              <label htmlFor={id}>{label}</label>
              {field.required && <Pill>{s.required}</Pill>}
            </span>
          )

          // Editors too big for the control column take the full width under
          // the description, as native config rows do.
          return field.type === 'json' || field.type === 'object_list' ? (
            <ListRow
              below={<div className="mt-3">{control}</div>}
              data-tour={`plugin-field-${field.key}`}
              description={description}
              key={field.key}
              title={rowTitle}
              wide
            />
          ) : (
            <ListRow
              action={control}
              data-tour={`plugin-field-${field.key}`}
              description={description}
              key={field.key}
              title={rowTitle}
            />
          )
        })}
      </SettingsCard>
    </form>
  )
}

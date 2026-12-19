import { readSmsDraft, type SmsDraft, smsFields, smsLimitsEdit, supportsSmsLimits } from '@hermes/shared/sms-limits'
import { useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { ErrorBanner } from '@/components/ui/error-state'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { getHermesConfigRecord, type ProfileScope, retainConfigReadOrigin, saveHermesConfigRecord } from '@/hermes'
import { useI18n } from '@/i18n'

interface EditorProps {
  initial: SmsDraft
  onClose: (saved: boolean) => void
  onSaving: (saving: boolean) => void
  saving: boolean
  scopeProfile?: ProfileScope
}

function Editor({ initial, onClose, onSaving, saving, scopeProfile }: EditorProps) {
  const { t } = useI18n()
  const copy = t.messaging.smsLimits
  const id = useId()
  const [enabled, setEnabled] = useState(initial.enabled)
  const [values, setValues] = useState(initial.values)
  const [failure, setFailure] = useState('')
  const { errors, patch, cutoff } = smsLimitsEdit(initial, enabled, values)

  async function save() {
    if (!patch || saving) {
      return
    }
    onSaving(true)
    setFailure('')
    try {
      await saveHermesConfigRecord(retainConfigReadOrigin(patch, initial), scopeProfile)
      onClose(true)
    } catch (error) {
      setFailure(error instanceof Error ? error.message : t.common.error)
    } finally {
      onSaving(false)
    }
  }

  return (
    <div className="mt-3 grid gap-3">
      <div className="flex items-center justify-between gap-3">
        <label className="text-sm font-medium" htmlFor={id}>
          {copy.enable}
        </label>
        <Switch
          aria-label={copy.enable}
          checked={enabled}
          disabled={saving}
          id={id}
          onCheckedChange={setEnabled}
          size="xs"
        />
      </div>
      <p className="text-xs text-muted-foreground">{copy.note}</p>
      {enabled && (
        <>
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,12rem),1fr))] gap-3">
            {smsFields.map(([key]) => {
              const problem = errors[key]
              const money = key.endsWith('_cents')
              const fieldId = `${id}-${key}`

              return (
                <div className="grid min-w-0 content-start gap-1" key={key}>
                  <label className="text-xs" htmlFor={fieldId}>
                    {copy[key]}
                  </label>
                  <Input
                    aria-describedby={problem ? `${fieldId}-error` : undefined}
                    aria-invalid={!!problem}
                    disabled={saving}
                    id={fieldId}
                    inputMode={money ? 'decimal' : 'numeric'}
                    onChange={event => setValues({ ...values, [key]: event.target.value })}
                    prefix={money ? '$' : undefined}
                    size="sm"
                    value={values[key]}
                  />
                  {problem && (
                    <span className="text-xs text-destructive" id={`${fieldId}-error`}>
                      {copy[problem]}
                    </span>
                  )}
                </div>
              )
            })}
          </div>
          <p className="text-xs text-muted-foreground">{copy.zero}</p>
          {cutoff && (
            <output className="text-sm font-medium tabular-nums">
              {copy.cutoff} <bdi>${cutoff}</bdi>
            </output>
          )}
        </>
      )}
      {failure && <ErrorBanner>{failure}</ErrorBanner>}
      <div className="flex justify-end gap-2">
        <Button disabled={saving} onClick={() => onClose(false)} size="sm" variant="ghost">
          {t.common.cancel}
        </Button>
        <Button disabled={saving || !patch} onClick={() => void save()} size="sm">
          {saving ? t.common.saving : t.common.save}
        </Button>
      </div>
    </div>
  )
}

export function SmsLimits({
  platform,
  scopeProfile
}: {
  platform: Parameters<typeof supportsSmsLimits>[0]
  scopeProfile?: ProfileScope
}) {
  return supportsSmsLimits(platform) ? <LimitsPanel scopeProfile={scopeProfile} /> : null
}

function LimitsPanel({ scopeProfile }: { scopeProfile?: ProfileScope }) {
  const { t } = useI18n()
  const copy = t.messaging.smsLimits
  const [initial, setInitial] = useState<SmsDraft | null>(null)
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [failure, setFailure] = useState('')

  async function toggle() {
    if (initial) {
      setInitial(null)
      return
    }
    setSaved(false)
    setLoading(true)
    setFailure('')
    try {
      const config = await getHermesConfigRecord(scopeProfile)
      const draft = readSmsDraft(config)
      if (draft) {
        setInitial(retainConfigReadOrigin(draft, config))
      } else {
        setFailure(copy.invalid)
      }
    } catch (error) {
      setFailure(error instanceof Error ? error.message : t.messaging.loadFailed)
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="min-w-0">
      <Button
        aria-expanded={!!initial}
        disabled={loading || saving}
        onClick={() => void toggle()}
        size="sm"
        variant="ghost"
      >
        <DisclosureCaret open={!!initial} />
        {copy.title}
      </Button>
      {loading && (
        <span className="text-xs" role="status">
          {t.common.loading}
        </span>
      )}
      {saved && (
        <span className="text-xs text-muted-foreground" role="status">
          {t.messaging.saved}
        </span>
      )}
      {failure && <ErrorBanner>{failure}</ErrorBanner>}
      {initial && (
        <Editor
          initial={initial}
          onClose={success => {
            setInitial(null)
            setSaved(success)
          }}
          onSaving={setSaving}
          saving={saving}
          scopeProfile={scopeProfile}
        />
      )}
    </section>
  )
}

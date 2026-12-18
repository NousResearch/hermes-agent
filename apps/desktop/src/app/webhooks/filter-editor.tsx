import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { previewWebhookFilters, type WebhookFilterOp, type WebhookFilterPreviewResponse } from '@/hermes'
import { useI18n } from '@/i18n'
import { Plus, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { notify, notifyError } from '@/store/notifications'

import {
  FILTER_OPS,
  type FilterFieldKey,
  type FilterRow,
  type FilterSampleKey,
  rowsToSpecs,
  SLACK_MESSAGE_PRESET,
  VALUELESS_OPS
} from './filter-presets'

const FIELD_KEYS: readonly FilterFieldKey[] = ['type', 'author', 'thread', 'channel']
const SAMPLE_KEYS: readonly FilterSampleKey[] = ['root', 'reply', 'noAuthor']
const TRIGGER_CLASS = 'h-8 w-auto max-w-full shrink-0 rounded-md text-xs'

// A trigger as wide as its longest option in the current language, so every row's field and check
// line up, nothing is cut at the dialog's normal width, and picking another option never moves the
// row. Below that width the trigger can still give way (max-w-full) instead of overflowing.
function SizedValue({ children, labels }: { children: string; labels: readonly string[] }) {
  return (
    <span className="grid min-w-0 overflow-hidden text-start">
      <span className="col-start-1 row-start-1 truncate">
        <SelectValue>{children}</SelectValue>
      </span>
      {labels.map(label => (
        <span aria-hidden className="invisible col-start-1 row-start-1 h-0 whitespace-nowrap" key={label}>
          {label}
        </span>
      ))}
    </span>
  )
}

interface WebhookFilterEditorProps {
  onChange: (rows: FilterRow[]) => void
  /** The backend owner the route will be created on; the preview runs against the same one. */
  profile: string
  rows: FilterRow[]
}

// Typed route filters plus a dry run against a redacted sample. The preview goes
// through the gateway's own pure matcher; it stores nothing and never runs a
// script, agent or tool.
export function WebhookFilterEditor({ onChange, profile, rows }: WebhookFilterEditorProps) {
  const { t } = useI18n()
  const f = t.webhooks.filters
  const preset = SLACK_MESSAGE_PRESET
  const [sample, setSample] = useState<FilterSampleKey>('root')
  const [result, setResult] = useState<null | WebhookFilterPreviewResponse>(null)
  const [previewing, setPreviewing] = useState(false)
  // Bumped on every edit: a verdict is only shown for the exact rows and sample it was computed on,
  // so an edit clears it and a preview still in flight when the rows change is dropped.
  const generation = useRef(0)
  const mounted = useRef(true)

  // Closing the dialog or switching profiles unmounts the editor: a preview still in flight must
  // not paint a verdict or post an error over the next screen. Set in setup too, so StrictMode's
  // rehearsal (mount, cleanup, mount) leaves the editor live.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle ownership flag, not an atom mirror
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
      generation.current += 1
    }
  }, [])

  const setRows = useCallback(
    (next: FilterRow[]) => {
      generation.current += 1
      setResult(null)
      onChange(next)
    },
    [onChange]
  )

  const update = useCallback(
    (index: number, patch: Partial<FilterRow>) =>
      setRows(rows.map((row, i) => (i === index ? { ...row, ...patch } : row))),
    [rows, setRows]
  )

  const pickSample = useCallback((value: FilterSampleKey) => {
    generation.current += 1
    setResult(null)
    setSample(value)
  }, [])

  const runPreview = useCallback(async () => {
    const run = ++generation.current
    setResult(null)
    setPreviewing(true)

    try {
      const next = await previewWebhookFilters({ filters: rowsToSpecs(rows), sample: preset.samples[sample] }, profile)

      if (run === generation.current) {
        setResult(next)
      }
    } catch (err) {
      if (run === generation.current) {
        // A 422 can also be a validation error. Match only the preview endpoint's own details.
        const detail = err instanceof Error ? err.message : String(err)
        if (detail.includes('Preview stopped: a regex check took too long on this sample.')) {
          notify({ kind: 'error', message: f.previewTimeout })
        } else if (detail.includes('Other previews are still running. Try again shortly.')) {
          notify({ kind: 'error', message: f.previewBusy })
        } else {
          notifyError(err, f.previewFailed)
        }
      }
    } finally {
      if (mounted.current) {
        setPreviewing(false)
      }
    }
  }, [f.previewBusy, f.previewFailed, f.previewTimeout, preset, profile, rows, sample])

  const fieldLabel = (path: string) => {
    const key = FIELD_KEYS.find(k => preset.fields[k] === path)

    return key ? f.fields[key] : path
  }

  const fieldLabels = FIELD_KEYS.map(key => f.fields[key])
  const opLabels = FILTER_OPS.map(op => f.ops[op])

  return (
    <div className="grid gap-2" data-testid="webhook-filter-editor">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-foreground">{f.title}</span>
        <div className="flex gap-1">
          {rows.length === 0 && (
            <Button onClick={() => setRows(preset.starter)} size="sm" type="button" variant="ghost">
              {f.slackStarter}
            </Button>
          )}
          <Button
            onClick={() => setRows([...rows, { field: preset.fields.author, op: 'equals', value: '' }])}
            size="sm"
            type="button"
            variant="ghost"
          >
            <Plus />
            {f.add}
          </Button>
        </div>
      </div>
      <p className="text-[0.7rem] text-muted-foreground">{f.hint}</p>

      {rows.map((row, index) => {
        const verdict = result?.results[index]

        return (
          <div className="grid gap-1" data-testid="webhook-filter-row" key={index}>
            <div className="flex flex-wrap items-center gap-1.5">
              <Select onValueChange={value => update(index, { field: value })} value={row.field}>
                <SelectTrigger aria-label={f.field} className={TRIGGER_CLASS}>
                  <SizedValue labels={fieldLabels}>{fieldLabel(row.field)}</SizedValue>
                </SelectTrigger>
                <SelectContent>
                  {FIELD_KEYS.map(key => (
                    <SelectItem key={key} value={preset.fields[key]}>
                      {f.fields[key]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Select onValueChange={value => update(index, { op: value as WebhookFilterOp })} value={row.op}>
                <SelectTrigger aria-label={f.check} className={TRIGGER_CLASS}>
                  <SizedValue labels={opLabels}>{f.ops[row.op]}</SizedValue>
                </SelectTrigger>
                <SelectContent>
                  {FILTER_OPS.map(op => (
                    <SelectItem key={op} value={op}>
                      {f.ops[op]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {/* The value takes the rest of the line and drops to its own line before it would cut
                  an ID short; dir=auto keeps a Latin ID's start in view inside an RTL form. */}
              <div className="flex min-w-56 flex-1 basis-56 items-center gap-1.5">
                <Input
                  aria-label={f.value}
                  className="h-8 min-w-0 flex-1 text-xs"
                  dir="auto"
                  disabled={VALUELESS_OPS.has(row.op)}
                  onChange={e => update(index, { value: e.target.value })}
                  value={VALUELESS_OPS.has(row.op) ? '' : row.value}
                />
                <Button
                  aria-label={f.remove}
                  onClick={() => setRows(rows.filter((_, i) => i !== index))}
                  size="icon-sm"
                  type="button"
                  variant="ghost"
                >
                  <Trash2 />
                </Button>
              </div>
            </div>
            {verdict && (
              <span
                className={cn('text-[0.7rem]', verdict.matched ? 'text-ds-success' : 'text-ds-warning')}
                data-reason={verdict.reason}
                data-testid="webhook-filter-verdict"
              >
                {f.reasons[verdict.reason] ?? verdict.reason}
              </span>
            )}
          </div>
        )
      })}

      {rows.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <Select onValueChange={value => pickSample(value as FilterSampleKey)} value={sample}>
            <SelectTrigger aria-label={f.sample} className={TRIGGER_CLASS}>
              <SizedValue labels={SAMPLE_KEYS.map(key => f.samples[key])}>{f.samples[sample]}</SizedValue>
            </SelectTrigger>
            <SelectContent>
              {SAMPLE_KEYS.map(key => (
                <SelectItem key={key} value={key}>
                  {f.samples[key]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button disabled={previewing} onClick={() => void runPreview()} size="sm" type="button" variant="secondary">
            {f.preview}
          </Button>
          {result && (
            <span
              className={cn('text-xs font-medium', result.matched ? 'text-ds-success' : 'text-ds-warning')}
              data-testid="webhook-filter-outcome"
            >
              {result.matched ? f.wouldRun : f.wouldIgnore}
            </span>
          )}
        </div>
      )}
      {rows.length > 0 && <p className="text-[0.7rem] text-muted-foreground">{f.previewHint}</p>}
    </div>
  )
}

import { useCallback, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { previewWebhookFilters, type WebhookFilterOp, type WebhookFilterPreviewResponse } from '@/hermes'
import { useI18n } from '@/i18n'
import { Plus, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'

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

interface WebhookFilterEditorProps {
  onChange: (rows: FilterRow[]) => void
  rows: FilterRow[]
}

// Typed route filters plus a dry run against a redacted sample. The preview goes
// through the gateway's own pure matcher; it stores nothing and never runs a
// script, agent or tool.
export function WebhookFilterEditor({ onChange, rows }: WebhookFilterEditorProps) {
  const { t } = useI18n()
  const f = t.webhooks.filters
  const preset = SLACK_MESSAGE_PRESET
  const [sample, setSample] = useState<FilterSampleKey>('root')
  const [result, setResult] = useState<null | WebhookFilterPreviewResponse>(null)
  const [previewing, setPreviewing] = useState(false)
  // Bumped on every edit: a verdict is only shown for the exact rows and sample it was computed on,
  // so an edit clears it and a preview still in flight when the rows change is dropped.
  const generation = useRef(0)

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
      const next = await previewWebhookFilters({ filters: rowsToSpecs(rows), sample: preset.samples[sample] })

      if (run === generation.current) {
        setResult(next)
      }
    } catch (err) {
      if (run === generation.current) {
        notifyError(err, f.previewFailed)
      }
    } finally {
      setPreviewing(false)
    }
  }, [f.previewFailed, preset, rows, sample])

  const fieldLabel = (path: string) => {
    const key = FIELD_KEYS.find(k => preset.fields[k] === path)

    return key ? f.fields[key] : path
  }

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
            <div className="grid grid-cols-[1.4fr_1fr_1.2fr_auto] items-center gap-1.5">
              <Select onValueChange={value => update(index, { field: value })} value={row.field}>
                <SelectTrigger aria-label={f.field} className="h-8 rounded-md text-xs">
                  <SelectValue>{fieldLabel(row.field)}</SelectValue>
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
                <SelectTrigger aria-label={f.check} className="h-8 rounded-md text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {FILTER_OPS.map(op => (
                    <SelectItem key={op} value={op}>
                      {f.ops[op]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Input
                aria-label={f.value}
                className="h-8 text-xs"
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
            <SelectTrigger aria-label={f.sample} className="h-8 w-44 rounded-md text-xs">
              <SelectValue />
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

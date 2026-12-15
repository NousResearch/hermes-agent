import type { KeptApp } from '@hermes/shared'
import { useEffect, useId, useState } from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { keepApp, type KeptAppUpkeep } from '@/store/kept-apps'
import { notify } from '@/store/notifications'

interface KeepAppDialogProps {
  /** The app this preview was kept as before: its choices are the starting point. */
  existing: KeptApp | null
  html: string
  onClose: () => void
  open: boolean
  source: string
  title: string
}

const UPKEEPS: readonly KeptAppUpkeep[] = ['static', 'stateful']

/** Keep a generated page as an app: the user names it, picks what it keeps, and opts into the
 *  internet. Nothing is preselected that costs or reaches out: internet starts off. */
export function KeepAppDialog({ existing, html, onClose, open, source, title }: KeepAppDialogProps) {
  const { t } = useI18n()
  const copy = t.artifactPreview.keepApp
  const id = useId()
  const [name, setName] = useState(title)
  const [upkeep, setUpkeep] = useState<KeptAppUpkeep>('stateful')
  const [network, setNetwork] = useState(false)

  useEffect(() => {
    if (open) {
      setName(existing?.title ?? title)
      setUpkeep(existing?.upkeep ?? 'stateful')
      setNetwork(existing?.network ?? false)
    }
  }, [existing, open, title])

  const hints = { static: copy.staticHint, stateful: copy.statefulHint }
  const labels = { static: copy.staticLabel, stateful: copy.statefulLabel }

  return (
    <ConfirmDialog
      busyLabel={copy.keeping}
      confirmLabel={existing ? copy.confirmUpdate : copy.confirm}
      description={copy.dialogDescription}
      onClose={onClose}
      onConfirm={async () => {
        const app = await keepApp({ html, network, source, title: name.trim() || title, upkeep })
        notify({ kind: 'success', message: copy.keptMessage(app.title, app.source_path), title: copy.kept })
      }}
      open={open}
      title={existing ? copy.dialogUpdateTitle : copy.dialogTitle}
    >
      <div className="grid gap-4" data-slot="keep-app-form">
        <Field htmlFor={`${id}-name`} label={copy.nameLabel}>
          <Input id={`${id}-name`} maxLength={120} onChange={event => setName(event.target.value)} value={name} />
        </Field>
        <fieldset className="grid gap-2">
          <legend className="mb-1.5 text-xs font-medium text-foreground">{copy.upkeepLabel}</legend>
          {UPKEEPS.map(value => (
            <label
              className={cn(
                'flex cursor-pointer gap-2.5 rounded-md border px-3 py-2',
                upkeep === value ? 'border-foreground/40 bg-accent/50' : 'border-border'
              )}
              data-upkeep={value}
              key={value}
            >
              <input
                checked={upkeep === value}
                className="mt-0.5"
                name={`${id}-upkeep`}
                onChange={() => setUpkeep(value)}
                type="radio"
                value={value}
              />
              <span className="grid gap-0.5">
                <span className="text-xs font-medium">{labels[value]}</span>
                <span className="text-[0.66rem] leading-4 text-muted-foreground">{hints[value]}</span>
              </span>
            </label>
          ))}
        </fieldset>
        <label className="flex cursor-pointer gap-2.5" data-slot="keep-app-network">
          <Checkbox checked={network} className="mt-0.5" onCheckedChange={next => setNetwork(next === true)} />
          <span className="grid gap-0.5">
            <span className="text-xs font-medium">{copy.networkLabel}</span>
            <span className="text-[0.66rem] leading-4 text-muted-foreground">{copy.networkHint}</span>
          </span>
        </label>
        <FieldHint>
          {copy.costNote} {copy.sourceNote}
        </FieldHint>
      </div>
    </ConfirmDialog>
  )
}

import type { KeptApp } from '@hermes/shared'
import { type FormEvent, useEffect, useId, useState } from 'react'

import { ActionStatus } from '@/components/ui/action-status'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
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
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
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
  const [status, setStatus] = useState<'done' | 'idle' | 'saving'>('idle')
  const [error, setError] = useState<null | string>(null)
  const busy = status !== 'idle'

  useEffect(() => {
    if (open) {
      setName(existing?.title ?? title)
      setUpkeep(existing?.upkeep ?? 'stateful')
      setNetwork(existing?.network ?? false)
      setStatus('idle')
      setError(null)
    }
  }, [existing, open, title])

  // A form, not a confirmation: only its submit (the Keep button, or Enter in the name field)
  // keeps the app. Space types into the name and toggles the choices, as anywhere else.
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    if (busy) {
      return
    }

    setStatus('saving')
    setError(null)

    try {
      const app = await keepApp({ html, network, source, title: name.trim() || title, upkeep })
      notify({ kind: 'success', message: copy.keptMessage(app.title, app.source_path), title: copy.kept })
      setStatus('done')
      onClose()
    } catch (reason) {
      setStatus('idle')
      setError(reason instanceof Error ? reason.message : t.errors.genericFailure)
    }
  }

  const hints = { static: copy.staticHint, stateful: copy.statefulHint }
  const labels = { static: copy.staticLabel, stateful: copy.statefulLabel }

  return (
    <Dialog onOpenChange={value => !value && !busy && onClose()} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{existing ? copy.dialogUpdateTitle : copy.dialogTitle}</DialogTitle>
          <DialogDescription>{copy.dialogDescription}</DialogDescription>
        </DialogHeader>
        <form className="grid gap-4" data-slot="keep-app-form" onSubmit={event => void submit(event)}>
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
              {!network && (
                <span className="text-[0.66rem] leading-4 text-muted-foreground" data-slot="keep-app-offline-limit">
                  {copy.offlineLimit}
                </span>
              )}
            </span>
          </label>
          <FieldHint>
            {copy.costNote} {copy.sourceNote}
          </FieldHint>
          {error && (
            <div
              className="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive"
              role="alert"
            >
              <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}
          <DialogFooter>
            <Button disabled={busy} onClick={onClose} type="button" variant="secondary">
              {t.common.cancel}
            </Button>
            <Button data-slot="keep-app-submit" disabled={busy} type="submit">
              <ActionStatus
                busy={copy.keeping}
                done={t.common.done}
                idle={existing ? copy.confirmUpdate : copy.confirm}
                state={status}
              />
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

import { type FormEvent, type ReactNode, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'

import { profileIdFor } from './catalog'
import { useMarketCopy } from './market-copy'

export interface AgentName {
  title: string
  id: string
}

interface NameFormProps {
  /** The next free name. */
  suggestion: AgentName
  isTaken: (id: string) => boolean
  busy: boolean
  /** The release to add is not checked yet, or cannot be added. */
  blocked: boolean
  error?: string
  children?: ReactNode
  onCancel: () => void
  onSubmit: (name: AgentName) => void
}

function NameForm({ suggestion, isTaken, busy, blocked, error, children, onCancel, onSubmit }: NameFormProps) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  const field = useId()
  const [first] = useState(suggestion)
  const [value, setValue] = useState(first.title)
  const [submitted, setSubmitted] = useState(false)
  const title = value.trim()
  const id = title === first.title ? first.id : profileIdFor(title)
  const invalid = id ? (isTaken(id) ? copy.taken : undefined) : copy.invalidName
  const message = (submitted && invalid) || error

  function submit(event: FormEvent) {
    event.preventDefault()
    setSubmitted(true)
    if (!busy && !blocked && !invalid) {
      onSubmit({ title, id })
    }
  }

  return (
    <form className="grid gap-4" onSubmit={submit}>
      <div className="grid gap-1.5">
        <label className="font-medium" htmlFor={field}>
          {copy.name}
        </label>
        <Input
          aria-describedby={message ? `${field}-error` : undefined}
          aria-invalid={Boolean(submitted && invalid)}
          autoFocus
          // Read only, not disabled: a disabled field would drop the focus while the agent is added.
          id={field}
          maxLength={64}
          onChange={event => setValue(event.target.value)}
          onFocus={event => event.target.select()}
          readOnly={busy}
          value={value}
        />
        {message && (
          <p className="text-destructive" id={`${field}-error`} role="alert">
            {message}
          </p>
        )}
      </div>
      {children}
      <DialogFooter>
        <Button disabled={busy} onClick={onCancel} type="button" variant="ghost">
          {t.common.cancel}
        </Button>
        <Button disabled={blocked} loading={busy} type="submit">
          {copy.add}
        </Button>
      </DialogFooter>
    </form>
  )
}

interface NameDialogProps extends NameFormProps {
  open: boolean
  /** Whether the agent's own name is what stopped the Add. */
  taken: boolean
  onClosed: () => void
}

/** Asks for a name only when the agent's own is not free, and for every further copy. */
export function NameDialog({ open, taken, onClosed, ...form }: NameDialogProps) {
  const copy = useMarketCopy()
  return (
    <Dialog onOpenChange={next => !next && !form.busy && form.onCancel()} open={open}>
      <DialogContent
        {...(taken ? {} : { 'aria-describedby': undefined })}
        className="max-w-sm"
        onCloseAutoFocus={event => {
          event.preventDefault()
          onClosed()
        }}
        showCloseButton={false}
      >
        <DialogHeader>
          <DialogTitle>{taken ? copy.nameTaken : copy.another}</DialogTitle>
          {taken && <DialogDescription>{copy.nameTakenNote}</DialogDescription>}
        </DialogHeader>
        <NameForm {...form} />
      </DialogContent>
    </Dialog>
  )
}

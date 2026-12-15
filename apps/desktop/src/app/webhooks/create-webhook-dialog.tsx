import { useQuery, type UseQueryResult } from '@tanstack/react-query'
import { useCallback, useState } from 'react'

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
import { Textarea } from '@/components/ui/textarea'
import { createWebhook, type CronJob, getCronJobs, setWebhookEnabled, type WebhookSignature } from '@/hermes'
import { useI18n } from '@/i18n'
import { notify, notifyError } from '@/store/notifications'

import { routineTitle } from '../routines/routine-model'
import { ListRow } from '../settings/primitives'

import { CopyValueRow } from './copy-value-row'
import { WEBHOOK_ROUTINES_QUERY_ROOT } from './webhook-queries'

const DELIVER_OPTIONS: readonly string[] = ['log', 'telegram', 'discord', 'slack', 'email', 'github_comment']
const SIGNATURE_OPTIONS: readonly WebhookSignature[] = ['generic', 'github', 'gitlab', 'linear']

/** What an incoming event does: start its own agent run, or run a routine the profile already has. */
type Destination = 'agent' | 'routine'

const splitList = (value: string) =>
  value
    .split(',')
    .map(item => item.trim())
    .filter(Boolean)

export type ProfileRoutines = UseQueryResult<CronJob[]>

/** The profile's routines, the targets a route may run. Shared by the dialog and the detail pane, which
 *  keep its status: a pending or failed read is never shown as "no routines". */
export function useProfileRoutines(backendProfile: string, enabled: boolean): ProfileRoutines {
  return useQuery<CronJob[]>({
    enabled,
    queryFn: () => getCronJobs(backendProfile),
    queryKey: [...WEBHOOK_ROUTINES_QUERY_ROOT, backendProfile]
  })
}

interface CreateWebhookDialogProps {
  backendProfile: string
  /** The backend's webhook list confirmed it binds a route to a routine. An older one drops the
   *  binding and saves a plain agent route, so the routine destination stays off until then. */
  routineRoutesSupported: boolean
  open: boolean
  onClose: () => void
  /** False once the profile owner unmounted: a late completion must not paint or toast. */
  isActive: () => boolean
  onCreated: () => void
}

export function CreateWebhookDialog({
  backendProfile,
  isActive,
  onClose,
  onCreated,
  open,
  routineRoutesSupported
}: CreateWebhookDialogProps) {
  const { t } = useI18n()
  const w = t.webhooks
  const r = w.routine

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [events, setEvents] = useState('')
  const [destination, setDestination] = useState<Destination>('agent')
  const [routineId, setRoutineId] = useState('')
  const [deliver, setDeliver] = useState('log')
  const [deliverOnly, setDeliverOnly] = useState(false)
  const [signature, setSignature] = useState<WebhookSignature>('generic')
  const [prompt, setPrompt] = useState('')
  const [skills, setSkills] = useState('')
  const [creating, setCreating] = useState(false)
  const [created, setCreated] = useState<{ secret: string; url: string } | null>(null)

  const routines = useProfileRoutines(backendProfile, open && routineRoutesSupported)
  const routineList = routines.data ?? []
  const toRoutine = routineRoutesSupported && destination === 'routine'

  // Loading, failed and empty are different answers; only a successful empty read says "none yet".
  const routinePlaceholder = routines.isError
    ? r.listFailed
    : routines.isPending
      ? t.common.loading
      : routineList.length
        ? r.routinePlaceholder
        : r.noRoutines

  const resetForm = useCallback(() => {
    setName('')
    setDescription('')
    setEvents('')
    setDestination('agent')
    setRoutineId('')
    setDeliver('log')
    setDeliverOnly(false)
    setSignature('generic')
    setPrompt('')
    setSkills('')
  }, [])

  const close = useCallback(() => {
    if (creating) {
      return
    }

    setCreated(null)
    onClose()
  }, [creating, onClose])

  const handleCreate = useCallback(async () => {
    if (!name.trim()) {
      notify({ kind: 'error', message: w.nameRequired })

      return
    }

    if (toRoutine && !routineId) {
      notify({ kind: 'error', message: r.routineRequired })

      return
    }

    setCreating(true)

    try {
      const eventsList = splitList(events)
      const skillsList = splitList(skills)

      // A routine run brings its own delivery and skills, and direct delivery cannot also run one, so
      // those fields are hidden for a routine and never sent.
      const target = toRoutine
        ? { cron_job: routineId }
        : {
            deliver,
            deliver_only: deliverOnly,
            skills: skillsList.length ? skillsList : undefined
          }

      const res = await createWebhook(
        {
          ...target,
          description: description.trim() || undefined,
          events: eventsList.length ? eventsList : undefined,
          name: name.trim(),
          prompt: prompt.trim() || undefined,
          signature
        },
        backendProfile
      )

      if (!isActive()) {
        return
      }

      // An older backend ignores cron_job and saves a plain agent route, which would start a separate
      // agent on every event. Never leave that enabled: turn it off and say so.
      if (toRoutine && res.cron_job !== routineId) {
        try {
          await setWebhookEnabled(res.name || name.trim(), false, backendProfile)
        } finally {
          if (isActive()) {
            notify({ kind: 'error', message: r.bindingRefused(res.name || name.trim()) })
            onCreated()
          }
        }

        return
      }

      notify({ kind: 'success', message: w.created })
      setCreated({ secret: res.secret, url: res.url })
      resetForm()
      onCreated()
    } catch (err) {
      if (isActive()) {
        notifyError(err, w.createFailed(''))
      }
    } finally {
      if (isActive()) {
        setCreating(false)
      }
    }
  }, [
    backendProfile,
    deliver,
    deliverOnly,
    description,
    events,
    isActive,
    name,
    onCreated,
    prompt,
    r,
    resetForm,
    routineId,
    signature,
    skills,
    toRoutine,
    w
  ])

  return (
    <Dialog onOpenChange={next => !next && close()} open={open}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{created ? w.createdTitle : w.newSubscription}</DialogTitle>
          {created && <DialogDescription>{w.createdSecretHint}</DialogDescription>}
        </DialogHeader>

        {created ? (
          <div className="grid gap-2">
            <ListRow action={<CopyValueRow copyLabel={w.copy} value={created.url} />} title={w.webhookUrl} wide />
            <ListRow action={<CopyValueRow copyLabel={w.copy} value={created.secret} />} title={w.secretOnce} wide />
            <DialogFooter>
              <Button onClick={close} size="sm">
                {w.done}
              </Button>
            </DialogFooter>
          </div>
        ) : (
          <form
            className="grid gap-4"
            onSubmit={e => {
              e.preventDefault()
              void handleCreate()
            }}
          >
            <div className="grid items-start gap-4 sm:grid-cols-2">
              <Field htmlFor="webhook-name" label={w.fieldName}>
                <Input
                  autoFocus
                  id="webhook-name"
                  onChange={e => setName(e.target.value)}
                  placeholder={w.fieldNamePlaceholder}
                  value={name}
                />
              </Field>
              <Field htmlFor="webhook-description" label={w.fieldDescription}>
                <Input
                  id="webhook-description"
                  onChange={e => setDescription(e.target.value)}
                  placeholder={w.fieldDescriptionPlaceholder}
                  value={description}
                />
              </Field>
            </div>

            <div className="grid items-start gap-4 sm:grid-cols-2">
              <Field htmlFor="webhook-destination" label={r.destination}>
                <Select onValueChange={value => setDestination(value as Destination)} value={destination}>
                  <SelectTrigger className="h-9 rounded-md" id="webhook-destination">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="agent">{r.destinationAgent}</SelectItem>
                    <SelectItem disabled={!routineRoutesSupported} value="routine">
                      {r.destinationRoutine}
                    </SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              {toRoutine && (
                <Field htmlFor="webhook-routine" label={r.routine}>
                  <Select disabled={!routineList.length} onValueChange={setRoutineId} value={routineId}>
                    <SelectTrigger className="h-9 rounded-md" id="webhook-routine">
                      <SelectValue placeholder={routinePlaceholder} />
                    </SelectTrigger>
                    <SelectContent>
                      {routineList.map(job => (
                        <SelectItem key={job.id} value={job.id}>
                          {routineTitle(job)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
              )}
            </div>
            {!routineRoutesSupported && <FieldHint>{r.routineUnsupported}</FieldHint>}
            {/* The picker's placeholder already says the read failed; this is the way back. */}
            {toRoutine && routines.isError && (
              <Button
                className="justify-self-start"
                onClick={() => void routines.refetch()}
                size="xs"
                type="button"
                variant="secondary"
              >
                {t.common.retry}
              </Button>
            )}
            {toRoutine && <FieldHint>{r.routineHint}</FieldHint>}

            <Field htmlFor="webhook-prompt" label={toRoutine ? r.eventContext : w.fieldPrompt}>
              <Textarea
                className="min-h-24"
                id="webhook-prompt"
                onChange={e => setPrompt(e.target.value)}
                placeholder={toRoutine ? r.eventContextPlaceholder : w.fieldPromptPlaceholder}
                value={prompt}
              />
            </Field>

            <div className="grid items-start gap-4 sm:grid-cols-2">
              <Field htmlFor="webhook-events" label={w.fieldEvents}>
                <Input
                  id="webhook-events"
                  onChange={e => setEvents(e.target.value)}
                  placeholder={w.fieldEventsPlaceholder}
                  value={events}
                />
              </Field>
              {!toRoutine && (
                <Field htmlFor="webhook-skills" label={w.fieldSkills}>
                  <Input
                    id="webhook-skills"
                    onChange={e => setSkills(e.target.value)}
                    placeholder={w.fieldSkillsPlaceholder}
                    value={skills}
                  />
                </Field>
              )}
            </div>

            {!toRoutine && (
              <div className="grid items-start gap-4 sm:grid-cols-2">
                <Field htmlFor="webhook-deliver" label={w.fieldDeliver}>
                  <Select onValueChange={setDeliver} value={deliver}>
                    <SelectTrigger className="h-9 rounded-md" id="webhook-deliver">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {DELIVER_OPTIONS.map(opt => (
                        <SelectItem key={opt} value={opt}>
                          {w.deliverOptions[opt] ?? opt}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
                <Field htmlFor="webhook-deliver-only" label={w.fieldDeliverOnly}>
                  <div className="flex h-9 items-center">
                    <Switch checked={deliverOnly} id="webhook-deliver-only" onCheckedChange={setDeliverOnly} />
                  </div>
                </Field>
              </div>
            )}

            <Field htmlFor="webhook-signature" label={w.fieldSignature}>
              <Select onValueChange={value => setSignature(value as WebhookSignature)} value={signature}>
                <SelectTrigger className="h-9 rounded-md" id="webhook-signature">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {SIGNATURE_OPTIONS.map(opt => (
                    <SelectItem key={opt} value={opt}>
                      {w.signatureOptions[opt] ?? opt}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <FieldHint>{w.fieldSignatureHint}</FieldHint>
            </Field>

            <DialogFooter>
              <Button disabled={creating} size="sm" type="submit">
                {creating ? w.creating : w.create}
              </Button>
            </DialogFooter>
          </form>
        )}
      </DialogContent>
    </Dialog>
  )
}

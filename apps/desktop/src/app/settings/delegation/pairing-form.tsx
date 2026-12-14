import { useQuery } from '@tanstack/react-query'
import { useId, useState } from 'react'

import {
  type DeviceAction,
  deviceHostname,
  type DeviceOffer,
  type DeviceScope,
  type DeviceState,
  readInvitation
} from '@/api/linked-devices'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

export type PairingMode = 'invite' | 'join'

interface FormProps {
  mode: PairingMode
  scope: DeviceScope
  state: DeviceState
  run: (action: DeviceAction) => void
  cancel: () => void
}

const useLabels = () => useI18n().t.settings.model.subagents.routing.devices
const fields = ['name', 'peer', 'root', 'project', 'url'] as const
const hints = { name: 'spark-0', peer: 'spark-1', project: 'project', root: '/home/me/project', url: 'https://…:8642' }
const slug = (text: string) =>
  text
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^[^a-z]+/, '')
    .slice(0, 48)

interface PermissionsProps {
  checked: boolean
  required: boolean
  onChange: (value: boolean) => void
}

export function Permissions({ checked, required, onChange }: PermissionsProps) {
  const labels = useLabels()
  const { t } = useI18n()
  const id = useId()

  return (
    <div className="flex items-center gap-2">
      <Checkbox checked={checked} id={id} onCheckedChange={value => onChange(value === true)} required={required} />
      <label htmlFor={id}>
        {labels.terminal} {required && `(${t.settings.model.subagents.routing.errors.required})`}
      </label>
    </div>
  )
}

interface ReviewProps extends FormProps {
  invitation?: string
  identity?: NonNullable<ReturnType<typeof readInvitation>>
}

function useDraft({ mode, scope, state, identity }: ReviewProps) {
  const first = state.devices[0]
  const { data: hostname = '' } = useQuery({
    enabled: !first && mode === 'invite',
    queryKey: ['device-hostname', scope],
    queryFn: () => deviceHostname(scope),
    retry: false,
    staleTime: Infinity
  })
  const [edits, setEdits] = useState<Partial<DeviceOffer>>({})
  const fixed = identity ?? first
  const root = first?.root ?? edits.root ?? state.suggestion?.root ?? ''
  const folder = root.split(/[/\\]/).filter(Boolean).at(-1) ?? ''
  const suggested = root === state.suggestion?.root ? state.suggestion.project : folder
  const draft = {
    name: fixed?.name ?? edits.name ?? slug(hostname),
    peer: identity?.peer ?? edits.peer ?? '',
    project: fixed?.project ?? edits.project ?? slug(suggested),
    root,
    url: edits.url ?? '',
    terminal: edits.terminal ?? false
  }

  return { draft, edits, setEdits, first, fixed }
}

function Review(props: ReviewProps) {
  const labels = useLabels()
  const { run, invitation, identity } = props
  const { draft, edits, setEdits, first, fixed } = useDraft(props)
  const complete = fields.every(field => draft[field].trim()) && (!fixed?.terminal || draft.terminal)

  return (
    <>
      {identity && (
        <p className="font-medium [overflow-wrap:anywhere]" dir="ltr">
          {identity.peer} → {identity.name} · {identity.project}
        </p>
      )}
      <div className="grid gap-3 [grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr))]">
        {fields.map(field => {
          if (identity && field !== 'root' && field !== 'url') {
            return null
          }

          return (
            <label className={cn('grid min-w-0 gap-1', field === 'root' && 'col-span-full')} key={field}>
              {labels[field]}
              <Input
                dir="ltr"
                maxLength={field === 'root' ? 4096 : field === 'url' ? 512 : 48}
                name={field}
                onChange={event => setEdits({ ...edits, [field]: event.target.value })}
                placeholder={hints[field]}
                readOnly={!!first && field !== 'peer' && field !== 'url'}
                value={draft[field]}
              />
            </label>
          )
        })}
      </div>
      <p className="text-muted-foreground">{labels.files}</p>
      {(!fixed || fixed.terminal) && (
        <Permissions
          checked={draft.terminal}
          onChange={terminal => setEdits({ ...edits, terminal })}
          required={!!fixed}
        />
      )}
      <Button
        className="justify-self-start"
        disabled={!complete}
        onClick={() => run({ action: 'offer', body: invitation ? { ...draft, invitation } : draft })}
        size="sm"
        type="button"
      >
        {identity ? labels.accept : labels.create}
      </Button>
    </>
  )
}

function Join(props: FormProps) {
  const labels = useLabels()
  const [code, setCode] = useState('')
  const invitation = code.trim()
  const identity = readInvitation(invitation)
  const first = props.state.devices[0]
  const conflict =
    first &&
    identity &&
    (first.name !== identity.name || first.project !== identity.project || first.terminal !== identity.terminal)
  const error = !identity
    ? labels.mismatch
    : identity.expires * 1000 <= Date.now()
      ? labels.expired
      : conflict
        ? labels.conflict
        : ''

  return (
    <>
      <label className="grid min-w-0 gap-1">
        {labels.invitation}
        <Input
          dir="ltr"
          name="invitation"
          onChange={event => setCode(event.target.value)}
          placeholder="H1.…"
          value={code}
        />
      </label>
      {invitation && error && (
        <p className="text-destructive" role="alert">
          {error}
        </p>
      )}
      {identity && !error && <Review {...props} identity={identity} invitation={invitation} key={invitation} />}
    </>
  )
}

export function PairingForm(props: FormProps) {
  const labels = useLabels()
  const { t } = useI18n()

  return (
    <div className="grid min-w-0 gap-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm font-medium">{props.mode === 'join' ? labels.join : labels.add}</p>
        <Button onClick={props.cancel} size="xs" type="button" variant="ghost">
          {t.common.cancel}
        </Button>
      </div>
      <p className="text-muted-foreground">{labels.setup}</p>
      {props.mode === 'join' ? <Join {...props} /> : <Review {...props} />}
    </div>
  )
}

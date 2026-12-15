import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import { MeetingAudioReadinessPanel } from '@/app/meet/audio-readiness-panel'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { CopyButton } from '@/components/ui/copy-button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import type { MeetCopy } from '@/i18n/types_meet'
import {
  buildMeetModes,
  type MeetConsentSnapshot,
  type MeetDestination,
  type MeetModeId,
  type MeetModeRow,
  type MeetPermission,
  type MeetSetting,
  type MeetStartRefusal,
  meetStartRefusal,
  type MeetUnavailableReason
} from '@/lib/meet-modes'
import { cn } from '@/lib/utils'
import {
  $meetInventory,
  $meetNotes,
  discardMeetNotes,
  loadMeetInventory,
  startMeetNotes,
  updateMeetNotes
} from '@/store/meet'
import { $activeProfile } from '@/store/profile'

const MODE_KEY: Record<MeetModeId, keyof MeetCopy['modes']> = {
  'typed-notes': 'typedNotes',
  'local-mic': 'localMic',
  'local-call': 'localCall',
  'cloud-transcription': 'cloudTranscription',
  'joining-bot': 'joiningBot'
}

const DESTINATION_KEY: Record<MeetDestination, keyof MeetCopy['destination']> = {
  'this-device': 'thisDevice',
  'external-service': 'externalService',
  'meeting-participants': 'meetingParticipants'
}

const PERMISSION_KEY: Record<MeetPermission, keyof MeetCopy['permission']> = {
  microphone: 'microphone',
  'system-audio': 'systemAudio',
  'meeting-admission': 'meetingAdmission',
  'external-account': 'externalAccount'
}

const REFUSAL_KEY: Record<MeetStartRefusal, keyof MeetCopy['refusal']> = {
  'no-consent': 'noConsent',
  'not-in-room': 'notInRoom',
  'mode-unavailable': 'modeUnavailable',
  'owner-changed': 'ownerChanged',
  'provider-changed': 'providerChanged',
  'audio-not-ready': 'audioNotReady'
}

function reasonText(m: MeetCopy, row: MeetModeRow): null | string {
  const reason: MeetUnavailableReason | null = row.reason

  switch (reason) {
    case null:
      return null
    case 'call-capture-in-plugin':
      return m.reason.callCaptureInPlugin(row.provider ?? '')
    case 'local-transcription-unverified':
      return m.reason.localTranscriptionUnverified
    case 'no-local-recorder':
      return m.reason.noLocalRecorder
    case 'transcription-on-gateway':
      return m.reason.transcriptionOnGateway
    case 'transcription-hosted':
      return m.reason.transcriptionHosted
    case 'no-call-capture-plugin':
      return m.reason.noCallCapturePlugin
    case 'cloud-off-by-default':
      return m.reason.cloudOffByDefault
    case 'bot-off-by-default':
      return m.reason.botOffByDefault
  }
}

function ModeRow({
  m,
  row,
  selected,
  onSelect
}: {
  m: MeetCopy
  row: MeetModeRow
  selected: boolean
  onSelect: () => void
}) {
  const permissions = row.permissions.length
    ? row.permissions.map(p => m.permission[PERMISSION_KEY[p]]).join(' · ')
    : m.permissionsNone

  const reason = reasonText(m, row)

  return (
    <label
      className={cn(
        'flex items-start gap-2 rounded-md border px-3 py-2 text-sm',
        row.available ? 'cursor-pointer' : 'cursor-not-allowed opacity-60',
        selected && 'border-primary'
      )}
      data-meet-mode={row.id}
    >
      <input
        aria-describedby={`meet-mode-${row.id}-detail`}
        checked={selected}
        className="mt-1"
        disabled={!row.available}
        name="meet-mode"
        onChange={onSelect}
        type="radio"
        value={row.id}
      />
      <span className="flex min-w-0 flex-col gap-0.5">
        <span className="font-medium">{m.modes[MODE_KEY[row.id]]}</span>
        <span className="text-muted-foreground text-xs" id={`meet-mode-${row.id}-detail`}>
          {m.destination[DESTINATION_KEY[row.destination]]} — {permissions}
          {row.provider && row.available ? ` — ${m.providerLabel(row.provider)}` : ''}
        </span>
        {reason ? (
          <span className="text-muted-foreground text-xs" data-meet-reason={row.reason ?? undefined}>
            {reason}
          </span>
        ) : null}
      </span>
    </label>
  )
}

function SettingChoice({
  m,
  value,
  onChange
}: {
  m: MeetCopy
  value: MeetSetting | null
  onChange: (v: MeetSetting) => void
}) {
  const options: [MeetSetting, string][] = [
    ['in-room', m.settingInRoom],
    ['remote', m.settingRemote],
    ['unsure', m.settingUnsure]
  ]

  return (
    <fieldset className="flex flex-col gap-1 text-sm">
      <legend className="mb-1 font-medium">{m.settingHeading}</legend>
      {options.map(([id, label]) => (
        <label className="flex items-center gap-2" key={id}>
          <input checked={value === id} name="meet-setting" onChange={() => onChange(id)} type="radio" value={id} />
          {label}
        </label>
      ))}
    </fieldset>
  )
}

function NotesView({ m, owner }: { m: MeetCopy; owner: string }) {
  const notes = useStore($meetNotes)

  if (!notes) {
    return null
  }

  // A profile switch must never surface another profile's notes.
  if (notes.owner !== owner) {
    return (
      <p className="text-sm" data-meet-owner-locked role="status">
        {m.ownerLocked(notes.owner)}
      </p>
    )
  }

  return (
    <div className="flex flex-col gap-2">
      <span className="text-sm font-medium">{m.notesHeading}</span>
      <Textarea
        aria-label={m.notesHeading}
        autoFocus
        className="min-h-40"
        onChange={event => updateMeetNotes(owner, event.target.value)}
        placeholder={m.notesPlaceholder}
        spellCheck
        value={notes.text}
      />
      <span className="text-muted-foreground text-xs">{m.notesUnsent}</span>
      <div className="flex gap-2">
        <CopyButton disabled={!notes.text} label={m.copyNotes} showLabel text={notes.text} />
        <Button onClick={() => discardMeetNotes()} type="button" variant="ghost">
          {m.discardNotes}
        </Button>
      </div>
    </div>
  )
}

/**
 * Consent-first, bot-free meeting notes. Every open starts from no consent and
 * no setting: the answers are never remembered across opens. Starting binds
 * the notes to the profile that started them; nothing is sent anywhere.
 */
/**
 * Explicit, user-opened mic test (WORK-037 readiness card). Open even when
 * transcription is unavailable: a working mic is reported apart from whether
 * any recorder may run. Remounted per owner by its parent.
 */
function MicTest({
  m,
  recordingOffReason,
  setting,
  onReadiness
}: {
  m: MeetCopy
  recordingOffReason: null | string
  setting: MeetSetting | null
  onReadiness: (readiness: MeetingAudioReadiness | null) => void
}) {
  const [open, setOpen] = useState(false)
  const [heard, setHeard] = useState(false)

  if (!open) {
    return (
      <Button className="self-start" onClick={() => setOpen(true)} type="button" variant="outline">
        {m.testMic}
      </Button>
    )
  }

  return (
    <div className="flex flex-col gap-1.5">
      {/* `copy` is left to the parent catalog integration; English fallback until then. */}
      <MeetingAudioReadinessPanel
        mode={setting === 'in-room' ? 'in-person' : 'online'}
        onDismiss={() => {
          setOpen(false)
          setHeard(false)
          onReadiness(null)
        }}
        onReadinessChange={readiness => {
          setHeard(readiness.mic.state === 'heard')
          onReadiness(readiness)
        }}
        systemAudio={{ state: 'unavailable' }}
      />
      {heard && recordingOffReason ? (
        <p className="text-muted-foreground text-xs" data-meet-mic-works-recording-off role="status">
          {m.micWorksRecordingOff(recordingOffReason)}
        </p>
      ) : null}
    </div>
  )
}

/**
 * Consent-first, bot-free meeting notes. Every open starts from no consent and
 * no setting: the answers are never remembered across opens. Starting binds
 * the notes to the profile that started them; nothing is sent anywhere.
 * Typed notes never wait on audio readiness; any audio capture needs the
 * readiness card's `canStart` on top of consent.
 */
function MeetSetup({ m, owner }: { m: MeetCopy; owner: string }) {
  const inventory = useStore($meetInventory)
  // No meeting recorder exists to wire (the backend inventory is read-only),
  // so the mic row stays off with its reason even when local STT is private.
  const rows = buildMeetModes(inventory, false)
  const [mode, setMode] = useState<MeetModeId>('typed-notes')
  const [setting, setSetting] = useState<MeetSetting | null>(null)
  const [consent, setConsent] = useState<MeetConsentSnapshot | null>(null)
  const [readiness, setReadiness] = useState<MeetingAudioReadiness | null>(null)
  const row = rows.find(r => r.id === mode)
  const audioReady = readiness?.canStart === true
  const refusal = meetStartRefusal({ audioReady, consent, current: { owner, row }, setting })
  // An unanswered setting is not a refusal yet; remote/unsure is.
  const showRefusal = refusal && (setting !== null || consent !== null)
  const micRow = rows.find(r => r.id === 'local-mic')
  const recordingOffReason = micRow && !micRow.available ? reasonText(m, micRow) : null

  return (
    <div className="flex flex-col gap-3">
      <span className="text-sm font-medium">{m.modesHeading}</span>
      <div className="flex flex-col gap-1.5" role="radiogroup">
        {rows.map(r => (
          <ModeRow
            key={r.id}
            m={m}
            onSelect={() => {
              setMode(r.id)
              setConsent(null)
            }}
            row={r}
            selected={mode === r.id}
          />
        ))}
      </div>
      <SettingChoice m={m} onChange={setSetting} value={setting} />
      <MicTest m={m} onReadiness={setReadiness} recordingOffReason={recordingOffReason} setting={setting} />
      <label className="flex items-center gap-2 text-sm">
        <Checkbox
          checked={consent !== null}
          onCheckedChange={checked =>
            setConsent(checked === true ? { owner, mode, provider: row?.provider ?? null } : null)
          }
        />
        {m.consentLabel}
      </label>
      {showRefusal ? (
        <p className="text-destructive text-xs" data-meet-refusal={refusal} role="alert">
          {m.refusal[REFUSAL_KEY[refusal]]}
        </p>
      ) : null}
      <DialogFooter>
        <Button
          disabled={refusal !== null || mode !== 'typed-notes'}
          onClick={() => {
            const live = { owner: $activeProfile.get(), row }

            if (meetStartRefusal({ audioReady, consent, current: live, setting }) === null) {
              startMeetNotes(owner)
            }
          }}
          type="button"
        >
          {m.start}
        </Button>
      </DialogFooter>
    </div>
  )
}

export function MeetDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useI18n()
  const m = t.meet
  const owner = useStore($activeProfile)
  const notes = useStore($meetNotes)

  useEffect(() => {
    if (open) {
      void loadMeetInventory(owner)
    }
  }, [open, owner])

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-lg" data-slot="meet-dialog">
        <DialogHeader>
          <DialogTitle>{m.title}</DialogTitle>
          <DialogDescription>{m.description}</DialogDescription>
        </DialogHeader>
        {/* Remounts per open, so consent and setting are always fresh. */}
        {/* Keyed by owner: a profile switch remounts, dropping consent, setting and readiness. */}
        {open && !notes ? <MeetSetup key={owner} m={m} owner={owner} /> : null}
        {open && notes ? <NotesView m={m} owner={owner} /> : null}
      </DialogContent>
    </Dialog>
  )
}

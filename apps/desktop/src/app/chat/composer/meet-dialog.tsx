import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import { MeetingAudioReadinessPanel } from '@/app/meet/audio-readiness-panel'
import {
  $callReminderDelivery,
  $callReminderOptInVersion,
  callRemindersEnabled,
  reminderScope,
  setCallRemindersEnabled
} from '@/app/meet/call-reminders'
import { useActiveRouteConnectionId } from '@/app/shell/approval-owner'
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
import { Switch } from '@/components/ui/switch'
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
  $meetNotice,
  $meetRecorderFactory,
  $meetRecording,
  cleanupMeetOnDismiss,
  clearMeetInventory,
  currentMeetOwner,
  discardMeetNotes,
  discardMeetRecording,
  loadMeetInventory,
  meetGatewayIdentity,
  type MeetOwner,
  meetOwnerKey,
  sameMeetOwner,
  startMeetNotes,
  startMeetRecording,
  updateMeetNotes
} from '@/store/meet'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { $activeSessionId, $connection, $selectedStoredSessionId } from '@/store/session'

import { MeetRecordingCard } from './meet-recording-card'
import { useComposerScope } from './scope'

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
    case 'no-local-recorder':
      return m.reason.noLocalRecorder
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

function NotesView({ m, owner }: { m: MeetCopy; owner: MeetOwner }) {
  const notes = useStore($meetNotes)

  if (!notes) {
    return null
  }

  // A profile or gateway switch must never surface another owner's notes.
  if (!sameMeetOwner(notes.owner, owner)) {
    return (
      <p className="text-sm" data-meet-owner-locked role="status">
        {m.ownerLocked(notes.owner.profile)}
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
const NO_SYSTEM_AUDIO = { state: 'unavailable' } as const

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
        systemAudio={NO_SYSTEM_AUDIO}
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
function MeetSetup({ m, owner, retry = false }: { m: MeetCopy; owner: MeetOwner; retry?: boolean }) {
  const inventory = useStore($meetInventory)
  // The mic row is an in-memory recording, independent of STT: on only when
  // a recorder is wired, never because transcription happens to be local.
  const recorderWired = useStore($meetRecorderFactory) !== null
  // A retry runs beside notes already taken: only the recording row is offered.
  const rows = buildMeetModes(inventory, recorderWired).filter(r => !retry || r.id === 'local-mic')
  const ownerKey = meetOwnerKey(owner)
  const [mode, setMode] = useState<MeetModeId>(retry ? 'local-mic' : 'typed-notes')
  const [setting, setSetting] = useState<MeetSetting | null>(null)
  const [consent, setConsent] = useState<MeetConsentSnapshot | null>(null)
  const [readiness, setReadiness] = useState<MeetingAudioReadiness | null>(null)
  const row = rows.find(r => r.id === mode)
  const audioReady = readiness?.mode === 'in-person' && readiness.micOnlyConfirmed && readiness.canStart
  const refusal = meetStartRefusal({ audioReady, consent, current: { owner: ownerKey, row }, setting })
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
      <SettingChoice
        m={m}
        onChange={next => {
          setSetting(next)
          if (mode === 'local-mic') {
            setConsent(null)
          }
        }}
        value={setting}
      />
      <MicTest m={m} onReadiness={setReadiness} recordingOffReason={recordingOffReason} setting={setting} />
      <label className="flex items-center gap-2 text-sm">
        <Checkbox
          checked={consent !== null}
          onCheckedChange={checked =>
            setConsent(checked === true ? { owner: ownerKey, mode, provider: row?.provider ?? null } : null)
          }
        />
        {mode === 'local-mic' ? m.recordingConsentLabel : m.consentLabel}
      </label>
      {showRefusal ? (
        <p className="text-destructive text-xs" data-meet-refusal={refusal} role="alert">
          {m.refusal[REFUSAL_KEY[refusal]]}
        </p>
      ) : null}
      <DialogFooter>
        <Button
          disabled={refusal !== null || (mode !== 'typed-notes' && mode !== 'local-mic')}
          onClick={() => {
            // Re-check against the live owner at press time: never start for
            // an owner that drifted since consent.
            const liveOwner = currentMeetOwner()
            const live = { owner: meetOwnerKey(liveOwner), row }

            if (meetStartRefusal({ audioReady, consent, current: live, setting }) !== null) {
              return
            }

            if (mode === 'local-mic' && readiness) {
              // A failed take holds no audio; drop it so the fresh attempt can start.
              if ($meetRecording.get()?.snapshot.state === 'failed') {
                discardMeetRecording()
              }

              void startMeetRecording(liveOwner, readiness)
            }

            startMeetNotes(liveOwner)
          }}
          type="button"
        >
          {mode === 'local-mic' ? m.startRecording : m.start}
        </Button>
      </DialogFooter>
    </div>
  )
}

/**
 * The agent a sessionless main draft sends under: `resolveNewChatOwnerRoute`,
 * subscribed to every input it reads (as the sidebar's draft row does). A
 * draft pinned to another agent whose activation failed keeps that route while
 * the window stays on the previous agent. Null for a composer with a session.
 */
function useMainDraftOwner(
  scope: ReturnType<typeof useComposerScope>,
  activeConnection: null | string
): { connectionId: null | string; profile: string } | null {
  const route = useStore($newChatRoute)
  const pinnedProfile = useStore($newChatProfile)
  const pinnedConnection = useStore($newChatConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const selectedSession = useStore($selectedStoredSessionId)
  const activeSession = useStore($activeSessionId)
  const isDraft = scope.target === 'main' && !scope.profile?.trim() && !selectedSession && !activeSession

  return useMemo(() => {
    // Named so the memo keys on every input the resolver reads without params.
    void route
    void pinnedConnection
    void activeConnection

    if (!isDraft) {
      return null
    }

    const owner = resolveNewChatOwnerRoute()

    return owner
      ? { connectionId: owner.connectionId.trim() || null, profile: normalizeProfileKey(owner.profile) }
      : { connectionId: null, profile: normalizeProfileKey(pinnedProfile || activeProfile) }
  }, [activeConnection, activeProfile, isDraft, pinnedConnection, pinnedProfile, route])
}

/**
 * The agent the composer's chat belongs to, when it is NOT the window's live
 * owner (a Bot chat or session tile on another profile or connection, or a
 * draft pinned to another agent). The Meet store only knows the window's
 * owner, so such a composer fails closed.
 */
function useForeignComposerAgent(profile: string): null | string {
  const scope = useComposerScope()
  const activeConnectionId = useActiveRouteConnectionId()
  const connection = useStore($connection)
  const draft = useMainDraftOwner(scope, activeConnectionId)
  const named = scope.profile?.trim()
  const owner = named ? { connectionId: scope.connectionId?.trim() || null, profile: named } : draft

  if (!owner) {
    return null
  }

  const activeConnection = activeConnectionId?.trim() || null

  const sameConnection =
    owner.connectionId === null ||
    owner.connectionId === activeConnection ||
    (owner.connectionId === LOCAL_CONNECTION_ID && activeConnection === null && connection?.mode === 'local')

  // A draft's route carries a normalized profile key; a scope keeps its name as given.
  const sameProfile = owner.profile === (named ? profile : normalizeProfileKey(profile))

  return sameProfile && sameConnection ? null : owner.profile
}

/** Opt-in, per gateway + profile, off by default: a local prompt when a meeting
 *  or calendar plugin reports this agent's call starting. Opens notes only. */
function CallReminderOptIn({ m, owner }: { m: MeetCopy; owner: MeetOwner }) {
  const version = useStore($callReminderOptInVersion)
  const delivery = useStore($callReminderDelivery)
  const scope = reminderScope(owner)
  const enabled = callRemindersEnabled(scope, version)
  // Never imply reminders work when the gateway refused or lacks the subscription.
  const problem = enabled && delivery.scope === scope ? delivery.state : null

  return (
    <label className="flex items-start gap-2 text-sm" data-meet-call-reminder-opt-in>
      <Switch
        checked={enabled}
        className="mt-0.5"
        onCheckedChange={checked => setCallRemindersEnabled(scope, checked)}
        size="xs"
      />
      <span className="flex flex-col gap-0.5">
        {m.reminder.optIn}
        <span className="text-muted-foreground text-xs">{m.reminder.optInDetail}</span>
        {problem === 'unsupported' || problem === 'failed' ? (
          <span className="text-xs text-destructive" data-meet-call-reminder-delivery={problem} role="status">
            {problem === 'unsupported' ? m.reminder.unsupported : m.reminder.failed}
          </span>
        ) : null}
      </span>
    </label>
  )
}

export function MeetDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useI18n()
  const m = t.meet
  const profile = useStore($activeGatewayProfile)
  const gateway = meetGatewayIdentity(useStore($connection))
  const owner: MeetOwner = { profile, gateway }
  const foreignAgent = useForeignComposerAgent(profile)
  const notes = useStore($meetNotes)
  const recording = useStore($meetRecording)
  const notice = useStore($meetNotice)
  const recorderWired = useStore($meetRecorderFactory) !== null
  const showMeeting = open && !foreignAgent
  const ownNotes = notes !== null && sameMeetOwner(notes.owner, owner)
  // Notes stay; a failed or discarded take can be tried again with fresh consent.
  const canRetryRecording = ownNotes && recorderWired && (!recording || recording.snapshot.state === 'failed')

  useEffect(() => {
    if (!showMeeting) {
      return
    }

    void loadMeetInventory(profile)

    return clearMeetInventory
  }, [gateway, profile, showMeeting])

  // Any way the dialog goes away (close button, Escape, outside click, or the
  // host unmounting it) discards the in-memory recording.
  // Other composer surfaces also mount a closed dialog. Only the instance
  // that actually opened may discard a recording when it goes away.
  useEffect(() => (open ? () => cleanupMeetOnDismiss() : undefined), [open])

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="flex max-h-[85vh] max-w-lg flex-col overflow-y-auto" data-slot="meet-dialog">
        <DialogHeader>
          <DialogTitle>{m.title}</DialogTitle>
          <DialogDescription>{m.description}</DialogDescription>
        </DialogHeader>
        {open && notice === 'recording-discarded' ? (
          <p className="text-muted-foreground text-xs" data-meet-notice={notice} role="status">
            {m.recording.discardedNotice}
          </p>
        ) : null}
        {open && foreignAgent ? (
          <p className="text-sm" data-meet-route-mismatch role="status">
            {m.routeMismatch(foreignAgent)}
          </p>
        ) : null}
        {showMeeting && recording ? <MeetRecordingCard m={m} owner={owner} /> : null}
        {/* Remounts per open, so consent and setting are always fresh. */}
        {/* Keyed by owner: a profile or gateway switch remounts, dropping consent, setting and readiness. */}
        {showMeeting && !notes ? <MeetSetup key={meetOwnerKey(owner)} m={m} owner={owner} /> : null}
        {showMeeting && notes ? <NotesView m={m} owner={owner} /> : null}
        {/* Keyed by the take: each failed attempt remounts, so every retry asks for consent again. */}
        {showMeeting && canRetryRecording ? (
          <MeetSetup key={`${meetOwnerKey(owner)}|retry|${recording?.startedAt ?? 'none'}`} m={m} owner={owner} retry />
        ) : null}
        {showMeeting ? <CallReminderOptIn m={m} owner={owner} /> : null}
      </DialogContent>
    </Dialog>
  )
}

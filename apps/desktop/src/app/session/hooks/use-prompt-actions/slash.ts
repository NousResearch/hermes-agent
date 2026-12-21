import { LOCAL_CONNECTION_ID, skillInvocationText } from '@hermes/shared'
import { mergeUsage, parseCommandDispatch, parseSlashCommand, randomUuid } from '@hermes/shared'
import { type MutableRefObject, useCallback, useRef } from 'react'

import { freezeCapabilityScope, profileScopeKey } from '@/api/client'
import { prepareDefaultNewSession, prepareNewSessionFor } from '@/app/session/new-session-route'
import { invalidateContextBreakdown } from '@/app/shell/hooks/use-context-breakdown'
import { getPendingMemoryWrites, getProfiles } from '@/hermes'
import type { Translations } from '@/i18n'
import { translateNow } from '@/i18n/runtime'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { sessionTitle } from '@/lib/chat-runtime'
import { mergeCompressedTranscript } from '@/lib/compressed-transcript'
import {
  type CommandsCatalogLike,
  type DesktopActionId,
  desktopCatalogAdvertises,
  desktopCatalogUserCommand,
  type DesktopCommandSurface,
  type DesktopPickerId,
  desktopRetiredSlashNotice,
  desktopSlashUnavailableMessage,
  desktopSubcommandUnavailableMessage,
  isDesktopSlashCommand,
  resolveDesktopCommand,
  submittedDesktopSlashName
} from '@/lib/desktop-slash-commands'
import { gatewayRefusalDetail, isMissingRpcMethod } from '@/lib/gateway-rpc'
import { type GuardedModelSwitchResult, surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import { isMissingPendingMemoryEndpoint } from '@/lib/pending-memory-endpoint'
import { applyReasoningSlashResult, reasoningSlashParams } from '@/lib/reasoning-slash'
import { setSessionYolo } from '@/lib/yolo-session'
import { openCommandPalettePage } from '@/store/command-palette'
import { markCompressDeferred } from '@/store/compaction'
import type { ComposerAttachment } from '@/store/composer'
import { beginProfilePick } from '@/store/default-profile'
import { noteCommittedDraftOwner } from '@/store/draft-url-sync'
import { activeGatewayConnectionId } from '@/store/gateway'
import { applyGoalStatusText } from '@/store/goals'
import { dismissNotification, notify, notifyError, RECOVERY_ACTIONS } from '@/store/notifications'
import { openPendingMemoryDialog } from '@/store/pending-memory'
import { $petInfo } from '@/store/pet'
import {
  $petGallery,
  $petGalleryError,
  adoptPet,
  findKnownGalleryPet,
  setPetEnabled,
  setPetScale
} from '@/store/pet-gallery'
import { $petGenInput, openPetGenerate } from '@/store/pet-generate'
import {
  $activeGatewayProfile,
  captureNewChatSource,
  currentNewChatIntent,
  ensureGatewayProfile,
  invalidateNewChatIntent,
  normalizeProfileKey,
  pinNewChatProfile
} from '@/store/profile'
import {
  $connection,
  $sessions,
  $yoloActive,
  applySessionTitle,
  resolveComposerSessionKey,
  setActiveSessionId,
  setCurrentUsage,
  setModelPickerOpen,
  setSessionPickerOpen,
  setSessions,
  setYoloActive
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { ambientGatewayOwnsEverySession, sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute, profileScopeForSessionOwner, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'
import {
  applyWakeStartResult,
  applyWakeStatus,
  applyWakeStopResult,
  type WakeInputDeviceStatus,
  type WakeStartResponse,
  type WakeStatusResponse,
  type WakeStopResponse
} from '@/store/wake-word'
import type { SessionInfo } from '@/types/hermes'

import type {
  BrowserManageResponse,
  ClientSessionState,
  SessionCompressResponse,
  SessionTitleResponse,
  SlashExecResponse
} from '../../../types'
import type { CreateBackendSessionForSend } from '../use-session-actions/create-overrides'
import type { BranchTarget } from '../use-session-actions/options'
import { rememberedOwnerForResume } from '../use-session-actions/remembered-owner'
import { probeStoredSession } from '../use-session-actions/utils'

import { remoteBrowserManageRefusal } from './browser-manage-refusal'
import { adoptPreparedSubmission, preparedSubmissionKey } from './prepared-submissions'
import { queueKickoffIfSessionBusy } from './queue-if-busy'
import { resolveTargetSessionId } from './resolve-target-session'
import { desktopReadCommandHandlers } from './slash-desktop-commands'
import { createSlashMessage, type SlashAttachmentSync } from './slash-message'
import { sessionCommandHandlers } from './slash-session-commands'
import { stopInterruptParams } from './stop-turn'
import { captureSubmissionDestination, destinationAfterCreate } from './submission-destination'
import {
  type GatewayRequest,
  isSessionIdCandidate,
  renderCommandsCatalog,
  renderRpcResult,
  slashStatusText,
  type SubmitTextOptions,
  withSessionNotFoundResume
} from './utils'

// Manual compression is LLM-bound and routinely outlives the desktop's 30s
// default WS request timeout on large sessions. The gateway blocks its own
// compute-host wait for up to compression.context_total_ceiling_seconds + 30s
// (capped at 630s, tui_gateway/server.py _COMPUTE_HOST_COMPRESS_WAIT_CAP_SECS)
// and then answers `status: 'pending'` rather than an error, so this budget
// must sit above that cap or the desktop reports a false timeout while the
// host is still compressing (#97948).
export const SESSION_COMPRESS_TIMEOUT_MS = 660_000
const WAKE_START_TIMEOUT_MS = 180_000

const compressNoticeAction = (summary: NonNullable<SessionCompressResponse['summary']>) =>
  summary.blocked_by_data_policy ? { action: RECOVERY_ACTIONS.openCompressionModel() } : {}

const wakeDeviceLabel = (device?: WakeInputDeviceStatus): string => {
  if (!device) {
    return 'system default'
  }

  const selector = device.selector
  const name = device.name?.trim() || (selector == null ? 'system default' : String(selector))

  return device.hostapi?.trim() ? `${name} (${device.hostapi.trim()})` : name
}

const renderWakeStatus = (status: WakeStatusResponse): string => {
  const lines = [
    'Wake Word Status',
    `State: ${status.listening ? 'LISTENING' : 'OFF'}`,
    `Phrase: "${status.phrase?.trim() || 'hey hermes'}"`,
    `Provider: ${status.provider?.trim() || 'unknown'}`,
    `Surface: ${status.owner_surface?.trim() || status.configured_surface?.trim() || 'auto'}`,
    `Input: ${wakeDeviceLabel(status.input_device)}`
  ]

  if (status.audio_silent) {
    lines.push('Audio: silent')
  }

  if (status.input_device?.error?.trim()) {
    lines.push(`Input error: ${status.input_device.error.trim()}`)
  }

  if (status.hint?.trim()) {
    lines.push(`Hint: ${status.hint.trim()}`)
  }

  return lines.join('\n')
}

/** Everything a slash handler needs about the invocation it's serving. */
interface SlashActionCtx {
  arg: string
  /** The explicit attachments riding this invocation (aliases re-dispatch with them). */
  attachments?: ComposerAttachment[]
  command: string
  name: string
  recordInput: boolean
  sessionHint?: string
  /** A user quick command (catalog-listed, not a registry name): it may alias /review or /refine. */
  userCommand?: boolean
}

interface SlashCommandDeps {
  activeSessionIdRef: MutableRefObject<string | null>
  appendSessionTextMessage: (
    sessionId: string,
    role: ChatMessage['role'],
    text: string,
    storedSessionId?: string | null
  ) => void
  // Forks the chat the command resolved against, never the foreground one.
  branchCurrentSession: (target?: BranchTarget) => Promise<boolean>
  busyRef: MutableRefObject<boolean>
  copy: Translations['desktop']
  createBackendSessionForSend: CreateBackendSessionForSend
  getRoutedStoredSessionId: () => null | string
  getRuntimeIdForStoredSession: (storedSessionId: string) => null | string
  handleSkinCommand: (arg: string) => string
  handoffSession: (
    platform: string,
    options?: { onProgress?: (state: string) => void; sessionId?: string }
  ) => Promise<{ ok: boolean; error?: string }>
  openMemoryGraph: () => void
  /** Puts a saved chat in front, as picking it in the Chats window does. */
  openPickedSession: (storedSessionId: string, session?: SessionInfo) => void
  refreshSessions: () => Promise<void>
  requestGateway: GatewayRequest
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  startFreshSessionDraft: (options?: { title?: string }) => void
  submitPromptText: (rawText: string, options?: SubmitTextOptions) => Promise<boolean>
  /** Stages a side RPC's (/btw, /background, /steer) attachments on the target session.
   *  Optional for attachment-free harnesses: staging without one refuses loudly. */
  syncAttachmentsForSubmit?: SlashAttachmentSync
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/** Local rows kept only for backends that predate a retirement (`/hatch` is now `/pet hatch`). */
const OLDER_BACKEND_ACTIONS: ReadonlySet<string> = new Set(['hatch'])

/** The /slash command dispatcher, extracted from usePromptActions. */
type CommandDispatch = NonNullable<ReturnType<typeof parseCommandDispatch>>

/** `/pet hatch`: open the pet generator overlay, a typed description seeding its prompt. */
function openPetGenerator(arg: string): void {
  const concept = arg.trim()

  // Open first: opening on a clean slate resets the generator, which would wipe a seeded prompt.
  openPetGenerate()

  if (concept) {
    $petGenInput.set(concept)
  }
}

const PET_TOGGLE_COPY = {
  hideFallback: 'Could not hide pet.',
  noneAvailable: 'No installed pet to show — use /pet list to pick one.',
  showFallback: 'Could not show pet.'
} as const

async function runPetOffCommand(requestGateway: GatewayRequest, render: (text: string) => Promise<void>): Promise<void> {
  const ok = await setPetEnabled(requestGateway, false, {
    fallback: PET_TOGGLE_COPY.hideFallback,
    noneAvailable: PET_TOGGLE_COPY.noneAvailable
  })

  await render(ok ? 'pet hidden' : $petGalleryError.get() || PET_TOGGLE_COPY.hideFallback)
}

async function runPetToggleCommand(
  requestGateway: GatewayRequest,
  render: (text: string) => Promise<void>
): Promise<void> {
  const currentlyEnabled = $petGallery.get()?.enabled ?? $petInfo.get().enabled
  const nextEnabled = !currentlyEnabled
  const fallback = nextEnabled ? PET_TOGGLE_COPY.showFallback : PET_TOGGLE_COPY.hideFallback
  const ok = await setPetEnabled(requestGateway, nextEnabled, {
    fallback,
    noneAvailable: PET_TOGGLE_COPY.noneAvailable
  })

  if (!ok) {
    await render($petGalleryError.get() || fallback)

    return
  }

  if (!nextEnabled) {
    await render('pet hidden')

    return
  }

  const activeName = $petInfo.get().displayName || $petGallery.get()?.active || $petInfo.get().slug

  await render(activeName ? `pet on (${activeName})` : 'pet on')
}

async function runPetSlugCommand(
  requestGateway: GatewayRequest,
  slug: string,
  render: (text: string) => Promise<void>
): Promise<void> {
  // Validate `/pet <slug>` against the cached or local-only gallery first so an
  // unknown slug fails cleanly without triggering a petdex fetch or download.
  const match = await findKnownGalleryPet(requestGateway, slug, `Could not look up "${slug}".`)

  if (!match) {
    await render($petGalleryError.get() || `Unknown pet "${slug}". Use /pet list to see available pets.`)

    return
  }

  const ok = await adoptPet(requestGateway, match.slug, `Could not adopt "${match.slug}".`)
  const label = match.displayName || match.slug

  await render(ok ? `pet: ${label} is out` : $petGalleryError.get() || `Could not adopt "${match.slug}".`)
}

function dispatchDisplayText(dispatch: CommandDispatch, message: string): string | undefined {
  const projected = 'display' in dispatch ? dispatch.display?.trim() : ''

  return projected || skillInvocationText(message) || undefined
}

export interface SlashCommandOptions extends SubmitTextOptions {
  recordInput?: boolean
  typed?: boolean
  // onAttachmentsUnconsumed (SubmitTextOptions): once per dispatch, only the unconsumed
  // attachments — never the command text — so a restore cannot re-run the command.
}

/** Options forwarded to a submit: the slash-only seams never reach the submit pipeline. */
function forwardableOptions(options: SlashCommandOptions | undefined): SubmitTextOptions {
  if (!options) {
    return {}
  }

  const {
    onAttachmentsUnconsumed: _unconsumed,
    recordInput: _recordInput,
    submitSlashPrompt: _submitSlashPrompt,
    syncSlashAttachments: _syncSlashAttachments,
    typed: _typed,
    ...rest
  } = options

  return rest
}

/**
 * Prove a late owner before a slash retry reads its journal entry, or a skill
 * kickoff journals it, under that owner. A retry that cannot prove its owner
 * refuses rather than re-running the command in the ambient scope; every other
 * command keeps its own refusal path (an exec path refuses through its routed
 * gateway and `/new` explains itself).
 */
async function settleLateSlashOwner(resolve: () => Promise<void>, retrying: boolean): Promise<void> {
  try {
    await resolve()
  } catch (err) {
    if (retrying) {
      throw err
    }
  }
}

type PreparedSlashMessage = Awaited<ReturnType<ReturnType<typeof createSlashMessage>>>

/** A side RPC's (prompt.btw / prompt.background) params from its prepared message. */
const sideRpcParams = ({ attachments, session_id, text }: PreparedSlashMessage) => ({
  session_id,
  text,
  ...(attachments?.length ? { attachments } : {})
})

const missingAttachmentSync = (async () => {
  throw new Error('slash attachments cannot be staged: no attachment sync was provided')
}) as unknown as SlashAttachmentSync

const BUSY_KICKOFF_TEXT = {
  queued: 'session busy — message queued to send when the current turn finishes',
  busy: 'session busy — stop the current reply first (Stop button or Esc), then send this command'
} as const

/** A refused command's line: the gateway's own sentence (where the command runs) when it sent one. */
const slashErrorText = (err: unknown) =>
  `error: ${gatewayRefusalDetail(err) || (err instanceof Error ? err.message : String(err))}`

const isAttachedFork = (ctx: SlashActionCtx) => ctx.attachments?.length && ['review', 'refine'].includes(ctx.name)

// The gateway resolves a quick alias itself (`/rv` -> `/review`); Desktop only sees the typed name. An
// attached user command therefore asks first, carrying its files: any command but /review or /refine
// refuses them before anything runs, and the invocation continues down the plain path.
const mayAliasAttachedFork = (ctx: SlashActionCtx) => Boolean(ctx.attachments?.length && ctx.userCommand)

const ATTACHMENTS_REFUSED = /does not take attachments/i

function invocationFiles(options: SlashCommandOptions | undefined, syncAttachmentsForSubmit: SlashCommandDeps['syncAttachmentsForSubmit'], copy: SlashCommandDeps['copy']) {
  const invocationAttachments = options?.attachments?.length ? options.attachments : undefined

  // One invocation's attachment bookkeeping, shared with alias re-entry through this
  // closure. `consumed`: a kickoff submit/queue or a side RPC took them. `rejected`: a
  // kickoff submit refused, so the caller's rejected-send restore owns them.
  // `returnText`: words handed back to the draft (see SessionCommandEnv.returnUnsent).
  const attachmentState: { consumed: boolean; prefill: boolean; rejected: boolean; returnText?: string } = {
    consumed: !invocationAttachments,
    prefill: false,
    rejected: false
  }

  const markAttachmentsConsumed = () => {
    attachmentState.consumed = true
  }

  const returnUnsent = (text: string) => {
    attachmentState.returnText = text
    attachmentState.prefill = true
  }

  const prepareSlashMessage = createSlashMessage(
    invocationAttachments,
    options?.syncSlashAttachments ?? syncAttachmentsForSubmit ?? missingAttachmentSync
  )

  const finish = () => {
    // The command already ran: only the attachments go back, never the text, so a restore
    // can't re-run its side effects. A rejected kickoff send returns false instead and the
    // caller's rejected-send restore owns them — never both.
    const files = invocationAttachments && !attachmentState.consumed && !attachmentState.rejected ? invocationAttachments : []
    const text = attachmentState.returnText

    if (files.length || text) {
      if (options?.onAttachmentsUnconsumed) {
        options.onAttachmentsUnconsumed(files, { prefill: attachmentState.prefill, ...(text && { text }) })
      } else if (text && !files.length) {
        notify({ kind: 'warning', title: copy.slashCommandIgnoredTitle, message: text })
      } else {
        notify({ kind: 'warning', title: copy.slashCommandIgnoredTitle, message: copy.slashCommandIgnoredBody })
      }
    }

  }

  return { invocationAttachments, attachmentState, markAttachmentsConsumed, prepareSlashMessage, finish, returnUnsent }
}

export function useSlashCommand(deps: SlashCommandDeps) {
  const {
    activeSessionIdRef,
    appendSessionTextMessage,
    branchCurrentSession,
    busyRef,
    copy,
    createBackendSessionForSend,
    getRoutedStoredSessionId,
    getRuntimeIdForStoredSession,
    handleSkinCommand,
    handoffSession,
    openMemoryGraph,
    openPickedSession,
    refreshSessions,
    requestGateway: ambientRequestGateway,
    selectedStoredSessionIdRef,
    startFreshSessionDraft,
    submitPromptText: ambientSubmitPromptText,
    syncAttachmentsForSubmit,
    updateSessionState
  } = deps

  const compressInFlightRef = useRef(new Set<string>())

  return useCallback(
    async (rawCommand: string, options?: SlashCommandOptions) => {
      // A tile submits through its own pipeline (its scope, its runtime); the main chat uses ours.
      const submitPromptText = options?.submitSlashPrompt ?? ambientSubmitPromptText
      const { invocationAttachments, attachmentState, markAttachmentsConsumed, prepareSlashMessage, finish, returnUnsent } =
        invocationFiles(options, syncAttachmentsForSubmit, copy)

      const initialRuntimeId = options?.sessionId ?? activeSessionIdRef.current
      const initialSelectedId = selectedStoredSessionIdRef.current
      const initialRoutedId = getRoutedStoredSessionId()

      let submitted = true

      const initialStoredId =
        options?.storedSessionId ??
        (options?.sessionId
          ? ($sessionStates.get()[options.sessionId]?.storedSessionId ?? null)
          : (initialRoutedId ?? initialSelectedId))

      let destination =
        options?.destination ??
        captureSubmissionDestination(initialStoredId ?? initialRuntimeId, ambientRequestGateway, undefined, {
          ambient: true
        })

      let requestGateway = destination.requestGateway

      // `/new`, `/branch`, `/memory` and the owner-scoped read commands may run
      // on an existing chat whose owner only the async probe can name. Adopt
      // that proof into the destination the command uses (source/scope/request
      // gateway included), exactly as submit does for a late lookup.
      const needsLateOwner = () =>
        !sessionOwnerIsKnown(destination.owner) &&
        Boolean(destination.sessionId) &&
        !ambientGatewayOwnsEverySession()

      const adoptLateOwner = (owner: SessionOwnerScope): void => {
        if (!sessionOwnerIsKnown(owner)) {
          return
        }

        destination = captureSubmissionDestination(destination.sessionId, ambientRequestGateway, { owner }, {
          ambient: true
        })
        requestGateway = destination.requestGateway
      }

      const resolveLateOwner = async (method: string, runtimeId?: null | string): Promise<void> => {
        if (!needsLateOwner()) {
          return
        }

        adoptLateOwner(await destination.assertResolved(method, runtimeId))
      }

      const retryOptions: SubmitTextOptions = { ...forwardableOptions(options), retryText: rawCommand }

      // The retry journal entry and the skill kickoff both key on this
      // destination, so a late owner must land before either is read or built.
      await settleLateSlashOwner(
        () => resolveLateOwner('slash.exec', initialRuntimeId),
        Boolean(options?.submission_id)
      )

      try {
        // An explicit retry of this exact invocation reuses its retained expansion; the same
        // command typed again is a new invocation.
        const prepared = options?.submission_id
          ? (
              await adoptPreparedSubmission(
                preparedSubmissionKey(
                  resolveComposerSessionKey(initialStoredId ?? initialRuntimeId, $sessions.get()),
                  destination,
                  rawCommand,
                  // Same explicit list the kickoff submit keyed its retained expansion by:
                  // a composer chip staged since must not turn the retry into a new invocation.
                  options?.attachments ?? [],
                  retryOptions
                ),
                options.submission_id
              )
            )?.entry
          : undefined

        if (prepared) {
          return await submitPromptText(prepared.text, {
            ...retryOptions,
            attachments: options?.attachments ?? [],
            sessionId: initialRuntimeId ?? undefined,
            storedSessionId: initialStoredId,
            displayText: prepared.displayText,
            submission_id: prepared.id,
            destination
          })
        }
      } catch (err) {
        notifyError(err, copy.promptFailed)

        return false
      }

      const submissionId = options?.submission_id ?? randomUuid()

      // Resolve the session this command targets through the SHARED ladder that
      // submit.ts uses. A slash command runs backend commands against a runtime
      // session, and per-session state (`/goal`, `/usage`, `/status`) is keyed by
      // that id — so resolving it differently than submit would run the command
      // against a different session than the user's chat. The old bare
      // `hint || activeRef || createSession()` did exactly that: with the runtime
      // binding momentarily absent (profile swap, reconnect, orphan-reap,
      // timeout) it minted a NEW session, so `/goal status` reported "No active
      // goal" for a goal that was live on the real chat.
      const ensureSessionId = async (sessionHint?: string, preview?: null | string) =>
        resolveTargetSessionId({
          activeRuntimeId: initialRuntimeId,
          // A command on a fresh draft mints the chat: hand the composer its new scope, so a
          // restore (unconsumed attachments, a rejected kickoff) and its exact-invocation retry
          // land on that chat instead of the abandoned draft bucket, which would re-run the command.
          createSession: async () => {
            const createdId = await createBackendSessionForSend(
              preview,
              options?.onComposerScopeAssigned ? { onComposerScopeAssigned: options.onComposerScopeAssigned } : undefined
            )

            // As in submit.ts: the create may activate the new chat's profile, so follow its published owner.
            if (createdId) {
              destination = destinationAfterCreate(destination, createdId, ambientRequestGateway)
              requestGateway = destination.requestGateway
            }

            return createdId
          },
          explicitRuntimeId: sessionHint,
          getRuntimeIdForStoredSession,
          requestGateway,
          routedStoredSessionId: initialRoutedId,
          selectedStoredSessionId: initialSelectedId
        })

      // Resolve the target session plus a writer for inline slash output, or
      // notify + return null when none can be created. Folds the ensure / bail /
      // build-renderSlashOutput boilerplate every exec-style handler repeats.
      const withSlashOutput = async (
        ctx: SlashActionCtx
      ): Promise<{ render: (text: string) => void; sessionId: string; storedSessionId: string | null } | null> => {
        // A slash on a fresh draft creates the backend session; seed the
        // sidebar preview with the typed command so the row doesn't sit as
        // "Untitled session" (auto-title only fires after a full exchange,
        // which a bare exec command never produces).
        const sessionId = await ensureSessionId(ctx.sessionHint, ctx.command)

        if (!sessionId) {
          notify({ kind: 'error', title: copy.sessionUnavailable, message: copy.createSessionFailed })

          return null
        }

        // Bind output to the TARGET session's own stored id, snapshotted now so
        // a command that outlives a session switch still lands on the right
        // chat. NOT the foreground selection: a tile (⌘T tab, split) runs its
        // slash commands through this hook with an explicit runtime id while
        // the selection names a different conversation, and passing that down
        // to updateSessionState re-keyed the tile's cache entry onto the
        // primary's stored session. Fall back to the selection only for a
        // session with no published state yet (a draft this call just created).
        const storedSessionId =
          $sessionStates.get()[sessionId]?.storedSessionId ??
          initialStoredId ??
          (!initialRuntimeId && activeSessionIdRef.current === sessionId ? selectedStoredSessionIdRef.current : null)

        // Header carries the command token only. The full invocation would
        // duplicate long args — `/goal <prose>` echoed the whole goal in the
        // mono header, then again in the backend notice right under it.
        const render = (text: string) =>
          appendSessionTextMessage(
            sessionId,
            'system',
            ctx.recordInput ? slashStatusText(`/${ctx.name}`, text) : text,
            storedSessionId
          )

        return { render, sessionId, storedSessionId }
      }

      // `exec` commands (and unknown skill / quick commands the backend owns)
      // run on the gateway and render their text output inline. This is the only
      // path that talks to slash.exec / command.dispatch.
      // A typed `/model` the owner refused as a guarded target (cost / data policy / large
      // context) was NOT applied: ask with the shared model-switch dialog (the picker's) and
      // resend once on "switch anyway". True when the answer was such a refusal.
      const confirmGuardedModelExec = (
        name: string,
        result: unknown,
        execParams: Record<string, unknown>,
        render: (text: string) => void
      ): boolean => {
        const refusal = result as (GuardedModelSwitchResult & { target_model?: string }) | null

        if (name !== 'model' || !refusal?.confirm_required) {
          return false
        }

        void surfaceModelSwitchConfirm<GuardedModelSwitchResult & SlashExecResponse>({
          confirmMessage: refusal.confirm_message,
          failureMessage: copy.modelSwitchFailed,
          finish: confirmed => render(confirmed?.output || '/model: no output'),
          model: refusal.target_model,
          requestConfirmed: () =>
            requestGateway<GuardedModelSwitchResult & SlashExecResponse>('slash.exec', {
              ...execParams,
              confirm_expensive_model: true
            })
        })

        return true
      }

      // These forks consume the files in slash.exec itself. Never retry them as a text-only command.
      /** Runs an attached /review or /refine. `probe` (a quick alias that may resolve to one): always send
       *  `attachments` (`[]` when every file is an `@file:` ref) so the gateway refuses them for any other
       *  command; that refusal returns false, having run and rendered nothing. */
      async function runAttachedFork(
        ctx: SlashActionCtx,
        resolved: NonNullable<Awaited<ReturnType<typeof withSlashOutput>>>
      ): Promise<boolean> {
        const probe = !isAttachedFork(ctx)
        if (probe && !mayAliasAttachedFork(ctx)) {
          return false
        }
        const { name, arg } = ctx
        const { sessionId, storedSessionId, render: renderSlashOutput } = resolved
        try {
          const fork = await prepareSlashMessage(arg, sessionId, storedSessionId, requestGateway)
          const files = 'attachments' in fork ? fork.attachments : probe ? [] : undefined
          const result = await requestGateway<{ output?: string; attachments_used?: boolean }>('slash.exec', {
            session_id: fork.session_id, command: `${name} ${fork.text}`.trim(),
            ...(files && { attachments: files })
          })
          if (result.attachments_used) {
            markAttachmentsConsumed()
          }
          renderSlashOutput(result.output || `/${name}: no output`)
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error)

          if (probe && ATTACHMENTS_REFUSED.test(message)) {
            return false
          }

          renderSlashOutput(slashErrorText(error))
        }

        return true
      }

      async function runExec(ctx: SlashActionCtx): Promise<void> {
        const { arg, command, name } = ctx
        const resolved = await withSlashOutput(ctx)

        if (!resolved) {
          return
        }

        const { render: renderSlashOutput, sessionId, storedSessionId } = resolved

        // Resolve the INVOCATION, not just the name: a command the desktop owns
        // for its management surface can still delegate individual subcommands
        // to the backend (`/skills pending` — see desktopSubcommandAllowlist).
        if (!isDesktopSlashCommand(name, arg)) {
          renderSlashOutput(desktopSlashUnavailableMessage(name) || `/${name} is not available in the desktop app.`)

          return
        }

        // Commands narrowed by `desktop_subcommands` (e.g. /skills exposes
        // only its write-approval review slice here — the CLI hub mutations
        // must not be reachable from a desktop exec) stop at the client.
        const subcommandBlocked = desktopSubcommandUnavailableMessage(name, arg)

        if (subcommandBlocked) {
          renderSlashOutput(subcommandBlocked)

          return
        }

        let slashExecError: unknown = null

        const handleDispatch = async (
          dispatch: NonNullable<ReturnType<typeof parseCommandDispatch>>
        ): Promise<void> => {
          if (dispatch.type === 'exec' || dispatch.type === 'plugin') {
            // `/goal clear|pause|resume|status` can come back as a TYPED exec
            // dispatch (command.dispatch routing) instead of the plain-output
            // shape handled below. This branch used to render and return
            // without touching the goal store, so "✓ Goal cleared." printed
            // while the stale "Goal paused" card kept showing until the chat
            // was reopened (#80348). Mirror the output into the store exactly
            // like the plain-output path does.
            if (name === 'goal' && dispatch.output) {
              applyGoalStatusText(sessionId, dispatch.output)
            }

            renderSlashOutput(dispatch.output ?? '(no output)')

            return
          }

          if (dispatch.type === 'alias') {
            await runSlash(`/${dispatch.target}${arg ? ` ${arg}` : ''}`, sessionId, false, ctx.attachments)

            return
          }

          // send / prefill carry an optional `notice` (e.g. "⊙ Goal set …")
          // that the backend wants shown as a system line before the message
          // is acted on. Mirrors the TUI's createSlashHandler — without it a
          // `/goal <text>` looked like it did nothing.
          const renderDispatchNotice = () => {
            if ((dispatch.type === 'send' || dispatch.type === 'prefill') && dispatch.notice?.trim()) {
              renderSlashOutput(dispatch.notice.trim())

              // `/goal <text>` returns its "⊙ Goal set …" notice here and kicks
              // off the first turn immediately; the backend only emits a
              // `status.update kind:"goal"` after that turn's post-turn judge
              // runs. Seed the goal store from the notice so the indicator shows
              // the active goal right away instead of after the first turn.
              if (name === 'goal') {
                applyGoalStatusText(sessionId, dispatch.notice.trim())
              }
            }
          }

          renderDispatchNotice()

          const message = ('message' in dispatch ? dispatch.message : '')?.trim() ?? ''

          // /undo returns a prefill directive: drop the backed-up message into
          // the composer for editing instead of submitting it immediately.
          if (dispatch.type === 'prefill') {
            if (message) {
              returnUnsent(message)
            }

            // Nothing was sent: the attachments go back to the caller beside the draft.
            attachmentState.prefill = true

            return
          }

          if (!message) {
            renderSlashOutput(
              `/${name}: ${dispatch.type === 'skill' ? 'skill payload missing message' : 'empty message'}`
            )

            return
          }

          // A skill/bundle dispatch's `message` is the expanded skill body —
          // model-facing scaffolding. Never render it; the bubble shows the
          // invocation the gateway projected, or one read from the payload
          // when the backend is older than this app.
          const displayText = dispatchDisplayText(dispatch, message)
          const goalResume = dispatch.type === 'send' ? dispatch.goalResume : undefined

          // Gate on the TARGET session's own busy state, not the foreground
          // view's — see isTargetSessionBusy. `busyRef` mirrors whatever chat
          // is on screen, while this command runs against the session
          // resolveTargetSessionId picked, routinely a different one.
          //
          // Parked on the same stored session the output writer is bound to
          // rather than re-reading the globals — a session switch between
          // dispatch and this branch would otherwise queue the kickoff on
          // whichever chat is now in front (#63352).
          const queued = options?.fromQueue
            ? 'idle'
            : queueKickoffIfSessionBusy({
                displayText,
                goalResume,
                foregroundBusy: busyRef.current,
                attachments: ctx.attachments,
                id: submissionId,
                sessionId,
                storedSessionId,
                text: message
              })

          if (queued !== 'idle') {
            // A parked kickoff carries the attachments on its queue entry and sends them on
            // drain; a 'busy' refusal sent nothing, so they stay with the caller.
            if (queued === 'queued') {
              markAttachmentsConsumed()
            }

            renderSlashOutput(BUSY_KICKOFF_TEXT[queued])

            return
          }

          // Submit into the session this command was resolved against — the
          // same pair the output writer and the busy gate above already use.
          // Bare `submitPromptText(message)` let submit re-resolve from
          // `activeSessionIdRef`, which names the FOREGROUND chat: a `/work`
          // typed into a fresh ⌘T tab loaded the skill in that tab, then fired
          // its kickoff as a user message into whatever conversation was on
          // screen. Every other target the dispatcher serves (tile, background
          // queue drain, a session created by this very call) had the same leak.
          // Attachments are always explicit here: an absent list would let submit read the
          // composer's staged chips, silently consuming files the user never attached to this
          // command (a /goal kickoff fired from a queue drain or a tile).
          const accepted = await submitPromptText(message, {
            ...retryOptions,
            attachments: ctx.attachments ?? [],
            sessionId,
            storedSessionId,
            displayText,
            goalResume,
            submission_id: submissionId,
            destination
          })

          submitted = accepted

          if (accepted) {
            markAttachmentsConsumed()
          } else {
            attachmentState.rejected = true
          }
        }

        if (await runAttachedFork(ctx, resolved)) {
          return
        }

        try {
          const execParams = { session_id: sessionId, command: command.replace(/^\/+/, '') }
          const result = await requestGateway<unknown>('slash.exec', execParams)

          if (confirmGuardedModelExec(name, result, execParams, renderSlashOutput)) {
            return
          }

          const dispatch = parseCommandDispatch(result)

          if (dispatch) {
            await handleDispatch(dispatch)

            return
          }

          const output = result as SlashExecResponse | null
          const body = output?.output || `/${name}: no output`

          // `/goal status|pause|resume|clear` come back as plain exec output
          // ("⊙ Goal (active, 3/20 turns): …", "⏸ Goal paused: …", "✓ Goal
          // cleared." …). Mirror it into the goal store so the composer
          // indicator tracks pause/resume/clear immediately.
          if (name === 'goal' && output?.output) {
            applyGoalStatusText(sessionId, output.output)
          }

          renderSlashOutput(output?.warning ? `warning: ${output.warning}\n${body}` : body)

          return
        } catch (error) {
          // Fall back to command.dispatch for skill/send/alias directives, but
          // keep the worker error: a slash.exec worker timeout/crash is the real
          // failure, not the "not a quick/plugin/skill command" routing noise.
          slashExecError = error
        }

        try {
          const dispatch = parseCommandDispatch(
            await requestGateway<unknown>('command.dispatch', { session_id: sessionId, name, arg })
          )

          if (!dispatch) {
            renderSlashOutput('error: invalid response: command.dispatch')

            return
          }

          await handleDispatch(dispatch)
        } catch (err) {
          // "not a quick/plugin/bundle/skill command" (older gateways: without
          // "bundle/") just means the fallback had nothing to add — the slash.exec failure (worker timeout, crash) is
          // the real error, so don't bury it under the routing noise.
          const dispatchMessage = err instanceof Error ? err.message : String(err)

          if (slashExecError && /not a quick\/plugin\/(?:bundle\/)?skill command/i.test(dispatchMessage)) {
            const original = slashExecError instanceof Error ? slashExecError.message : String(slashExecError)
            renderSlashOutput(`error: /${name} failed: ${original}`)

            return
          }

          renderSlashOutput(slashErrorText(err))
        }
      }

      // `rpc` commands have a dedicated gateway handler — skip slash.exec /
      // command.dispatch entirely. The response is structured (a JSON RPC
      // reply, not an inline text stream) so we render it via the generic
      // `renderRpcResult` shaper that knows the field conventions shared by
      // session.save / session.status / session.usage / session.steer /
      // process.stop / agents.list.
      async function runRpc(
        surface: Extract<DesktopCommandSurface, { kind: 'rpc' }>,
        ctx: SlashActionCtx
      ): Promise<void> {
        const resolved = await withSlashOutput(ctx)

        if (!resolved) {
          return
        }

        const { render: renderSlashOutput, sessionId } = resolved

        try {
          const params = surface.buildParams({
            arg: ctx.arg,
            command: ctx.command,
            name: ctx.name,
            sessionId
          })

          // Forward the surface's declared timeout when present; the default
          // requestGateway layer keeps (30s) is too tight for RPCs that do
          // real work.
          const result = await requestGateway<unknown>(surface.rpc, params, surface.timeoutMs)
          const body = renderRpcResult(result, ctx.name)

          renderSlashOutput(body || `/${ctx.name}: no output`)
        } catch (err) {
          // TODO: remove this compatibility fallback once every supported
          // managed runtime exposes the dedicated RPC surface. Desktop and its
          // gateway update independently; older gateways still support the
          // slash-worker route.
          if (isMissingRpcMethod(err)) {
            await runExec(ctx)

            return
          }

          renderSlashOutput(slashErrorText(err))
        }
      }

      // One handler per `action` command. Adding a desktop-native command is a
      // registry row in desktop-slash-commands.ts plus an entry here — never a
      // new branch in a dispatch ladder.
      const actionHandlers: Record<DesktopActionId, (ctx: SlashActionCtx) => Promise<void>> = {
        ...sessionCommandHandlers<SlashActionCtx>({
          busyRef,
          attachments: invocationAttachments,
          get destination() {
            return destination
          },
          onMessageAccepted: markAttachmentsConsumed,
          prepareSlashMessage,
          returnUnsent,
          get requestGateway() {
            return requestGateway
          },
          resolveOwner: (runtimeId?: null | string) => resolveLateOwner('slash.exec', runtimeId),
          runExec,
          submitPromptText,
          updateSessionState,
          withSlashOutput
        }),
        ...desktopReadCommandHandlers<SlashActionCtx>({
          get owner() {
            return destination.owner
          },
          get requestGateway() {
            return requestGateway
          },
          updateSessionState,
          // These read the owner through a getter, so the late proof must land
          // before the handler body runs.
          withSlashOutput: async ctx => {
            await resolveLateOwner('slash.exec', ctx.sessionHint ?? initialRuntimeId).catch(() => undefined)

            return withSlashOutput(ctx)
          }
        }),
        // `/new <name>` titles the new chat, as in the CLI and TUI.
        new: async ({ arg, sessionHint }) => {
          // `/new` typed in a chat starts the next chat with that chat's agent,
          // like the sidebar's New chat on a viewed chat; only an ownerless
          // composer (a blank draft) falls back to the generic default. Explain
          // a refusal instead of silently opening the draft on the default
          // machine; the rejection still lets the composer recover.
          try {
            await resolveLateOwner('slash.exec', sessionHint ?? initialRuntimeId)
          } catch (err) {
            notifyError(err, copy.sessionUnavailable)
            throw err
          }
          const owner = destination.owner

          if (isSessionOwnerRoute(owner) || (typeof owner === 'string' && owner)) {
            prepareNewSessionFor(
              typeof owner === 'string' ? { profile: owner, route: null } : { profile: owner.profile, route: owner },
              beginProfilePick()
            )
          } else {
            prepareDefaultNewSession()
          }

          startFreshSessionDraft({ title: arg })
        },
        // Same target ladder as every other session command: a split tile's
        // `/branch` forks the tile's chat on the tile's machine and profile, not
        // the foreground's. Never mints a session: a bare draft has nothing to fork.
        branch: async ({ sessionHint }) => {
          await resolveLateOwner('slash.exec', sessionHint ?? initialRuntimeId)
          await branchCurrentSession(
            sessionHint
              ? { owner: destination.owner, runtimeId: sessionHint, storedSessionId: initialStoredId }
              : undefined
          )
        },
        // Desktop owns the active turn, while the historical slash worker
        // only stops background terminal processes. Interrupt the exact chat
        // first (the same backend path as the composer Stop button), then keep
        // the existing process cleanup so /stop retains both meanings.
        stop: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId: initialSessionId, storedSessionId } = resolved
          const lines: string[] = []
          // The shared owner stops only the processes this chat owns, so process.stop names the
          // id session.interrupt resolved (a recovered runtime when the old one was reaped).
          let stopSessionId = initialSessionId

          try {
            ;({ sessionId: stopSessionId } = await withSessionNotFoundResume(
              initialSessionId,
              storedSessionId,
              liveId =>
                requestGateway('session.interrupt', stopInterruptParams(liveId, [storedSessionId, initialSessionId], 'slash')),
              {
                requestGateway,
                onRecovered: recoveredId => {
                  if (activeSessionIdRef.current === initialSessionId) {
                    activeSessionIdRef.current = recoveredId
                    setActiveSessionId(recoveredId)
                  }
                }
              }
            ))
            lines.push('Stopped the active turn.')
          } catch (err) {
            lines.push(`Could not stop the active turn: ${err instanceof Error ? err.message : String(err)}`)
          }

          try {
            const result = await requestGateway<unknown>('process.stop', { session_id: stopSessionId })
            const processMessage = renderRpcResult(result, ctx.name)

            if (processMessage) {
              lines.push(processMessage)
            }
          } catch (err) {
            lines.push(`Could not stop background processes: ${err instanceof Error ? err.message : String(err)}`)
          }

          renderSlashOutput(lines.join('\n'))
        },
        // /btw uses prompt.btw (the TUI's path). It must NOT go through
        // runExec: the slash worker prints the answer after process_command
        // returns, past the stdout capture window (#99065). The RPC replies
        // with a task id; the answer arrives later as btw.complete.
        btw: async ctx => {
          const question = ctx.arg.trim()

          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved

          if (!question) {
            renderSlashOutput(
              'Usage: /btw <question> — answered from a snapshot of this conversation without interrupting it.'
            )

            return
          }

          try {
            const prepared = await prepareSlashMessage(question, sessionId, resolved.storedSessionId, requestGateway)
            const result = await requestGateway<{ task_id?: string }>('prompt.btw', sideRpcParams(prepared))

            markAttachmentsConsumed()

            renderSlashOutput(
              result.task_id
                ? `btw ${result.task_id} — answering from a conversation snapshot`
                : 'btw — answering from a conversation snapshot'
            )
          } catch (err) {
            // Older gateways without the dedicated RPC still have the
            // slash-worker route — same compatibility fallback as runRpc. Not with
            // attachments: the worker takes text only, so they would silently vanish.
            if (isMissingRpcMethod(err) && !ctx.attachments?.length) {
              await runExec(ctx)

              return
            }

            renderSlashOutput(slashErrorText(err))
          }
        },
        // /background (alias /bg) starts a detached background turn via the
        // gateway's prompt.background RPC — the TUI's path
        // (ui-tui/src/app/slash/commands/session.ts). It must NOT go through
        // runExec: the slash worker's HermesCLI prints the completion from a
        // fire-and-forget thread after process_command already returned, past
        // the worker's stdout capture window, so the result never reached the
        // conversation that started the task (#97635, #57444). The RPC replies
        // immediately with the task id; the response itself arrives later as a
        // background.complete gateway event, which the gateway-event dispatcher
        // appends to this session.
        background: async ctx => {
          const text = ctx.arg.trim()

          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved

          if (!text) {
            renderSlashOutput(
              'Usage: /background <prompt> — the task runs in a separate session and the result appears here when done.'
            )

            return
          }

          try {
            const prepared = await prepareSlashMessage(text, sessionId, resolved.storedSessionId, requestGateway)
            const result = await requestGateway<{ task_id?: string }>('prompt.background', sideRpcParams(prepared))

            markAttachmentsConsumed()

            renderSlashOutput(
              result.task_id
                ? `Background task ${result.task_id} started — you can continue chatting; the result will appear here when done.`
                : 'Background task started — you can continue chatting; the result will appear here when done.'
            )
          } catch (err) {
            // Older gateways without the dedicated RPC still have the
            // slash-worker route — same compatibility fallback as runRpc. Not with
            // attachments: the worker takes text only, so they would silently vanish.
            if (isMissingRpcMethod(err) && !ctx.attachments?.length) {
              await runExec(ctx)

              return
            }

            renderSlashOutput(slashErrorText(err))
          }
        },
        // /compress (alias /compact) runs the gateway's dedicated
        // session.compress RPC — the TUI's path
        // (ui-tui/src/app/slash/commands/session.ts). It must NOT go through
        // runExec: compressing a large session outlives the slash worker's pipe
        // timeout (45s) and the desktop's 30s WS default, and the resulting
        // slash.exec error cascaded into command.dispatch's misleading "not a
        // quick/plugin/skill command: compress" (#44456).
        //
        // The RPC returns the post-compress `messages` array (same shape
        // session.resume returns), so we replace the transcript from it —
        // otherwise the summarized bubbles stay on screen forever (#44462
        // review). `updateSessionState` only publishes for the active runtime,
        // so a late result after a session switch refreshes its own cache
        // without clobbering the foreground transcript (#53755 review).
        compress: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId: initialSessionId, storedSessionId } = resolved
          let sessionId = initialSessionId
          const focusTopic = ctx.arg.trim()
          const noticeId = `session-compress:${sessionId}`

          // Coalesce concurrent compress requests for the same session so a
          // double-enter doesn't fire two LLM summarise calls.
          if (compressInFlightRef.current.has(sessionId)) {
            return
          }

          compressInFlightRef.current.add(sessionId)
          notify({
            durationMs: 0,
            id: noticeId,
            kind: 'info',
            message: focusTopic ? `compressing context for: ${focusTopic}` : 'compressing context...'
          })

          try {
            // Same stale-runtime recovery as prompt.submit: after sleep/wake a
            // dead id 404s session.compress while plain chat still works, so
            // /compress reported "session not found" on a healthy session.
            // NOT alsoTimeout — compress is legitimately LLM-slow and a
            // timeout here must not be retried as a dead session.
            const { result, sessionId: liveSessionId } = await withSessionNotFoundResume(
              sessionId,
              storedSessionId,
              liveId =>
                requestGateway<SessionCompressResponse>(
                  'session.compress',
                  {
                    session_id: liveId,
                    ...(focusTopic ? { focus_topic: focusTopic } : {})
                  },
                  SESSION_COMPRESS_TIMEOUT_MS
                ),
              {
                requestGateway,
                onRecovered: recoveredId => {
                  // Move the in-flight claim onto the live id so the coalesce
                  // guard releases the right key in `finally`.
                  compressInFlightRef.current.delete(sessionId)
                  compressInFlightRef.current.add(recoveredId)

                  if (activeSessionIdRef.current === initialSessionId) {
                    activeSessionIdRef.current = recoveredId
                    setActiveSessionId(recoveredId)
                  }
                }
              }
            )

            sessionId = liveSessionId

            // The gateway's compute-host wait expired but compression is still
            // running there; it pushes session.info + a `compacted` status edge
            // when the host finishes. Not an error (#97948).
            if (result?.status === 'pending') {
              // Hand the completion off to the status edge: this reply carries
              // no summary and the host is still working, so nothing below
              // runs for a deferred compress.
              markCompressDeferred(sessionId)

              const pendingMessage = result.message || 'compression still running in the background'
              notify({ durationMs: 8_000, id: noticeId, kind: 'info', message: pendingMessage })

              return
            }

            // Replace the transcript with the post-compress history so the
            // summarized bubbles actually disappear. `messages` is the same
            // shape session.resume returns (_history_to_messages), so
            // toChatMessages handles it directly. updateSessionState only
            // publishes for the active runtime, guarding against a late result
            // clobbering the foreground after a session switch.
            // The pre-compression segment stays reachable in the active
            // session (#105256). The two lists are aligned on the rows both
            // hold, never merged as a backfill page: that anchored on a
            // position-derived id and spliced the old turns into the middle of
            // the new history (mergeCompressedTranscript).
            if (Array.isArray(result?.messages)) {
              updateSessionState(
                sessionId,
                state => ({
                  ...state,
                  messages: mergeCompressedTranscript(toChatMessages(result.messages!), state.messages)
                }),
                storedSessionId
              )
            }

            // The transcript just shrank by 5-10x outside any turn (busy never
            // flipped), so the keyed context breakdown — if already fetched —
            // is now wrong by that factor. Bump the invalidation generation:
            // the statusbar gauge refetches immediately instead of serving the
            // pre-compression figure until the session is switched (#94001).
            invalidateContextBreakdown(sessionId)

            const usage = { ...result?.usage, ...result?.info?.usage }

            if (Object.keys(usage).length && activeSessionIdRef.current === sessionId) {
              setCurrentUsage(current => mergeUsage(current, usage))
            }

            if (result?.info?.title !== undefined) {
              setSessions(prev =>
                prev.map(session =>
                  session.id === sessionId ? { ...session, title: result.info!.title || null } : session
                )
              )
            }

            if (result?.summary?.headline) {
              const lines = [result.summary.headline, result.summary.token_line, result.summary.note].filter(
                (line): line is string => Boolean(line)
              )

              const aborted = result.status === 'aborted' || result.summary.aborted === true

              if (!aborted) {
                // Keep a durable record of a successful manual compression in
                // the chat after replacing it with the authoritative backend
                // transcript. Errors remain transient: appending an error as a
                // system message would look like a successful state change.
                renderSlashOutput(lines.join('\n'))
              }

              notify({
                ...compressNoticeAction(result.summary),
                durationMs: 5_000,
                id: noticeId,
                kind: aborted ? 'error' : 'success',
                message: lines.join('\n')
              })

              return
            }

            const hostOutput = result?.host_ack?.output?.trim()

            if (hostOutput) {
              renderSlashOutput(hostOutput)
              notify({ durationMs: 5_000, id: noticeId, kind: 'success', message: hostOutput })

              return
            }

            const removed = result?.removed ?? 0
            const message = removed > 0 ? `compressed ${removed} messages` : 'nothing to compress'
            renderSlashOutput(message)
            notify({
              durationMs: 5_000,
              id: noticeId,
              kind: 'success',
              message
            })
          } catch (err) {
            dismissNotification(noticeId)

            // Desktop and gateway runtimes update independently. Preserve the
            // historical slash-worker path for an older gateway that has not
            // shipped session.compress yet; it cannot offer the longer RPC
            // timeout, but it must not turn a once-working command into an
            // immediate "method not found" error.
            if (isMissingRpcMethod(err)) {
              await runExec(ctx)

              return
            }

            renderSlashOutput(slashErrorText(err))
          } finally {
            compressInFlightRef.current.delete(sessionId)
          }
        },
        // /reasoning runs the gateway's `config.set key=reasoning` — the Ink
        // TUI's path. Through slash.exec the display words only reached
        // config.yaml and the Thinking gate ($showReasoning) waited for the
        // next config refresh; the effort level was set on a throwaway CLI.
        reasoning: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved
          const params = reasoningSlashParams(ctx.arg, sessionId)

          try {
            if (!params) {
              const current = await requestGateway<{ display?: string; value?: string }>('config.get', {
                key: 'reasoning',
                session_id: sessionId
              })

              renderSlashOutput(`reasoning: ${current.value || 'medium'} · display ${current.display || 'hide'}`)

              return
            }

            const result = await requestGateway<{ status?: string; value?: string }>('config.set', params)
            const value = result.value || params.value

            applyReasoningSlashResult(result.value)
            // Typed while a reply streams: the owner applies the level from the next turn.
            renderSlashOutput(
              result.status === 'deferred'
                ? translateNow('shell.modelMenu.pickDeferred', value)
                : `reasoning: ${value}`
            )
          } catch (err) {
            if (isMissingRpcMethod(err)) {
              await runExec(ctx)

              return
            }

            renderSlashOutput(slashErrorText(err))
          }
        },
        // /yolo maps to the status-bar YOLO control — a per-session approval
        // bypass, same scope as the TUI's Shift+Tab. With no session yet we arm
        // it locally; the session-create path applies it on the first message.
        yolo: async ({ sessionHint }) => {
          const sid = sessionHint || activeSessionIdRef.current

          if (!sid) {
            const next = !$yoloActive.get()
            setYoloActive(next)
            notify({ kind: 'success', message: next ? copy.yoloArmed : copy.yoloOff })

            return
          }

          try {
            // No target state: this chat may not be the one in front, so its gateway flips its own flag.
            const active = await setSessionYolo(requestGateway, sid)
            appendSessionTextMessage(sid, 'system', copy.yoloSystem(active))
          } catch {
            notify({ kind: 'error', title: copy.yoloTitle, message: copy.yoloToggleFailed })
          }
        },
        // /wake must stay in the gateway process that owns the Desktop wake
        // lease. Sending it through slash.exec creates a separate HermesCLI in
        // the slash worker, which can claim the machine-wide microphone lock
        // while the Desktop UI still reports the GUI listener as off.
        wake: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput } = resolved
          const requested = ctx.arg.trim().toLowerCase()

          if (requested && !['on', 'off', 'status'].includes(requested)) {
            renderSlashOutput('usage: /wake [on|off|status]')

            return
          }

          const status = async (): Promise<WakeStatusResponse> => {
            const current = await requestGateway<WakeStatusResponse>('wake.status', {
              client_capture: true,
              surface: 'gui'
            })

            applyWakeStatus(current)

            return current
          }

          try {
            let action = requested

            // Bare /wake is an authoritative toggle. Query the gateway instead
            // of trusting a potentially stale renderer cache.
            if (!action) {
              action = (await status()).listening ? 'off' : 'on'
            }

            if (action === 'on') {
              const started = await requestGateway<WakeStartResponse>(
                'wake.start',
                { persist: true, surface: 'gui', client_capture: true },
                WAKE_START_TIMEOUT_MS
              )

              applyWakeStartResult(started)

              if (!started?.started) {
                renderSlashOutput(
                  `Failed to start wake word: ${started?.hint?.trim() || started?.reason?.trim() || 'unknown error'}`
                )

                return
              }
            } else if (action === 'off') {
              applyWakeStopResult(await requestGateway<WakeStopResponse>('wake.stop', { persist: true }))
            }

            renderSlashOutput(renderWakeStatus(await status()))
          } catch (err) {
            renderSlashOutput(slashErrorText(err))
          }
        },
        // /handoff hands this session to a messaging platform. The platform is
        // completed inline in the slash popover (backend _handoff_completions),
        // so there is no overlay: `/handoff <platform>` runs the desktop's own
        // handoff RPC. cli_only on the backend, so it must not reach slash.exec.
        handoff: async ({ arg, command, recordInput, sessionHint }) => {
          const platform = arg.trim()

          if (!platform) {
            notify({ kind: 'success', message: copy.handoff.pickPlatform })

            return
          }

          const sid = sessionHint || activeSessionIdRef.current

          if (!sid) {
            notify({ kind: 'error', title: copy.sessionUnavailable, message: copy.createSessionFailed })

            return
          }

          const result = await handoffSession(platform, { sessionId: sid })

          if (!result.ok && result.error) {
            appendSessionTextMessage(sid, 'system', recordInput ? slashStatusText(command, result.error) : result.error)
          }
        },
        // /profile selects which profile new chats open in — no app relaunch.
        // A profile is per-session now, so an existing thread can't change its
        // profile mid-stream; `/profile <name>` points the next new chat (and
        // the current empty draft) at that profile's backend.
        profile: async ({ arg }) => {
          const target = arg.trim()
          const current = normalizeProfileKey($activeGatewayProfile.get())

          if (!target) {
            notify({ kind: 'success', message: copy.profileStatus(current) })

            return
          }

          invalidateNewChatIntent()
          let intent = currentNewChatIntent()

          try {
            const { profiles } = await getProfiles()

            if (intent !== currentNewChatIntent()) {
              return
            }

            const match = profiles.find(profile => profile.name === target)

            if (!match) {
              notify({
                kind: 'error',
                title: copy.unknownProfile,
                message: copy.noProfileNamed(target, profiles.map(profile => profile.name).join(', '))
              })

              return
            }

            const commitPick = beginProfilePick()
            const key = pinNewChatProfile(match.name)
            intent = currentNewChatIntent()
            await ensureGatewayProfile(key)

            if (intent !== currentNewChatIntent()) {
              return
            }

            commitPick()

            // Capture the source the swap landed on (null on the v1 profile path)
            // so the draft's owner matches the socket that will mint it.
            captureNewChatSource()
            noteCommittedDraftOwner(
              { connectionId: activeGatewayConnectionId() ?? LOCAL_CONNECTION_ID, profile: key },
              currentNewChatIntent()
            )
            notify({ kind: 'success', message: copy.newChatsProfile(match.name) })
          } catch (err) {
            if (intent === currentNewChatIntent()) {
              notifyError(err, copy.setProfileFailed)
            }
          }
        },
        skin: async ({ arg, command, recordInput, sessionHint }) => {
          const sid = sessionHint || activeSessionIdRef.current
          const message = handleSkinCommand(arg)

          // No session to print into yet — surface it as a toast instead of
          // spinning up a backend session just to change the theme.
          if (!sid) {
            notify({ kind: 'success', message })

            return
          }

          appendSessionTextMessage(sid, 'system', recordInput ? slashStatusText(command, message) : message)
        },
        // /title <name> renames via the gateway's session.title RPC — the same
        // path the TUI uses, NOT REST renameSession (which 404s on runtime ids)
        // nor the slash worker (whose DB write can silently fail). Bare /title
        // shows the current title, which the worker owns, so delegate to exec.
        title: async ctx => {
          if (!ctx.arg) {
            await runExec(ctx)

            return
          }

          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved
          const { arg } = ctx

          try {
            const result = await requestGateway<SessionTitleResponse>('session.title', {
              session_id: sessionId,
              title: arg
            })

            const finalTitle = (result?.title || arg).trim()
            const queued = result?.pending === true

            // Patch every sidebar slice (lineage-aware), then refresh the
            // project surfaces — a bare-id recents patch left project rows
            // stale until a profile switch (#123337).
            applySessionTitle(sessionId, finalTitle || null)
            await refreshSessions().catch(() => undefined)
            renderSlashOutput(
              finalTitle
                ? translateNow('promptNotices.sessionCommands.titleSet', finalTitle, queued)
                : translateNow('promptNotices.sessionCommands.titleCleared')
            )
          } catch (err) {
            renderSlashOutput(slashErrorText(err))
          }
        },
        help: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved

          try {
            const catalog = await requestGateway<CommandsCatalogLike>('commands.catalog', { session_id: sessionId })

            renderSlashOutput(renderCommandsCatalog(catalog, copy))
          } catch (err) {
            renderSlashOutput(slashErrorText(err))
          }
        },
        // /journey (aliases /learning, /memory-graph) opens the memory graph
        // overlay — the desktop's visual counterpart of the TUI journey
        // timeline — instead of printing a text rendering into the transcript.
        // Args are ignored, matching the TUI overlay behavior.
        journey: async () => {
          openMemoryGraph()
        },
        // `/memory pending` (and bare `/memory`) opens the write-approval
        // review. The dialog's endpoint is newer than some supported runtimes,
        // so the probe runs FIRST: a successful read paints instantly with no
        // second fetch, a 404/405 means the backend has no review endpoint and
        // the command falls back to the backend's own text output, and any
        // other failure still opens the dialog (it reports its own error and
        // retries there). Every other subcommand is unchanged on the backend.
        memory: async ctx => {
          const subcommand = ctx.arg.trim().toLowerCase()

          if (subcommand && subcommand !== 'pending') {
            await runExec(ctx)

            return
          }

          // Outside the dialog's try/catch: an owner that stays unresolved must
          // refuse the command, not open another machine's local queue.
          await resolveLateOwner('memory.pending', initialRuntimeId)

          const scope = profileScopeForSessionOwner(destination.owner)

          // Freeze the owner BEFORE the probe: the dialog's later Approve/Discard
          // must review the queue this command announced, even if a profile or
          // connection activation lands while the probe is in flight.
          const frozenScope = freezeCapabilityScope(scope)

          // An ambient (unowned) probe also re-reads the ambient scope at each
          // check: a switch during the round-trip means this response belongs to
          // the OLD profile, so it must not open over the new one. An explicit
          // owner is literal, so its key is stable and it always opens.
          try {
            const data = await getPendingMemoryWrites(frozenScope)

            if (profileScopeKey(freezeCapabilityScope(scope)) === profileScopeKey(frozenScope)) {
              openPendingMemoryDialog(frozenScope, data)
            }
          } catch (error) {
            if (isMissingPendingMemoryEndpoint(error)) {
              await runExec(ctx)

              return
            }

            if (profileScopeKey(freezeCapabilityScope(scope)) === profileScopeKey(frozenScope)) {
              openPendingMemoryDialog(frozenScope)
            }
          }
        },
        // An older backend's /hatch (a current one retires it before this table): `/pet hatch`.
        hatch: async ({ arg }) => openPetGenerator(arg),
        pet: async ctx => {
          const trimmed = ctx.arg.trim()
          const [sub = '', rawValue = ''] = trimmed.split(/\s+/)
          const lower = sub.toLowerCase()
          const renderNotice = async (text: string) => {
            const resolved = await withSlashOutput(ctx)

            resolved?.render(text)
          }

          // `/pet hatch <description>` opens the pet generator overlay (the desktop's multi-step
          // generate→pick→hatch→adopt flow); `/pet hatch a cyber fox` lands on the composer step prefilled.
          if (lower === 'hatch') {
            return openPetGenerator(trimmed.slice(sub.length))
          }

          if (lower === 'list' || lower === 'gallery' || lower === 'browse' || lower === 'all') {
            openCommandPalettePage('pets')

            return
          }

          // `/pet scale <n>` resizes the floating pet locally (instant) and
          // persists via the store — no round-trip to the slash worker.
          if (lower === 'scale') {
            const value = Number(rawValue)

            if (!rawValue || Number.isNaN(value)) {
              await renderNotice('usage: /pet scale <factor>  (e.g. /pet scale 0.5)')

              return
            }

            setPetScale(requestGateway, value)

            return
          }

          if (lower === 'off') {
            return runPetOffCommand(requestGateway, renderNotice)
          }

          if (!lower || lower === 'toggle') {
            return runPetToggleCommand(requestGateway, renderNotice)
          }

          return runPetSlugCommand(requestGateway, sub, renderNotice)
        },
        // /browser connect|disconnect manages the live CDP connection on the
        // gateway host, mirroring the TUI's browser.manage RPC. It mutates
        // BROWSER_CDP_URL (and may launch Chrome) in the gateway process — only
        // meaningful when that process runs on this machine, so those two are
        // gated to local connections. `status` is right on any backend.
        browser: async ctx => {
          const resolved = await withSlashOutput(ctx)

          if (!resolved) {
            return
          }

          const { render: renderSlashOutput, sessionId } = resolved
          const [rawAction = 'status', ...rest] = ctx.arg.trim().split(/\s+/).filter(Boolean)
          const cmdAction = rawAction.toLowerCase()

          if (!['connect', 'disconnect', 'status'].includes(cmdAction)) {
            renderSlashOutput(
              'usage: /browser [connect|disconnect|status] [url] · persistent: set browser.cdp_url in config.yaml'
            )

            return
          }

          if ((cmdAction === 'connect' || cmdAction === 'disconnect') && $connection.get()?.mode === 'remote') {
            renderSlashOutput(remoteBrowserManageRefusal(cmdAction))

            return
          }

          const url = cmdAction === 'connect' ? rest.join(' ').trim() || 'http://127.0.0.1:9222' : undefined

          if (url) {
            renderSlashOutput(`checking Chromium-family browser remote debugging at ${url}...`)
          }

          try {
            const result = await requestGateway<BrowserManageResponse>('browser.manage', {
              action: cmdAction,
              session_id: sessionId,
              ...(url && { url })
            })

            // Without a streamed session subscription, the gateway bundles its
            // progress lines into `messages` — flush them inline.
            result?.messages?.forEach(message => renderSlashOutput(message))

            if (cmdAction === 'status') {
              renderSlashOutput(
                result?.connected
                  ? `browser connected: ${result.url || '(url unavailable)'}`
                  : 'browser not connected (try /browser connect <url> or set browser.cdp_url in config.yaml)'
              )

              return
            }

            if (cmdAction === 'disconnect') {
              renderSlashOutput('browser disconnected')

              return
            }

            if (result?.connected) {
              renderSlashOutput('Browser connected to live Chromium-family browser via CDP')
              renderSlashOutput(`Endpoint: ${result.url || '(url unavailable)'}`)
              renderSlashOutput('next browser tool call will use this CDP endpoint')
            }
          } catch (err) {
            renderSlashOutput(slashErrorText(err))
          }
        }
      }

      // Picker commands open a desktop overlay; a typed arg is resolved by that
      // picker so the command never dead-ends or falls through to the backend.
      const openPicker = async (pickerId: DesktopPickerId, ctx: SlashActionCtx): Promise<void> => {
        if (pickerId === 'model') {
          if (!ctx.arg.trim()) {
            setModelPickerOpen(true)

            return
          }

          // Power users can still type `/model <name>` — run it on the backend.
          await runExec(ctx)

          return
        }

        // session picker — /resume, /sessions, /switch
        const query = ctx.arg.trim()

        if (!query) {
          setSessionPickerOpen(true)

          return
        }

        const sessions = $sessions.get()
        const lower = query.toLowerCase()

        const match =
          sessions.find(session => session.id === query) ||
          sessions.find(session => sessionTitle(session).toLowerCase().includes(lower)) ||
          sessions.find(session => (session.preview ?? '').toLowerCase().includes(lower))

        if (!match) {
          const focused = $focusedStoredSessionId.get()

          // Opening an id nobody has would trade the current chat for a blank one, so look it up first.
          const found = isSessionIdCandidate(query)
            ? await probeStoredSession(query, rememberedOwnerForResume(query))
            : undefined

          if (!found || found.status === 'gone') {
            notify({ kind: 'error', message: copy.resumeFailed })
          } else if ($focusedStoredSessionId.get() === focused) {
            // The lookup can be slow: a user who moved to another chat meanwhile stays there.
            openPickedSession(query, found.status === 'found' ? found.session : undefined)
          }

          return
        }

        openPickedSession(match.id, match)
      }

      // The whole dispatcher: resolve the command's desktop surface, then act on
      // its kind. No per-command ladder — behavior lives in the registry.
      async function runSlash(
        commandText: string,
        sessionHint?: string,
        recordInput = true,
        attachments: ComposerAttachment[] | undefined = invocationAttachments
      ): Promise<void> {
        const typedCommand = commandText.trim()
        const { name: typedName, arg } = parseSlashCommand(typedCommand)

        if (!typedName) {
          // The composer draft was already cleared on submit, and slash input
          // never lands in the Up-arrow history ring (it derives from sent user
          // messages) — so without this restore, any payload after a degenerate
          // slash (`/ text`, `/` + newline) is lost forever. Hand it back.
          if (typedCommand.replace(/^\/+/, '').trim()) {
            returnUnsent(typedCommand)
          }

          const sessionId = await ensureSessionId(sessionHint)

          if (sessionId) {
            appendSessionTextMessage(sessionId, 'system', copy.emptySlashCommand)
          }

          return
        }

        // A plugin's `/my_tool` typed as `/my-tool` runs under the spelling THIS session's catalog
        // registered (`_` and `-` are one character); the argument text is kept verbatim.
        const submittingSession = sessionHint || initialRuntimeId
        const name = submittedDesktopSlashName(`/${typedName}`, submittingSession).slice(1)
        const command = name === typedName ? typedCommand : `/${name}${typedCommand.replace(/^\/+\S+/, '')}`
        const userCommand = desktopCatalogUserCommand(`/${name}`, submittingSession)
        const ctx: SlashActionCtx = { arg, attachments, command, name, recordInput, sessionHint, userCommand }
        // A retired name answers with the catalog's notice and runs nothing: no alias rewrite, no
        // skill routing. Without a catalog, slash.exec answers it the same way.
        const retiredNotice = desktopRetiredSlashNotice(`/${name}`, submittingSession)

        if (retiredNotice) {
          const resolved = await withSlashOutput(ctx)
          resolved?.render(retiredNotice)

          return
        }

        // Shared metrics count each command the user typed exactly once, here, whether the desktop
        // handles it locally or on the gateway (which no longer counts slash.exec itself). An alias
        // re-dispatch (recordInput=false) and programmatic calls (typed=false) are not user input.
        if (recordInput && options?.typed !== false) {
          // The entry-time runtime: the metric rides the same pinned destination.
          const metricsSessionId = sessionHint || initialRuntimeId

          void requestGateway('shared_metrics.slash_command', {
            command: name,
            ...(metricsSessionId ? { session_id: metricsSessionId } : {})
          }).catch(() => undefined)
        }

        const surface = resolveDesktopCommand(`/${name}`)?.surface

        switch (surface?.kind) {
          case 'unavailable': {
            const resolved = await withSlashOutput(ctx)
            resolved?.render(desktopSlashUnavailableMessage(name) || `/${name} is not available in the desktop app.`)

            return
          }

          case 'picker':
            return openPicker(surface.picker, ctx)

          case 'action':
            // An older backend's fallback row runs only when that backend's loaded catalog lists the
            // command; an unloaded catalog or a current backend gets the command, and answers it.
            if (OLDER_BACKEND_ACTIONS.has(surface.action) && !desktopCatalogAdvertises(`/${name}`, submittingSession)) {
              return runExec(ctx)
            }

            return actionHandlers[surface.action](ctx)

          case 'rpc':
            return runRpc(surface, ctx)

          default:
            // exec spec, or an unknown skill / quick command the backend owns.
            return runExec(ctx)
        }
      }

      // A throw propagates to the caller's error path untouched (no callback, so no double restore).
      await runSlash(rawCommand, options?.sessionId ?? undefined, options?.recordInput ?? true)

      finish()

      return submitted
    },
    [
      activeSessionIdRef,
      appendSessionTextMessage,
      branchCurrentSession,
      busyRef,
      copy,
      createBackendSessionForSend,
      getRoutedStoredSessionId,
      getRuntimeIdForStoredSession,
      handleSkinCommand,
      handoffSession,
      openMemoryGraph,
      openPickedSession,
      refreshSessions,
      ambientRequestGateway,
      selectedStoredSessionIdRef,
      startFreshSessionDraft,
      ambientSubmitPromptText,
      syncAttachmentsForSubmit,
      updateSessionState
    ]
  )
}

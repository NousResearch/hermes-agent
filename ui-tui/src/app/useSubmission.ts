import type { ShellExecResponse } from '@hermes/shared/gateway-types'
import { hasInterpolation, INTERPOLATION_RE } from '@hermes/shared/interpolation'
import { looksLikeSlashCommand, parseSlashCommand } from '@hermes/shared/slash'
import { completionToApplyOnSubmit } from '@hermes/shared/slash-input'
import { type MutableRefObject, useCallback, useEffect, useRef } from 'react'

import { TYPING_IDLE_MS } from '../config/timing.js'
import { expandTokens, hasImageLabel, imageAttachments, isServerStaged, stripImageLabels } from '../domain/attachments.js'
import type { GatewayClient } from '../gatewayClient.js'
import { queueItem, type QueueItem } from '../hooks/useQueue.js'
import { t } from '../i18n/runtime.js'
import { asRpcResult } from '../lib/rpc.js'
import type { Msg } from '../types.js'

import { cancelPendingRewind, sendPendingRewind } from './backtrackStore.js'
import { reportSlashCommand } from './createSlashHandler.js'
import type { BusyInputMode, ComposerActions, ComposerRefs, ComposerState, ComposerToken, SlashHandler } from './interfaces.js'
import { stagePastes } from './pasteStore.js'
import { applyQueuePlan, planQueueSlash } from './queueSlash.js'
import { findSlashCommand } from './slash/registry.js'
import { $slashCatalog } from './slashCatalog.js'
import { isRegistrySlashCommand } from './slashOffer.js'
import { submitPrompt } from './submissionCore.js'
import { captureDestination, isCurrentDestination, type SubmissionDestination } from './submissionDestination.js'
import { turnController } from './turnController.js'
import { getUiState, patchUiState } from './uiStore.js'
import { describeShellExecError } from './userMessages.js'

const DOUBLE_ENTER_MS = 450

const spliceMatches = (text: string, matches: RegExpMatchArray[], results: string[]) =>
  matches.reduceRight((acc, m, i) => acc.slice(0, m.index!) + results[i] + acc.slice(m.index! + m[0].length), text)

export const expandPasteTokens = (tokens: ComposerToken[]) =>
  expandTokens(tokens.filter(token => token.kind === 'paste'))

const slashArgument = (command: string) => /^\/\S+\s+([\s\S]+)$/.exec(command)?.[1] ?? ''

export const queueItemFromSlash = (displayCommand: string, expandedCommand: string): QueueItem | undefined => {
  const display = slashArgument(displayCommand)

  if (!display.trim()) {
    return undefined
  }

  return queueItem(slashArgument(expandedCommand), display)
}

export const prepareSubmission = (display: string, tokens: ComposerToken[]) => ({
  display,
  text: expandTokens(tokens)(display),
  attachments: imageAttachments(display, tokens)
})

/**
 * Split a slash submission into the two things it has to be at once.
 *
 * A slash command's argument is ordinary user text, so a collapsed paste in it
 * must resolve BEFORE the command runs — otherwise `/pr-triage [[ … [412 lines]
 * … ]]` hands the skill the label and the agent faithfully reports that the
 * paste is truncated. The transcript still shows the compact form, because a
 * 412-line paste inlined into the scrollback is exactly what collapsing it was
 * for.
 *
 * Image tokens stay as labels: the gateway already holds those files in
 * `attached_images` and splices them in at submit.
 */
export const prepareSlashSubmission = (display: string, tokens: ComposerToken[]) => ({
  command: expandPasteTokens(tokens)(display),
  display
})

export const shouldInterpolateSubmission = (display: string) => hasInterpolation(display)

/**
 * Where and how a busy-time input is admitted. Captured synchronously at the
 * moment the user commits the input: a continuation that runs after an await
 * (an edited row waiting for its original to retire) must not re-read the
 * live focus, which may have moved to another session in the meantime.
 */
export interface BusyControl {
  destination: SubmissionDestination
  mode: BusyInputMode
  executionGeneration?: number
}

export const captureBusyControl = (): BusyControl => {
  const live = getUiState()

  return { destination: captureDestination(), mode: live.busyInputMode, executionGeneration: live.info?.execution_generation }
}

export function useSubmission(opts: UseSubmissionOptions) {
  const { appendMessage, composerActions, composerRefs, composerState, gw, setLastUserMsg, slashRef, submitRef, sys } =
    opts

  const lastEmptyAt = useRef(0)
  const typingIdleTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    if (typingIdleTimer.current) {
      clearTimeout(typingIdleTimer.current)
      typingIdleTimer.current = null
    }

    if (!composerState.input && !composerState.inputBuf.length) {
      turnController.relaxStreaming()

      return
    }

    if (getUiState().busy) {
      turnController.boostStreamingForTyping()
    }

    typingIdleTimer.current = setTimeout(() => {
      typingIdleTimer.current = null
      turnController.relaxStreaming()
    }, TYPING_IDLE_MS)

    return () => {
      if (typingIdleTimer.current) {
        clearTimeout(typingIdleTimer.current)
        typingIdleTimer.current = null
      }
    }
  }, [composerState.input, composerState.inputBuf])

  const send = useCallback(
    (
      text: string,
      showUserMessage = true,
      displayText?: string,
      expandOverride?: (value: string) => string,
      submitOpts: { attachments?: Array<{ path: string; mime: string }>; skipDetectDrop?: boolean; destination?: SubmissionDestination; queueItem?: QueueItem; behindTurn?: boolean } = {}
    ) => {
      // Read tokens off the ref, not render state: a paste immediately followed
      // by Enter submits before React has re-rendered with the new token.
      const expand = expandOverride ?? expandTokens(composerRefs.tokensRef.current)

      const destination = submitOpts.destination ?? captureDestination()

      const item =
        submitOpts.queueItem ?? (destination.sid ? composerActions.stage?.(text, displayText, destination, submitOpts.attachments) : undefined)

      submitPrompt(
        text,
        {
          appendMessage,
          enqueue: composerActions.enqueue,
          expand,
          gw,
          setLastUserMsg,
          sys
        },
        showUserMessage,
        displayText,
        { ...submitOpts, destination, queueItem: item }
      )
    },
    [appendMessage, composerActions, composerRefs, gw, setLastUserMsg, sys]
  )

  const shellExec = useCallback(
    (cmd: string, destination = captureDestination(), item?: QueueItem) => {
      const focused = () => isCurrentDestination(destination)
      appendMessage({ role: 'user', text: `!${cmd}` })
      patchUiState({ busy: true, status: 'running…' })

      gw.request<ShellExecResponse>('shell.exec', { command: cmd, session_id: destination.sid })
        .then(raw => {
          const r = asRpcResult<ShellExecResponse>(raw)
          item?.settle?.(Boolean(r))

          if (!focused()) {
            return
          }

          if (!r) {
            return sys('error: invalid response: shell.exec')
          }

          const out = [r.stdout, r.stderr].filter(Boolean).join('\n').trim()

          if (out) {
            sys(out)
          }

          if (r.code !== 0 || !out) {
            sys(`exit ${r.code}`)
          }
        })
        .catch((e: Error) => {
          item?.settle?.(false)

          if (focused()) {
            sys(`error: ${describeShellExecError(e)}`)
          }
        })
        .finally(() => {
          if (focused()) {
            patchUiState({ busy: false, status: 'ready' })
          }
        })
    },
    [appendMessage, gw, sys]
  )

  // A `{!cmd}` that could not run refuses the whole submit: the model never receives a
  // placeholder such as `(error)` standing in for output the user expected (dokterdok N22). The
  // staged row settles as not accepted, so the input stays retained for Alt+K / an edit.
  const interpolate = useCallback(
    (text: string, then: (result: string) => void, destination = captureDestination(), item?: QueueItem) => {
      patchUiState({ status: 'interpolating…' })
      const matches = [...text.matchAll(new RegExp(INTERPOLATION_RE.source, 'g'))]

      Promise.all(
        matches.map(m =>
          gw
            .request<ShellExecResponse>('shell.exec', { command: m[1]!, session_id: destination.sid })
            .then(raw => {
              const r = asRpcResult<ShellExecResponse>(raw)

              if (!r) {
                throw new Error(t('session.common.invalidResponse', 'shell.exec'))
              }

              return [r.stdout, r.stderr].filter(Boolean).join('\n').trim()
            })
        )
      ).then(
        results => then(spliceMatches(text, matches, results)),
        (error: unknown) => {
          item?.settle?.(false)

          if (isCurrentDestination(destination)) {
            sys(t('session.common.interpolationFailed', describeShellExecError(error)))
            patchUiState({ busy: false, status: 'ready' })
          }
        }
      )
    },
    [gw, sys]
  )

  const sendQueued = useCallback(
    (input: string | QueueItem) => {
      const item = typeof input === 'string' ? undefined : input
      const text = item?.preparedText ?? (typeof input === 'string' ? input : input.text)
      const destination = item?.destination ?? captureDestination()

      if (item?.preparedText !== undefined) {
        return send(text, true, item.display, value => value, { destination, queueItem: item, skipDetectDrop: true })
      }

      if (text.startsWith('!')) {
        return shellExec(text.slice(1).trim(), destination, item)
      }

      if (hasInterpolation(text)) {
        patchUiState({ busy: true })

        return interpolate(
          text,
          result => send(result, true, undefined, value => value, { destination, queueItem: item }),
          destination,
          item
        )
      }

      send(text, true, undefined, value => value, { destination, queueItem: item })
    },
    [interpolate, send, shellExec]
  )

  // Honors `display.busy_input_mode` from config.yaml (CLI parity):
  //   - 'queue'     (legacy): append to queueRef; drains on busy → false
  //   - 'steer'     : inject into the current turn via session.steer; falls
  //                   back to queue when steer is rejected (no agent / no
  //                   tool window).
  //   - 'interrupt' (default): submit immediately; the backend redirects the
  //                   active model request (or safely steers after a tool),
  //                   with legacy interrupt + queue as its compatibility path.
  //
  // `opts.fallbackToFront` re-inserts at the queue head (queue-edit picks keep
  // their position); the mainline submit path appends.
  const handleBusyInput = useCallback(
    (item: QueueItem, opts: { fallbackToFront?: boolean; control?: BusyControl } = {}) => {
      const { destination, mode, executionGeneration } = opts.control ?? captureBusyControl()

      const enqueueText = () => {
        if (opts.fallbackToFront) {
          composerActions.prependQueue(item, destination)
        } else {
          composerActions.enqueue(item.text, item.display, destination)
        }
      }

      if (gw.isCanonical && mode !== 'queue') {
        const staged = item.settle ? item : composerActions.stage?.(item.text, item.display, destination)

        if (!staged) { return }
        staged.controlMethod ??= mode === 'steer' ? 'session.steer' : 'session.redirect'
        staged.executionGeneration ??= executionGeneration
        staged.attachments ??= item.attachments

        return send(item.text, true, item.display, value => value, {
          destination, behindTurn: true, queueItem: staged, attachments: item.attachments })
      }

      if (mode === 'queue') {
        // Canonical authority: admit now so the input is crash-durable and in
        // every viewer's pending list; the server FIFO orders it behind the
        // running turn. Legacy gateways keep the renderer-side queue.
        if (gw.isCanonical) {
          return send(item.text, true, item.display, value => value, {
            destination, behindTurn: true, queueItem: item.settle ? item : undefined, attachments: item.attachments })
        }

        return enqueueText()
      }

      if (item.settle) {
        item.queued = false
      }

      // The gateway owns the atomic redirect decision because it knows whether
      // the agent is in model generation, tool execution, or an older runtime.
      // Reuse the normal submit pipeline so the correction gets its user bubble
      // and file-drop interpolation exactly once.
      send(item.text, true, item.display, value => value, { destination, queueItem: item.settle ? item : undefined, attachments: item.attachments })
    },
    [composerActions, gw, send]
  )

  /**
   * Drop the images a queue item still has staged. `/queue rm` and `/queue clear` abandon an item
   * that was carrying files the gateway holds in `attached_images`; `discardDraft` only reaches the
   * current draft, so without this the files surface on the next ordinary turn.
   */
  const releaseQueuedImages = useCallback(
    (item?: QueueItem) => {
      // A canonical gateway is normally client-staged, but a remote one uploads through
      // `image.attach_bytes`; ask the gateway whenever it could hold the bytes.
      if (!isServerStaged(gw)) {
        return
      }

      for (const image of item?.images ?? []) {
        const target = image.sid ?? getUiState().sid

        if (!target) {
          continue
        }

        void gw
          .request<{ detached?: boolean }>('image.detach', { path: image.path, session_id: target })
          .catch(() => undefined)
      }
    },
    [gw]
  )

  const dispatchSubmission = useCallback(
    (input: string | QueueItem) => {
      if (typeof input !== 'string') {
        return sendQueued(input)
      }

      const full = input

      if (!full.trim()) {
        return
      }

      // An armed backtrack edit: a plain message rewinds to before the picked prompt and sends;
      // a slash or shell command disarms it (nothing cut) and runs as usual.
      // History stores resolved content, not `[[…]]` labels: tokens are cleared
      // on submit, so recall must be self-contained. Image tokens resolve to
      // nothing — a detached image can't be re-attached by recalling the text.
      // Idempotent on token-free text, so re-submitting a recalled entry is
      // stable.
      const submissionTokens = [...composerRefs.tokensRef.current]
      const submission = prepareSubmission(full, submissionTokens)
      const toHistory = submission.text

      // A chip is ordinary text in the draft, so a command typed after one does not start the
      // line. Slash-ness is decided on the text without the chips; pastes keep their collapsed
      // form so the transcript row stays compact.
      //
      // Only a draft whose chips are unambiguous may be promoted to a command: if a label survives
      // the strip, the user typed or pasted a literal that looks like a chip, and the line is sent
      // as a message rather than executing whatever follows it.
      const commandText = stripImageLabels(full, submissionTokens).trim()
      const isCommand = looksLikeSlashCommand(commandText) && !hasImageLabel(commandText, submissionTokens)

      // The gateway-staged images of this draft. `attachments` cannot carry them (no MIME hint), so
      // anything that must remember them later — a queued item above all — takes this list.
      const stagedImages = submissionTokens
        .filter(token => token.kind === 'image')
        .map(token => ({ path: token.path, ...(token.sid ? { sid: token.sid } : {}) }))

      // Expanded here, before clearIn() empties the tokens the async rewind would expand against;
      // the tokens ride along so a rewind that cuts nothing restores the draft whole.
      if (sendPendingRewind({ ...submission, tokens: submissionTokens }, getUiState().sid)) {
        // The sent row shows each chip and expands it from these bodies, as an ordinary submit's does.
        stagePastes(full, submission.text, submissionTokens)
        composerActions.pushHistory(toHistory)
        composerActions.clearIn()

        return
      }

      const destination = captureDestination()

      // The composer is the only copy of a draft until the pending-input
      // journal holds it, so it is cleared after that first durable write and
      // kept — text and image tokens — when the write fails.
      const journaled = <T,>(write: () => T): { value: T } | undefined => {
        try {
          const value = write()
          composerActions.clearIn()

          return { value }
        } catch (error) {
          sys(t('canonical.queue.notSavedDraftKept', (error as Error).message))
          patchUiState({ status: t('canonical.queue.statusInputNotSaved') })

          return undefined
        }
      }

      if (isCommand) {
        const slash = prepareSlashSubmission(commandText, submissionTokens)

        appendMessage({ kind: 'slash', role: 'system', text: slash.display })
        composerActions.pushHistory(toHistory)

        const parsed = parseSlashCommand(commandText)

        if (parsed.name === 'queue' || parsed.name === 'q') {
          // The catalog advertises list/edit/rm/move/clear. Enqueueing those words
          // is what sent them to the model. Handle them before the slash handler.
          reportSlashCommand(gw, parsed.name, getUiState().sid)
          const plan = planQueueSlash(slash.display, slash.command)

          if (plan.kind === 'enqueue') {
            const preview = plan.display.slice(0, 50)

            const saved = journaled(() =>
              composerActions.enqueue(plan.text, plan.display, destination, submission.attachments, stagedImages)
            )

            if (saved) {
              sys(`queued: "${preview}${plan.display.length > 50 ? '…' : ''}"`)
            }
          } else {
            // A queue subcommand abandons the draft without sending it, so it must release what
            // the draft was holding — `clearIn` alone leaves the files staged and invisible, and
            // the next ordinary turn splices them in.
            composerActions.discardDraft()
            sys(
              applyQueuePlan(plan, {
                items: composerRefs.queueRef.current,
                refresh: () => composerActions.setQueueEdit(null),
                removeAt: index => {
                  // The item being dropped may still have files staged for it. `discardDraft` covers
                  // the current draft only, so release the item's own before it leaves the queue.
                  releaseQueuedImages(composerRefs.queueRef.current[index])
                  composerActions.removeQueue(index)
                },
                rows: composerState.queuedDisplay
              })
            )
          }
        } else if (parsed.name === 'images') {
          // `/images` edits the images the DRAFT is carrying, so it must not clear it first: the
          // chips are both the user's record and this command's only list, and a cleared composer
          // would leave the gateway staging files nothing can name. The command removes its own
          // text from the draft instead.
          slashRef.current(slash.command, {
            attachments: submission.attachments,
            expand: expandTokens(submissionTokens),
            images: submissionTokens
              .filter(token => token.kind === 'image')
              .map(token => ({ path: token.path, ...(token.sid ? { sid: token.sid } : {}) }))
          })
          composerActions.setInput(prev => prev.replace(commandText, '').trim())
        } else {
          // Attachment commands capture the cleared composer's revision.
          composerActions.clearIn()
          // Image tokens are labels in the command; the descriptors and their
          // expander ride along so a skill/alias send still carries the image.
          slashRef.current(slash.command, {
            attachments: submission.attachments,
            expand: expandTokens(submissionTokens),
            images: submissionTokens
              .filter(token => token.kind === 'image')
              .map(token => ({ path: token.path, ...(token.sid ? { sid: token.sid } : {}) }))
          })
        }

        return
      }

      if (full.startsWith('!')) {
        composerActions.clearIn()

        return shellExec(full.slice(1).trim())
      }

      // The user row shows each chip and expands it from these payloads.
      stagePastes(full, submission.text, submissionTokens)

      const live = getUiState()

      // No session yet (boot, or the socket is down): the input joins the local queue and the
      // sid/connected drain effect sends it once the session is bound. On an attached gateway
      // the first session.create lands seconds after the composer accepts input, so an Enter
      // in that window must not be refused.
      const unbound = !live.sid || live.gatewayConnected === false

      if (unbound) {
        composerActions.pushHistory(toHistory)
        journaled(() => composerActions.enqueue(submission.text, submission.display, destination, submission.attachments))

        return
      }

      const editIdx = composerRefs.queueEditRef.current

      if (editIdx !== null) {
        const picked = journaled(() => composerActions.takeQueue(editIdx, full))?.value
        composerActions.setQueueEdit(null)

        if (!picked || !live.sid) {
          return
        }

        // An edited authority row is admitted only after its original retires.
        // The edit belongs to the session it was made in: focus may move to
        // another (busy) session before the retirement resolves.
        const control = captureBusyControl()
        const editedWhileBusy = live.busy

        return void Promise.resolve(picked).then(item => {
          if (!item) {
            return
          }

          if (editedWhileBusy) {
            // 'interrupt' / 'steer' should reach the live turn instead of
            // silently going back to the queue.  handleBusyInput resolves
            // mode-specific behavior (interrupt-and-send, steer, or queue).
            if (control.mode === 'queue' && !gw.isCanonical) {
              return composerActions.prependQueue(item, control.destination)
            }

            return handleBusyInput(item, { fallbackToFront: true, control })
          }

          return sendQueued(item)
        })
      }

      composerActions.pushHistory(toHistory)

      if (getUiState().busy) {
        return void journaled(() =>
          handleBusyInput({ ...queueItem(submission.text, submission.display), attachments: submission.attachments }))
      }

      if (shouldInterpolateSubmission(full)) {
        const staged = journaled(() => composerActions.stage?.(submission.text, submission.display, destination, submission.attachments))

        if (!staged) { return }
        patchUiState({ busy: true })
        const item = staged.value

        return interpolate(
          full,
          text =>
            send(prepareSubmission(text, submissionTokens).text, true, text, value => value, {
              destination,
              queueItem: item, attachments: submission.attachments
            }),
          destination,
          item
        )
      }

      journaled(() => send(submission.text, true, submission.display, value => value, { attachments: submission.attachments }))
    },
    [
      appendMessage,
      composerActions,
      composerRefs,
      composerState.queuedDisplay,
      gw,
      handleBusyInput,
      interpolate,
      releaseQueuedImages,
      send,
      sendQueued,
      shellExec,
      slashRef,
      sys
    ]
  )

  const submit = useCallback(
    (value: string) => {
      if (composerState.completions.length) {
        const row = composerState.completions[composerState.compIdx]

        // A command typed in full (Ink's own, or any registry name, messaging-only ones too) runs as
        // typed: Enter must not swap it for the completer's top row (`/platform` -> `/platforms`).
        const next = completionToApplyOnSubmit(
          value,
          row?.text,
          composerState.compReplace,
          name => Boolean(findSlashCommand(name)) || isRegistrySlashCommand(name, $slashCatalog.get())
        )

        if (next !== null) {
          return composerActions.setInput(next)
        }
      }

      if (!value.trim() && !composerState.inputBuf.length) {
        cancelPendingRewind(sys)
        const live = getUiState()
        const now = Date.now()
        const doubleTap = now - lastEmptyAt.current < DOUBLE_ENTER_MS
        lastEmptyAt.current = now

        if (doubleTap && live.busy && live.sid) {
          // Force-send: keep busy when a message is queued so the settle edge
          // drains it once (no race). Empty queue = plain Stop → 'ready'.
          const hasQueued = composerRefs.queueRef.current.length > 0

          return turnController.interruptTurn({ appendMessage, gw, sid: live.sid, sys }, { keepBusy: hasQueued })
        }

        if (doubleTap && live.sid && composerRefs.queueRef.current.length) {
          const next = composerActions.dequeue(true)

          if (next) {
            composerActions.setQueueEdit(null)
            dispatchSubmission(next)
          }
        }

        return
      }

      lastEmptyAt.current = 0
      // An expanded paste goes out as a chip again: the transcript shows the
      // chip, the model gets the text as edited.
      value = composerActions.collapsePaste(value)

      if (value.endsWith('\\')) {
        composerActions.setInputBuf(prev => [...prev, value.slice(0, -1)])

        return composerActions.setInput('')
      }

      dispatchSubmission([...composerState.inputBuf, value].join('\n'))
    },
    [appendMessage, composerActions, composerRefs, composerState, dispatchSubmission, gw, sys]
  )

  submitRef.current = submit

  // Literal submission: route text straight to the prompt pipeline, skipping
  // slash-command routing, `!` shell dispatch, [[token]] expansion, and
  // $(...) interpolation. Startup `-q` queries use this — they're arbitrary
  // launcher/script text, and one-shot mode already treats them literally.
  const submitLiteral = useCallback(
    (value: string, attachments?: Array<{ path: string; mime: string }>) => {
      if (!value.trim()) {
        return
      }

      send(value, true, value, v => v, { skipDetectDrop: true, attachments })
    },
    [send]
  )

  return { dispatchSubmission, send, sendQueued, submit, submitLiteral }
}

export interface UseSubmissionOptions {
  appendMessage: (msg: Msg) => void
  composerActions: ComposerActions
  composerRefs: ComposerRefs
  composerState: ComposerState
  gw: GatewayClient
  setLastUserMsg: (value: string) => void
  slashRef: MutableRefObject<SlashHandler>
  submitRef: MutableRefObject<(value: string) => void>
  sys: (text: string) => void
}

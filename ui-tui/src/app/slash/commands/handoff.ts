import { captureDestination, isCurrentDestination, type SubmissionDestination } from '../../submissionDestination.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'

const INITIAL_POLL_MS = 100
const POLL_INTERVAL_MS = 500
const PENDING_TIMEOUT_MS = 60_000
const TOTAL_TIMEOUT_MS = 900_000

interface HandoffRequestResult {
  home_name: string
  platform: string
  queued: boolean
  session_key: string
}

interface HandoffStateResult {
  error: string
  platform: string
  state: string
}

interface HandoffFailResult {
  failed: boolean
  state: string
}

const delay = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

const formatSuccess = (platform: string, homeName: string) => {
  const homeLabel = homeName ? ` (${homeName})` : ''

  return `Handed off to ${platform}${homeLabel}. You can keep steering here or from ${platform}.`
}

async function fetchHandoffState(ctx: SlashRunCtx, sid: string): Promise<HandoffStateResult | null> {
  try {
    return await ctx.gateway.rpc<HandoffStateResult>('handoff.state', { session_id: sid })
  } catch {
    return null
  }
}

async function handlePendingTimeout(
  ctx: SlashRunCtx,
  sid: string,
  res: HandoffRequestResult,
  destination: SubmissionDestination
): Promise<boolean> {
  let failRes: HandoffFailResult | null = null
  try {
    failRes = await ctx.gateway.rpc<HandoffFailResult>('handoff.fail', {
      error: 'gateway did not claim handoff within 60s',
      session_id: sid
    })
  } catch {
    // Fall through to unknown-status message.
  }
  if (!isCurrentDestination(destination)) {
    return false
  }
  if (failRes?.state === 'completed') {
    ctx.transcript.sys(formatSuccess(res.platform, res.home_name))
    return false
  }
  if (failRes?.state === 'running') {
    return true
  }
  if (failRes?.failed) {
    ctx.transcript.sys('Handoff timed out waiting for gateway to claim it.')
    return false
  }
  if (failRes?.state === 'failed') {
    const last = await fetchHandoffState(ctx, sid)
    if (isCurrentDestination(destination)) {
      const error = last?.state === 'failed' && last.error
      ctx.transcript.sys(`Handoff failed: ${error || 'check the destination channel.'}`)
    }
    return false
  }
  ctx.transcript.sys('Could not confirm handoff status; check the destination channel.')
  return false
}

async function pollHandoff(
  ctx: SlashRunCtx,
  sid: string,
  res: HandoffRequestResult,
  destination: SubmissionDestination
): Promise<void> {
  const startedAt = Date.now()
  let waitMs = INITIAL_POLL_MS

  while (isCurrentDestination(destination)) {
    await delay(waitMs)
    waitMs = POLL_INTERVAL_MS
    if (!isCurrentDestination(destination)) {
      return
    }

    const elapsed = Date.now() - startedAt
    const st = await fetchHandoffState(ctx, sid)
    if (!isCurrentDestination(destination)) {
      return
    }
    const state = st?.state ?? ''
    if (!st || state === '') {
      if (elapsed >= PENDING_TIMEOUT_MS) {
        ctx.transcript.sys('Handoff status check failed repeatedly; check the destination channel.')
        return
      }
      continue
    }

    if (state === 'completed') {
      ctx.transcript.sys(formatSuccess(res.platform, res.home_name))
      return
    }
    if (state === 'failed') {
      ctx.transcript.sys(`Handoff failed: ${st.error || 'unknown error'}`)
      return
    }
    if (state !== 'pending' && state !== 'running') {
      ctx.transcript.sys('Handoff ended without completing; check the destination channel.')
      return
    }
    if (state === 'pending' && elapsed >= PENDING_TIMEOUT_MS) {
      if (!(await handlePendingTimeout(ctx, sid, res, destination))) {
        return
      }
      continue
    }
    if (elapsed >= TOTAL_TIMEOUT_MS) {
      ctx.transcript.sys('Handoff is taking longer than expected; check the destination channel.')
      return
    }
  }
}

export const handoffCommands: SlashCommand[] = [
  {
    help: 'hand off this session to a messaging channel (stays attached here as co-viewer)',
    name: 'handoff',
    run: (arg, ctx) => {
      const sid = ctx.sid
      if (!sid) {
        ctx.transcript.sys('No active session to hand off yet.')
        return
      }
      const parts = arg.trim().split(/\s+/).filter(Boolean)
      const summarize = parts.includes('--summarize')
      const platform = parts.find(p => !p.startsWith('--'))?.toLowerCase() ?? ''
      if (!platform) {
        ctx.transcript.sys('Usage: /handoff <platform> [--summarize]  (e.g. /handoff telegram)')
        return
      }
      const destination = captureDestination()
      ctx.transcript.sys(`Handing off session to ${platform}${summarize ? ' (with summary)' : ''}…`)
      ctx.gateway
        .rpc<HandoffRequestResult>('handoff.request', {
          platform,
          session_id: sid,
          summarize
        })
        .then(
          res => {
            if (res?.queued) {
              ctx.ran?.()
            }
            if (!isCurrentDestination(destination) || !res) {
              return
            }
            if (!res.queued) {
              ctx.transcript.sys('Handoff could not be queued.')
              return
            }
            void pollHandoff(ctx, sid, res, destination)
          },
          ctx.guardedErr
        )
    },
    usage: '<platform> [--summarize]'
  }
]

import type { SlashExecResponse } from '@hermes/shared/gateway-types'
import { lookupSlashName, parseCommandDispatch, parseSlashCommand } from '@hermes/shared/slash'
import { scoreSlashMenuItem } from '@hermes/shared/slash-score'

import { imageName, isServerStaged } from '../domain/attachments.js'
import type { GatewayClient } from '../gatewayClient.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import { launchWidget } from '../sdk/host.js'
import { getWidgetApp } from '../sdk/registry.js'

import type { SlashHandler, SlashHandlerContext, SlashSubmission } from './interfaces.js'
import { findSlashCommand, normalizeSlashName } from './slash/registry.js'
import type { SlashRunCtx } from './slash/types.js'
import { isRegistrySlashCommand, isRetiredSlashCommand, retiredSlashNotice, tuiOffersSlashCommand } from './slashOffer.js'
import { captureDestination, isCurrentDestination } from './submissionDestination.js'
import { getUiState } from './uiStore.js'
import {
  describeSlashExecError,
  isUnsupportedCommand,
  RPC_UNKNOWN_METHOD,
  shouldFallbackToDispatch
} from './userMessages.js'

/** Shared metrics count each user-typed command once, from the client: the gateway no longer
 *  counts slash.exec, so locally handled commands (/resume, /skin, overlays) land too.
 *  Fire-and-forget; the backend canonicalizes the raw name. */
export function reportSlashCommand(gw: GatewayClient, name: string, sid: null | string | undefined): void {
  if (name) {
    gw.request('shared_metrics.slash_command', { command: name, ...(sid ? { session_id: sid } : {}) }).catch(
      () => undefined
    )
  }
}

// Gateways that answered `command.observe` with unknown_method (older than this TUI): not asked again.
const observeUnsupported = new WeakSet<object>()

/** `SlashRunCtx.ran`: the shared gateway fires `pre_command` for the commands it runs (`slash.exec`,
 *  `command.dispatch`). A recognized command Ink runs itself is reported the way the classic CLI
 *  reports its own (`command.observe`, plain data, not awaited) once the handler says it ran: a read
 *  when it answers, a gateway mutation once accepted. A refusal never calls it, and neither does a
 *  forward, so no command fires twice. At most once per typed command; the gateway refuses a name
 *  it does not recognize. */
function observer(gw: GatewayClient, name: string, arg: string, sid: null | string): () => void {
  let sent = false

  return () => {
    if (sent || !gw?.isCanonical || !sid || observeUnsupported.has(gw)) {
      return
    }

    sent = true
    gw.request('command.observe', { arg, name, session_id: sid }).catch((e: unknown) => {
      if ((e as { code?: number })?.code === RPC_UNKNOWN_METHOD || /unknown_method/.test(rpcErrorMessage(e))) {
        observeUnsupported.add(gw)
      }
    })
  }
}

/** `typed` is false for programmatic calls (a picker re-issuing `/model <x>`) and for the
 *  backend's alias re-dispatch; prefix/alias expansion keeps it, so a typed `/hea` counts once
 *  as the /heartbeat it resolved to. */
export function createSlashHandler(ctx: SlashHandlerContext): SlashHandler {
  const { gw } = ctx.gateway
  const { catalog } = ctx.local
  const { page, send, sys } = ctx.transcript

  const handler = (cmd: string, submission?: SlashSubmission, typed = true): boolean => {
    const flight = ++ctx.slashFlightRef.current
    const ui = getUiState()
    const sid = ui.sid
    const destination = captureDestination()
    const parsed = parseSlashCommand(cmd)
    const argTail = parsed.arg ? ` ${parsed.arg}` : ''

    // A retired name answers with its notice and runs nothing. Checked before the local table, a
    // same-named user widget and alias/fuzzy expansion (which would widen `/platform` into
    // `/platforms`). Without a catalog the backend's slash.exec answers a registry name instead;
    // Ink's own folded names (/details, /density) answer here either way.
    const retiredNotice = retiredSlashNotice(parsed.name, catalog)

    const countTyped = () => {
      if (typed) {
        reportSlashCommand(gw, parsed.name, sid)
      }
    }

    const stale = () => flight !== ctx.slashFlightRef.current || !isCurrentDestination(destination)

    // A pending image rides on this submission, but only a skill/send dispatch actually sends it.
    // Every other outcome — a local command, an exec read, a prefill, an error — ends with the
    // composer cleared and the image still staged, and the next ordinary turn would send an image
    // the user believed they had thrown away. `/images` is the one exception: it runs against the
    // draft itself (see the `images` branch in `useSubmission`), so its chips are still there and
    // the command, not this release, is what drops an image. The attach commands clear the draft
    // like any other command, so their submission's images go with it.
    const keepsStaged = parsed.name === 'images'
    let released = false

    const releaseStaged = () => {
      // Idempotent: several outcomes call it (a refusal, then the fallback's own error), and a second
      // detach would report `detached: false` for a file that was already dropped.
      if (released || keepsStaged || !sid || !isServerStaged(gw)) {
        released = true
        return
      }

      released = true

      // By PATH, not by `attachments`: that list is built by `imageAttachments`, which drops every
      // token without a MIME hint — and the gateway's attach replies carry none. `images` also
      // remembers which session each was staged in, so a switch or fork cannot mis-target the drop.
      // A refusal is reported: the composer is already cleared, so silence would read as success.
      for (const image of submission?.images ?? []) {
        const target = image.sid ?? sid

        if (!target) {
          continue
        }

        const name = imageName(image.path)

        void gw.request<{ detached?: boolean }>('image.detach', { path: image.path, session_id: target })
          .then(reply => {
            if (reply?.detached === false) {
              sys(`warning: ${name} was not staged in session ${target} — it may still be sent`)
            }
          })
          .catch(() => {
            sys(`warning: could not drop ${name} — it may still be sent`)
          })
      }
    }

    // A retired name answers with its notice and runs nothing — including nothing that would send the
    // pending image, so it is released like any other non-sending outcome.
    if (retiredNotice) {
      sys(retiredNotice)
      releaseStaged()

      return true
    }

    const guarded =
      <T>(fn: (r: T) => void) =>
      (r: null | T): void => {
        if (!stale() && r) {
          fn(r)
        }
      }

    const guardedErr = (e: unknown) => {
      releaseStaged()

      if (!stale()) {
        sys(isUnsupportedCommand(e) ? describeSlashExecError(parsed.name, e) : `error: ${rpcErrorMessage(e)}`)
      }
    }

    const offers = (command: string) =>
      gw?.isCanonical ? tuiOffersSlashCommand(command, catalog, findSlashCommand) : !isRetiredSlashCommand(command, catalog)

    const runCtx: SlashRunCtx = {
      ...ctx,
      flight,
      guarded,
      guardedErr,
      images: submission?.images ?? [],
      offers,
      sid,
      stale,
      ui
    }

    const found = findSlashCommand(parsed.name)

    if (found) {
      countTyped()
      // A programmatic call (a picker's re-issue, an alias re-dispatch) is not the user's command.
      found.run(parsed.arg, typed ? { ...runCtx, ran: observer(gw, parsed.name, parsed.arg, sid) } : runCtx, cmd)

      releaseStaged()

      return true
    }

    // Registry-first fallback: widget apps registered AFTER the static
    // command table was built (user widgets from $HERMES_HOME/tui-widgets,
    // /widgets-reload) dispatch straight off the live registry.
    if (getWidgetApp(parsed.name)) {
      countTyped()
      const err = launchWidget(parsed.name, parsed.arg)

      if (err) {
        sys(err)
      }

      releaseStaged()

      return true
    }

    if (catalog?.canon) {
      const needle = `/${normalizeSlashName(parsed.name)}`
      // Exact registered spelling first: with plugins `/foo-bar` and `/foo_bar` both registered,
      // each runs as typed; only an unregistered spelling falls to the `_`/`-` match.
      const exact = lookupSlashName(catalog.canon, `/${parsed.name}`)

      if (exact) {
        // Rewrite to the catalog's own spelling (a plugin may register `foo_bar`; `/Report_Now` is quick
        // command `report_now`, never a sibling `report-now`); that pass then matches itself exactly,
        // so this recurses at most once.
        if (exact !== `/${cmd.replace(/^\/+/, '').split(/\s/, 1)[0]}`) {
          return handler(`${exact}${argTail}`, submission, typed)
        }
      } else if (!isRegistrySlashCommand(needle, catalog)) {
        // A registry name the palette leaves out (`/platform`, `/approve`) goes to the owner as typed,
        // which runs it or says where it runs; prefix-expanding it ran `/platforms` or `/approvals`.
        // Tiered name scoring (ported from grok-cli's slash menu): prefix
        // matches rank above substring matches, so `/hea` still resolves to
        // /heartbeat while `/beat` now finds it too instead of dead-ending.
        // Only the best tier survives — a substring hit never widens an
        // unambiguous prefix hit into an "ambiguous command" complaint.
        // Description tiers (score >= 3) are a completion-menu concern and
        // never auto-execute a command here.
        const scored = Object.entries(catalog.canon)
          .map(([alias, canon]) => ({ canon, score: scoreSlashMenuItem({ id: alias.slice(1) }, needle.slice(1)) }))
          .filter(entry => entry.score < 3)

        const best = Math.min(...scored.map(entry => entry.score))
        const matches = [...new Set(scored.filter(entry => entry.score === best).map(entry => entry.canon))]

        if (matches.length === 1 && matches[0]!.toLowerCase() !== needle) {
          return handler(`${matches[0]}${argTail}`, submission, typed)
        }

        if (matches.length > 1) {
          sys(`ambiguous command: ${matches.slice(0, 6).join(', ')}${matches.length > 6 ? ', …' : ''}`)
          releaseStaged()

          return true
        }
      }
    }

    // Main's sidecar slash output: a long reply opens the pager, a short one is a system line.
    const showOutput = (text: string) => {
      const long = text.length > 180 || text.split('\n').filter(Boolean).length > 2

      long ? page(text, parsed.name[0]!.toUpperCase() + parsed.name.slice(1)) : sys(text)
    }

    const handleDispatch = (raw: unknown, fromExec = false): void => {
      const d = parseCommandDispatch(raw)

      if (!d) {
        releaseStaged()

        return sys('error: invalid response: command.dispatch')
      }

      if (d.type === 'exec' || d.type === 'plugin') {
        // The shared owner answers its slash.exec reads as `{type: 'exec'}`; they page like
        // main's bare `{output}` did. command.dispatch output keeps its system line.
        releaseStaged()

        return fromExec && d.output ? showOutput(d.output) : sys(d.output || '(no output)')
      }

      if (d.type === 'alias') {
        return void handler(`/${d.target}${argTail}`, submission, false)
      }

      // A skill/bundle dispatch's `message` is the expanded skill body —
      // model-facing scaffolding. `display` is the invocation the gateway
      // projected; the transcript shows that instead. An ordinary send has no
      // projection and goes through unchanged. No client-side fallback here:
      // the TUI spawns its gateway from this same checkout, so the two can't
      // version-skew (unlike the desktop, which can meet an older backend).
      const sendDispatch = (display: string | undefined, message: string) => {
        const shown = display?.trim()

        if (submission) {
          return send(message, true, shown || undefined, submission.expand, { attachments: submission.attachments, images: submission.images })
        }

        return shown ? send(message, true, shown) : send(message)
      }

      if (d.type === 'skill') {
        if (!d.message?.trim()) {
          releaseStaged()

          return sys(`/${parsed.name}: skill payload missing message`)
        }

        return sendDispatch(d.display, d.message)
      }

      if (d.type === 'send') {
        if (d.notice?.trim()) {
          sys(d.notice)
        }

        if (!d.message?.trim()) {
          releaseStaged()

          return sys(`/${parsed.name}: empty message`)
        }

        return sendDispatch(d.display, d.message)
      }

      if (d.type === 'prefill') {
        // /undo returns prefill: drop the backed-up message text into
        // the composer so the user can edit and resubmit, instead of
        // submitting it immediately like 'send'.
        if (d.notice?.trim()) {
          sys(d.notice)
        }

        // Nothing is sent, so a pending image has nowhere to go.
        releaseStaged()

        if (d.message) {
          ctx.composer.setInput(d.message)
        }
      }
    }

    countTyped()
    gw.request<SlashExecResponse>('slash.exec', { command: cmd.slice(1), session_id: sid })
      .then(r => {
        if (stale()) {
          return
        }

        if (parseCommandDispatch(r)) {
          return handleDispatch(r, true)
        }

        const body = r?.output || `/${parsed.name}: no output`

        releaseStaged()
        showOutput(r?.warning ? `warning: ${r.warning}\n${body}` : body)
      })
      .catch((execErr: unknown) => {
        if (stale()) {
          return
        }

        // Only "slash.exec does not own this command" refusals (4011/4018) may
        // fall through to command.dispatch. A helper timeout/crash (5030) must
        // be shown as itself — the fallback's "not a quick/plugin/bundle/skill
        // command" refusal used to bury the real cause and imply the command
        // did not exist.
        // The shared owner's client-local refusals (`reason: unsupported_command`)
        // never dispatch, so the composer's images would stay staged at the gateway
        // and ride the user's next ordinary turn. Release them like every other
        // non-sending outcome.
        if (isUnsupportedCommand(execErr)) {
          releaseStaged()

          return sys(describeSlashExecError(parsed.name, execErr))
        }

        if (!shouldFallbackToDispatch(execErr)) {
          sys(`error: ${describeSlashExecError(parsed.name, execErr)}`)
          releaseStaged()

          return
        }

        gw.request('command.dispatch', { arg: parsed.arg, name: parsed.name, session_id: sid })
          .then((raw: unknown) => {
            if (stale()) {
              return
            }

            handleDispatch(raw)
          })
          .catch(guardedErr)
      })

    return true
  }

  return handler
}

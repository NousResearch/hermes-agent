import type { MutableRefObject } from 'react'

import type { SlashHandlerContext, UiState } from '../interfaces.js'

export interface SlashRunCtx extends SlashHandlerContext {
  flight: number
  /** The images the submitted draft was carrying, in chip order, with the session each was staged
   *  in. Lets a command list and drop them without asking the backend to enumerate what it holds. */
  images?: ReadonlyArray<{ path: string; sid?: string }>
  guarded: <T>(fn: (r: T) => void) => (r: null | T) => void
  guardedErr: (e: unknown) => void
  /** False for a command this TUI cannot run (`tuiOffersSlashCommand`): listings leave it out. */
  offers: (command: string) => boolean
  /** A recognized command Ink runs itself calls this once it ran (`command.observe`, so the gateway
   *  fires `pre_command`); never on a refusal or a forward. Absent off a typed command. */
  ran?: () => void
  sid: null | string
  slashFlightRef: MutableRefObject<number>
  stale: () => boolean
  ui: UiState
}

export interface SlashCommand {
  aliases?: string[]
  /** The bare command is the owner's: the handler forwards it to slash.exec (`/pet` toggles the pet
   *  there; only `/pet list` is Ink's own), so it is offered only where the owner runs it. */
  forwardsBare?: boolean
  help?: string
  /** With `forwardsBare`: the first arguments Ink runs itself (`/pet list`), the only ones completion
   *  offers where the owner refuses the command (every other `/pet` form, `hatch` included). */
  localArgs?: readonly string[]
  name: string
  run: (arg: string, ctx: SlashRunCtx, cmd: string) => void
  usage?: string
}

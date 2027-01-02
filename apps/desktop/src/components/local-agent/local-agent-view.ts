import type { Translations } from '@/i18n/types'
import { formatBytes } from '@/lib/format-bytes'
import type { LocalAgentState } from '@/store/local-agent'

import type { LocalAgentCopy } from './local-agent-copy'

export type LocalAgentSurface = 'fallback' | 'recovery' | 'settings' | 'welcome'
export type LocalAgentControl = 'ask' | 'cancel' | 'install' | 'keep' | 'open' | 'remove' | 'repair' | 'state'
type ShownStatus = Exclude<LocalAgentState['status'], 'unavailable'>

export interface LocalAgentButton {
  control: LocalAgentControl
  label: string
  variant: 'default' | 'destructive' | 'secondary'
}

export interface LocalAgentView {
  title: string
  body?: string
  /** A 0–1 fraction, or null while the end is unknown. */
  progress?: null | number
  amount?: string
  buttons: LocalAgentButton[]
}

interface ViewInput {
  state: LocalAgentState
  copy: LocalAgentCopy
  t: Translations
  surface: LocalAgentSurface
  canOpen: boolean
  unopened?: boolean
}

const sentences = (...parts: (false | null | string)[]) =>
  parts
    .filter(Boolean)
    .reduce<string>((text, part) => (text && !text.endsWith('。') ? `${text} ${part}` : `${text}${part}`), '')

const removeLabel = ({ copy, state, t }: ViewInput) => (state.borrowed ? copy.disconnect : t.common.remove)

const askToRemove = (input: ViewInput): LocalAgentButton => ({
  control: 'ask',
  label: removeLabel(input),
  variant: 'secondary'
})

const READY: Record<LocalAgentSurface, (copy: LocalAgentCopy) => { title: string; body: string }> = {
  fallback: copy => ({ title: copy.readyTitle, body: copy.fallback }),
  recovery: copy => ({ title: copy.recoveryTitle, body: copy.recovery }),
  settings: copy => ({ title: copy.readyTitle, body: copy.ready }),
  welcome: copy => ({ title: copy.readyTitle, body: copy.readyWelcome })
}

const readyView = (input: ViewInput) =>
  input.unopened
    ? { title: input.copy.recoveryTitle, body: input.copy.recovery }
    : READY[input.surface](input.copy)

const VIEWS: Record<ShownStatus, (input: ViewInput) => LocalAgentView> = {
  available: ({ copy, state, t }) =>
    state.size && state.installedSize
      ? {
          title: t.install.runLocally,
          body: sentences(copy.available, copy.about(formatBytes(state.size), formatBytes(state.installedSize))),
          buttons: [{ control: 'install', label: copy.install, variant: 'default' }]
        }
      : {
          title: t.install.runLocally,
          body: copy.available,
          buttons: [{ control: 'state', label: t.common.retry, variant: 'default' }]
        },
  existing: ({ copy }) => ({
    title: copy.existingTitle,
    body: copy.existing,
    buttons: [{ control: 'install', label: copy.useExisting, variant: 'default' }]
  }),
  downloading: ({ copy, state, surface, t }) => {
    const received = formatBytes(state.received)

    return {
      title: copy.downloadingTitle,
      body: sentences(surface === 'settings' && copy.keepChatting, copy.resumes),
      progress: state.size ? state.received / state.size : null,
      amount: state.size ? copy.progress(received, formatBytes(state.size)) : received,
      buttons: [{ control: 'cancel', label: t.common.cancel, variant: 'secondary' }]
    }
  },
  installing: ({ copy }) => ({ title: copy.installingTitle, progress: null, buttons: [] }),
  ready: input => ({
    ...readyView(input),
    buttons: [
      ...(input.canOpen ? [{ control: 'open', label: input.copy.open, variant: 'default' } as const] : []),
      ...((input.surface === 'recovery' || input.unopened) && !input.state.borrowed
        ? [{ control: 'repair', label: input.copy.repair, variant: 'secondary' } as const]
        : []),
      ...(input.surface === 'welcome' ? [] : [askToRemove(input)])
    ]
  }),
  damaged: input => ({
    title: input.copy.damagedTitle,
    body: input.copy.damaged,
    buttons: [{ control: 'install', label: input.copy.repair, variant: 'default' }, askToRemove(input)]
  }),
  removing: ({ copy }) => ({ title: copy.removingTitle, progress: null, buttons: [] })
}

function confirmView(input: ViewInput): LocalAgentView {
  const { copy, state } = input

  return {
    title: state.borrowed ? copy.disconnectTitle : copy.removeTitle,
    body: state.borrowed ? copy.disconnectBody : copy.remove,
    buttons: [
      { control: 'keep', label: copy.keep, variant: 'secondary' },
      { control: 'remove', label: removeLabel(input), variant: 'destructive' }
    ]
  }
}

export const isShown = (state: LocalAgentState | null): state is LocalAgentState & { status: ShownStatus } =>
  Boolean(state && state.status !== 'unavailable')

export function localAgentView(
  input: ViewInput & { state: LocalAgentState & { status: ShownStatus } },
  confirming: boolean
): LocalAgentView {
  return confirming ? confirmView(input) : VIEWS[input.state.status](input)
}

import type { SpendWindowCopy } from './types_spend_window'

export const enSpendWindow: SpendWindowCopy = {
  custom: 'Custom',
  from: 'From',
  to: 'To',
  provider: 'Provider',
  source: 'Source',
  allProviders: 'All providers',
  allSources: 'All sources',
  export: 'Export',
  exported: 'Usage window exported',
  loading: 'Loading requests…',
  retry: 'Retry',
  empty: 'No recorded requests in this window.',
  invalidRange: 'Pick an end time after the start time, at most 366 days later.',
  unsupported: 'This Hermes does not record individual requests yet. Update Hermes to use custom windows.',
  kind: 'Work',
  requests: 'Requests',
  input: 'Input',
  cacheRead: 'Cache read',
  cacheWrite: 'Cache write',
  output: 'Output',
  observed: 'Billed',
  estimated: 'Estimated',
  kinds: { main: 'Chats', child: 'Subagents', auxiliary: 'Background tasks', total: 'Total' },
  observedHint:
    'Billed is what the provider reported; Estimated uses Hermes’ price list. Each request is counted once.',
  attributionOff:
    'Which tool results each request carried is not recorded (off by default; it would stay on this computer). To record it, run `hermes config set privacy.local_request_attribution true` in a terminal, then see `hermes insights`.',
  unrecorded: (replies, chats) =>
    `${replies} ${replies === 1 ? 'reply' : 'replies'} in ${chats} ${chats === 1 ? 'chat' : 'chats'} in this window ${replies === 1 ? 'has' : 'have'} no recorded request (activity from before Hermes recorded requests) and ${replies === 1 ? 'is' : 'are'} not counted above.`,
  unpriced: requests => `${requests} ${requests === 1 ? 'request has' : 'requests have'} no price for its model.`,
  partial: message => `Some agents could not answer: ${message}`
}

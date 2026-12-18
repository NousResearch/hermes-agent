import { enRecallSources } from './en_recall_sources'
import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'

type ThreadCopy = Translations['assistant']['thread']

type ErrorCardCopyKey = 'errorLayerBodies' | 'errorLayers' | keyof DataPolicyErrorCopy

// Error-card copy outside the per-code entries (lib/error-surface-copy.ts): the layer fallbacks used when a
// failure code has no own entry, and the data_policy_denied free-model card with its action labels.
export const enErrorCard: Pick<ThreadCopy, ErrorCardCopyKey | 'recallSources'> = {
  recallSources: enRecallSources,
  errorUpgradePlan: 'Upgrade plan',
  errorChooseCompressionModel: 'Choose compression model',
  errorDataPolicyFreeModel: {
    title: "Free models can't read this chat",
    body: "This chat holds a result from a connected app, and free models may train on your data. Upgrade to use a model that doesn't, or start a new chat without that result."
  },
  errorLayers: {
    auth: 'Sign-in problem',
    billing: 'Out of credits',
    disk: 'Disk full',
    endpoint: "Can't reach your model server",
    gateway: "Couldn't send your message",
    generic: "Hermes couldn't finish this reply",
    provider: 'The AI service returned an error',
    runtime: 'Hermes hit a problem',
    streaming: 'The reply was cut off'
  },
  errorLayerBodies: {
    auth: 'The AI service rejected your sign-in. Check the credentials for this provider, then send your message again.',
    billing: 'Your account has no credits left for this provider. Top up or switch provider, then send again.',
    disk: 'Your disk is full, so Hermes could not save this conversation. Free some space, then retry.',
    endpoint: "Hermes can't reach your custom model server. Check that it is running, then send your message again.",
    gateway:
      'Hermes hit an internal problem starting this reply. Send your message again; if it keeps happening, send diagnostics.',
    generic: 'Something went wrong while Hermes was replying. Retry, or copy the details if it keeps happening.',
    provider: 'The AI service could not complete this request. Retry in a moment or switch provider.',
    runtime:
      'Hermes hit an internal problem starting this reply. Send your message again; if it keeps happening, send diagnostics.',
    streaming: 'The connection dropped before the reply finished. Retry to send it again.'
  }
}

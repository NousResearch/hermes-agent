import type { WebhookFiltersCopy } from './types_webhook_filters'

export const enWebhookFilters: WebhookFiltersCopy = {
  title: 'Filters',
  hint: 'Only events matching every filter start a run. Leave empty to accept all.',
  slackStarter: 'Root Slack messages by one author',
  add: 'Add filter',
  remove: 'Remove filter',
  field: 'Field',
  check: 'Check',
  value: 'Value',
  sample: 'Sample event',
  preview: 'Test against sample',
  previewHint: 'Runs the same filter check live events get, on a redacted sample. No script, agent or tool runs, and nothing is saved.',
  previewFailed: 'Could not preview filters',
  previewTimeout: 'This regex took too long. Try a simpler pattern.',
  previewBusy: 'Other previews are running. Try again in a moment.',
  updateRequired: 'Update Hermes on this backend to save filters. The subscription was not created.',
  wouldRun: 'Matches filters',
  wouldIgnore: 'Does not match filters',
  count: (n: number) => `${n} filter${n === 1 ? '' : 's'}`,
  fields: {
    author: 'Author (user ID)',
    channel: 'Channel',
    thread: 'Thread parent',
    type: 'Event type'
  },
  ops: {
    contains: 'contains',
    equals: 'is',
    exists: 'is present',
    missing: 'is absent',
    not_equals: 'is not',
    regex: 'matches regex'
  },
  samples: {
    noAuthor: 'Message with no author',
    reply: 'Thread reply',
    root: 'Root message'
  },
  reasons: {
    field_present: 'No match: the sample has this field, which must be absent',
    group_failed: 'No match: the group did not pass',
    invalid: 'No match: incomplete filter',
    matched: 'Matches',
    missing_field: 'No match: the sample has no value for this field',
    not_previewable: 'Not previewed: this check reads a file from disk',
    value_mismatch: 'No match: the value differs'
  }
}

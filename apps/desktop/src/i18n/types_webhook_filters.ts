/** Webhooks create form: typed route filters and the dry-run sample preview. */
export interface WebhookFiltersCopy {
  title: string
  hint: string
  /** Fills the starter "root Slack messages by one author" rows. */
  slackStarter: string
  add: string
  remove: string
  field: string
  check: string
  value: string
  sample: string
  preview: string
  previewHint: string
  previewFailed: string
  previewTimeout: string
  previewBusy: string
  /** Create refused: the destination runtime is too old to enforce filters. */
  updateRequired: string
  wouldRun: string
  wouldIgnore: string
  count: (n: number) => string
  fields: { author: string; channel: string; thread: string; type: string }
  ops: { contains: string; equals: string; exists: string; missing: string; not_equals: string; regex: string }
  samples: { noAuthor: string; reply: string; root: string }
  reasons: Record<string, string>
}

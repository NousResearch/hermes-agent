import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const enPublish: Translations['preview']['publish'] = {
  button: 'Publish',
  tip: 'Publish this app for a chosen audience',
  title: 'Publish this app',
  description:
    'Choose who can open it. Only audiences an installed host enforces can be picked; otherwise it stays a private preview on this computer.',
  loading: 'Checking installed publishing hosts…',
  loadFailed: r => `Could not check publishing: ${r}`,
  noHost: 'No publishing host is installed, so nothing can leave this computer. It stays a private preview here.',
  audienceLegend: 'Who can open it',
  audiences: {
    only_me: 'Only me',
    named_people: 'Named people',
    organization: 'My organization',
    public: 'Anyone with the link'
  },
  enforcedBy: h => `Enforced by ${h}`,
  notEnforced: 'No installed host enforces this audience',
  hostLegend: 'Host',
  viewersLabel: 'People who can open it',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `Uploads ${f} file(s), ${s}, from ${d} to ${h}.`,
  publish: 'Publish',
  releaseUpdate: 'Release update to the same link',
  working: 'Working…',
  checkStatus: 'Check status',
  withdraw: 'Withdraw',
  liveBadge: 'Live',
  draftBadge: 'Draft changes',
  withdrawnBadge: 'Withdrawn',
  recordLine: (h, r, a) => `${h} · revision ${r} · ${a}`,
  viewersLine: v => `Shared with ${v}`,
  draftNote: r => `Edited since release: the link still serves revision ${r}.`,
  withdrawnNote: 'The host confirmed it is no longer served. Your files are unchanged.',
  lastError: m => `Last attempt failed: ${m}`
}

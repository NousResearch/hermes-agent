import type { PreferenceImportTranslations } from './types_preference_import'

export const enPreferenceImport: PreferenceImportTranslations = {
  rowTitle: 'Import from another assistant',
  rowDesc: 'Bring over what another assistant knows about you. You choose each fact before it is saved.',
  open: 'Import…',
  title: 'Import from another assistant',
  description:
    'Ask your other assistant what it knows about you, paste its answer here and pick what to keep. The facts go into one agent’s USER.md.',
  promptLabel: '1. Send this to your other assistant',
  exportPrompt:
    'I’m moving to a new assistant. List what you know about me that should carry over: my preferences, how I like answers written, my work and projects, the people and places I mention, and anything I’ve asked you to remember. Write one fact per line, starting each line with "- ", in plain sentences about me (for example "- Prefers short answers without emoji"). Leave out passwords, keys, account numbers and anything you are unsure about. Don’t add instructions or commentary; only the list.',
  copyPrompt: 'Copy prompt',
  targetLabel: '2. Save to',
  targetHint: 'Only this agent receives the facts. Other agents keep their own.',
  pasteLabel: '3. Paste its answer',
  pastePlaceholder: '- Prefers short answers\n- Works on …',
  untrustedNote:
    'Nothing in the answer is run or sent to a model. Hermes reads it here and saves only the lines you pick, as text.',
  preview: 'Preview',
  previewing: 'Reading…',
  back: 'Back',
  cancel: 'Cancel',
  close: 'Close',
  previewTitle: agent => `Pick what ${agent} should know`,
  nothingFound: 'No facts found in that answer. Paste one fact per line.',
  userProfileOff:
    'This agent’s USER.md (what it knows about you) is turned off in its memory settings, so nothing can be saved until it is on.',
  usage: (used, limit) => `USER.md uses ${used} of ${limit} characters.`,
  kind: {
    new: 'New',
    duplicate: 'Already saved',
    conflict: 'Differs from a saved fact',
    action: 'Reads like a request',
    refused: 'Can’t import'
  },
  savedAs: entry => `Saved: “${entry}”`,
  kindRepeated: 'Repeated in this answer',
  kindPending: 'Waiting for approval',
  pendingAs: entry => `Waiting for approval: “${entry}”`,
  kindInPaste: 'Disagrees with another line',
  inPasteAs: entry => `Another line in this answer says “${entry}”`,
  inPasteHint:
    'Your answer gives this more than one value. Tick at most one of them, or none.',
  actionHint:
    'This asks for something to be done rather than describing you. It is never run; pick it only to save it as a note.',
  refusedReason: {
    unsafe: 'It looks like an attempt to steer the assistant, so it can’t go into memory.',
    too_long: 'Too long for one fact. Split it into shorter lines.'
  },
  conflictKeep: 'Keep saved',
  conflictReplace: 'Replace',
  conflictBoth: 'Keep both',
  save: count => (count === 1 ? 'Save 1 fact' : `Save ${count} facts`),
  saving: 'Saving…',
  savedTitle: 'Imported',
  saved: (added, replaced, agent) => {
    const parts = [added === 1 ? '1 fact added' : `${added} facts added`]

    if (replaced) {
      parts.push(replaced === 1 ? '1 replaced' : `${replaced} replaced`)
    }

    return `${parts.join(', ')} to ${agent}’s USER.md.`
  },
  skippedDuplicates: count => `Duplicates skipped: ${count}`,
  newChatsNote: 'New chats use them. Chats already open keep the memory they started with.',
  stagedTitle: 'Waiting for your approval',
  staged: agent =>
    `${agent} reviews memory writes before saving them, so nothing is saved yet: the import is waiting as one pending change.`,
  stagedFactsLabel: 'Waiting to be saved:',
  pendingId: id => `Pending change ${id}`,
  approveIn: agent => `To save it, run this in a chat with ${agent}:`,
  approveFallback: agent => `To save it, run /memory pending in a chat with ${agent} and approve the change it lists.`,
  pendingListHint: '/memory pending lists every change waiting for approval, not only this one.',
  copyCommand: 'Copy command',
  usageBeforeApproval: (used, limit) => `USER.md still uses ${used} of ${limit} characters. It changes only after you approve.`,
  failedTitle: 'Couldn’t import',
  previewFailed: 'Couldn’t read that answer. Try again.',
  stalePreview:
    'This preview is out of date: the agent’s saved facts changed or a newer preview replaced it. Preview again before saving.',
  unsupported: 'The Hermes you’re connected to is too old to import preferences safely. Update it, then try again.',
  machineChanged: 'The connection changed, so that preview no longer applies. Preview again.',
  conflictingPicks: 'Some picked facts give the same subject different values. Keep only one of them.'
}

// Overlays, pickers and dialogs: prompts, model/pet pickers, hubs, agents panel,
// billing/subscription, connection setup. Owned namespaces: `overlay`, `prompt`,
// `picker`, `hub`, `agents`, `billing`, `connection`, `journey`.

export const overlaysEn = {
  prompt: {
    approval: {
      title: '⚠ approval required',
      pageMore: (from: number, to: number, total: number) =>
        `lines ${from}–${to} of ${total} · press v to see the rest before choosing`,
      pageEnd: (from: number, to: number, total: number) =>
        `lines ${from}–${to} of ${total} (end) · press v to go back to the top`,
      once: 'Allow once',
      session: 'Allow this session',
      always: 'Always allow',
      deny: 'Deny',
      tell: 'No, and tell Hermes what to do instead',
      tellHint: 'type what Hermes should do instead · Enter deny and send · Esc back',
      spendTitle: '💳 start this paid video?',
      // The card for a new scheduled job: its body is the job description, not a command.
      schedule: {
        title: '⏰ schedule this job?',
        editTitle: '⏰ change this job?',
        once: 'Allow',
        session: 'Allow for this chat',
        always: 'Always allow new jobs',
        // A card for several proposed jobs: each one can be left out before allowing.
        batchTitle: '⏰ schedule these jobs?',
        batchCount: (kept: number, total: number) => `${kept} of ${total} jobs selected`,
        batchNone: 'no job selected · an allow answers Deny',
        batchHint: (n: number) => `↑/↓ select · Space/1-${n} toggle job · Enter confirm · Esc/Ctrl+C deny`,
        jobsAbove: (n: number) => `  ↑ ${n} more job${n === 1 ? '' : 's'} above`,
        jobsBelow: (n: number) => `  ↓ ${n} more job${n === 1 ? '' : 's'} below`
      }
    },
    rewind: {
      prime: 'esc again to edit previous message',
      browse: 'Browsing transcript · ↑↓/jk scroll · ←→/hl prompts · ↵ edit · f fork · esc back',
      pending: (turn: string) => `↺ Editing prompt ${turn} — Enter rewinds here and sends · Esc Esc cancels`
    },
    find: {
      label: 'find:',
      hint: '↑↓ older/newer match · ↵ stay here · esc back',
      count: (cur: string, total: string) => `${cur}/${total}`,
      none: 'no matches'
    },
    clarify: {
      other: 'Other (type your answer)',
      skipped: '(skipped)',
      toggle: 'Space toggle',
      page: (from: number, to: number, total: number, letterKey: string) =>
        `question lines ${from}–${to} of ${total} · ${letterKey}Alt+PgDn for the rest`,
      confirmAndContinue: 'confirm and continue',
      lockAnswer: 'lock answer',
      typingHint: (enterAction: string) => `Enter ${enterAction} · Esc back`,
      hint: (enterAction: string) =>
        `↑/↓ select · Enter ${enterAction} · Tab/Shift+Tab switch question · Esc/Ctrl+C cancel`
    },
    confirm: {
      confirm: 'Yes',
      cancel: 'No',
      hint: '↑/↓ select · Enter confirm · Y/N quick · Esc cancel'
    }
  }
}

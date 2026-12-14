import type { PromptCacheCopy } from './types_prompt_cache'

export const dePromptCache: PromptCacheCopy = {
  live: 'Cache aktiv',
  cold: 'Cache kalt',
  liveTitle: until =>
    `Der Prompt-Cache ist bis ${until} aktiv — deine nächste Nachricht nutzt ihn, kostet weniger und startet schneller`,
  coldTitle: 'Der Prompt-Cache ist kalt — deine nächste Nachricht verarbeitet den ganzen Prompt zum vollen Preis neu',
  toggle: 'Prompt-Cache',
  missHeading: 'Letzter Cache-Fehltreffer',
  missNone: 'In diesem Chat noch kein Cache-Fehltreffer.',
  missUnreported: 'Dieser Anbieter meldet keine Cache-Lesevorgänge, daher ist ein Fehltreffer nicht erkennbar.',
  missCounts: (expected, surprises) => `Erwartete Neuaufbauten: ${expected} · unerwartete Fehltreffer: ${surprises}`,
  missRecached: tokens => `~${tokens} Tokens durch unerwartete Fehltreffer neu gecacht`,
  missScope: 'Nur dieser Chat: Subagenten und Keep-alives werden nicht gezählt.',
  missCause: {
    compaction: 'Komprimierung',
    route_change: 'Modell- oder Routenwechsel',
    new_session: 'neue Sitzung',
    tools_changed: 'Werkzeugliste geändert',
    system_changed: 'Systemprompt geändert',
    history_changed: 'frühere Nachrichten geändert',
    effort_changed: 'Denkaufwand geändert',
    thinking_changed: 'Denkmodus geändert',
    expired: 'Cache war abgelaufen',
    provider: 'vom Anbieter verworfen'
  },
  missConfidence: {
    expected: 'erwartet',
    likely: 'wahrscheinlich',
    possible: 'möglich',
    unknown: 'Ursache unbekannt'
  }
}

import type { PromptCacheCopy } from './types_prompt_cache'

export const itPromptCache: PromptCacheCopy = {
  live: 'Cache attiva',
  cold: 'Cache fredda',
  liveTitle: until =>
    `La cache del prompt è attiva fino alle ${until}: il prossimo messaggio la riusa, quindi costa meno e parte più in fretta`,
  coldTitle: 'La cache del prompt è fredda: il prossimo messaggio rielabora l’intero prompt al prezzo pieno',
  toggle: 'Cache del prompt',
  unknown: 'Cache',
  unknownTitle:
    'Questa route non indica quanto dura la cache del prompt: apri per vedere l’ultimo mancato riuso',
  missHeading: 'Ultimo mancato riuso della cache',
  missNone: 'Finora nessun mancato riuso in questa chat.',
  missReplyUnreported: 'L’ultima risposta non riporta le letture dalla cache.',
  missUnreported: 'Questo provider non riporta le letture dalla cache, quindi un mancato riuso non si può rilevare.',
  missCounts: (expected, surprises) => `Ricostruzioni previste: ${expected} · mancati riusi imprevisti: ${surprises}`,
  missLastTokens: (read, written) => `Token letti: ${read} · scritti: ${written} (dati del provider)`,
  missWriteUnknown: 'non riportato',
  missWritten: tokens => `Token scritti per mancati riusi imprevisti: ${tokens} (dati del provider)`,
  missRecached: tokens => `Token non letti dalla cache: ~${tokens} (stima di Hermes)`,
  scopeMain: 'Riguarda questa chat. I keep-alive non sono conteggiati.',
  scopeChild: 'Riguarda questo subagente. I keep-alive non sono conteggiati.',
  missChildren: (expected, surprises) => `Subagenti: ${expected} previsti · ${surprises} imprevisti`,
  missCause: {
    compaction: 'compressione',
    route_change: 'cambio di modello o di route',
    new_session: 'nuova chat',
    tools_changed: 'elenco degli strumenti cambiato',
    system_changed: 'prompt di sistema cambiato',
    history_changed: 'messaggi precedenti cambiati',
    effort_changed: 'livello di ragionamento cambiato',
    thinking_changed: 'modalità di ragionamento cambiata',
    expired: 'cache scaduta',
    upstream_changed: 'risposta servita da un altro upstream',
    scope_changed: 'ambito della cache cambiato',
    unexplained: 'nessun cambiamento trovato da parte di Hermes'
  },
  missConfidence: {
    expected: 'previsto',
    likely: 'probabile',
    possible: 'possibile',
    unknown: 'causa sconosciuta'
  }
}

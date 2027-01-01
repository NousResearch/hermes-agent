import type { DesktopCommandNotices } from './types_desktop_commands'

// Righe desktop di /rollback /agents /config /history /save /export /import /timestamps.
export const itDesktopCommands: DesktopCommandNotices = {
  agentsEmpty: 'Nessun subagente attivo o processo in background in questa chat.',
  checkpointsDisabled: 'I punti di controllo non sono attivati per questa sessione (imposta checkpoints.enabled in config.yaml).',
  checkpointsEmpty: 'Ancora nessun punto di controllo per questa directory di lavoro.',
  checkpointsHeader: 'Punti di controllo (prima i più recenti):',
  checkpointsHint:
    'Ripristina con /rollback <n> [file] (aggiungi --all per sovrascrivere anche le tue modifiche); anteprima con /rollback diff <n>.',
  configDefaults: '(predefiniti)',
  configFooter:
    'Cambia le impostazioni in Impostazioni, oppure modifica config.yaml con `hermes config edit` sull’host del gateway.',
  configHeader:
    'Configurazione (visualizzazione, approvazioni, impostazioni incolla e voce; tutto il resto non è mostrato):',
  error: message => `errore: ${message}`,
  exportRemote:
    '/export prepara un profilo dall’host del gateway, che non è questo computer. Esegui `hermes profile export` su quell’host.',
  historyEmpty: 'Ancora nessun messaggio.',
  historyHeader: count => `Cronologia della conversazione (${count} messaggi):`,
  historyHermes: 'Hermes',
  historyYou: 'Tu',
  importRemote:
    '/import installa un profilo sull’host del gateway, che non è questo computer. Esegui `hermes profile import <archivio>` su quell’host.',
  noDiff: 'Nessuna modifica da quel punto di controllo.',
  processesHeader: count => `Processi in background (${count}):`,
  reopenForRewind: 'Riapri questa chat per vedere la conversazione riavvolta.',
  restored: hash => (hash ? `Punto di controllo ${hash} ripristinato.` : 'Punto di controllo ripristinato.'),
  rewound: count => `${count} messaggi riavvolti da questa conversazione.`,
  rollbackFailed: error => `Rollback non riuscito: ${error}`,
  rollbackUsage: 'uso: /rollback [list] | diff <n|hash> | <n|hash> [file] [--all]',
  saveCancelled: 'Non salvato (annullato).',
  saveDialogTitle: 'Salva conversazione',
  saveLegacyRefused:
    'Non salvato: questo gateway non può esportare una copia oscurata, con nome o non JSON. Aggiorna il gateway, oppure esegui /save senza opzioni per scrivere il JSON grezzo sull’host del gateway.',
  saveUnsupported: 'errore: questa build del desktop non può salvare file',
  saveUsage: 'uso: /save [json|md|html] [nomefile] [redact]',
  backupUsage: 'uso: /backup export [profilo] | /backup import; /backup snapshot si esegue nel terminale',
  savedOnHost: path => `Salvato sull’host del gateway: ${path}`,
  savedTo: path => `Conversazione salvata in ${path}`,
  statusRunning: 'in esecuzione',
  subagentFallback: 'subagente',
  subagentsHeader: count => `Subagenti (${count}):`,
  timestampsOff: 'Timestamp: disattivati (questa finestra; imposta display.timestamps in config.yaml per mantenerlo)',
  timestampsOn: 'Timestamp: attivati (questa finestra; imposta display.timestamps in config.yaml per mantenerlo)',
  timestampsUsage: 'uso: /timestamps [on|off|status]',
  toolCalls: count => `${count} chiamate a strumenti`,
  unknownError: 'errore sconosciuto',
  unknownPath: '(percorso sconosciuto)',
  voiceChat: (button, shortcuts) => `Per avviare una chat vocale, fai clic su “${button}” alla fine della casella del messaggio vuota, oppure usa la scorciatoia vocale che trovi in Impostazioni → ${shortcuts}.`,
  restartNotTyped: '/restart funziona solo se lo scrivi tu come messaggio intero, senza file. Non è stato riavviato nulla.',
  restartOtherMachine: (machine) => `Questa chat gira su ${machine}, ma questa finestra è connessa altrove. Non è stato riavviato nulla. Passa prima a ${machine}, poi invialo di nuovo.`,
  restartUnknownMachine: (entry) => `Hermes non riesce a capire dove gira questa chat, quindi non ha riavviato nulla. Passa alla macchina su cui gira, poi scegli “${entry}” nel menu.`
}

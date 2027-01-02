import type { BackupTransferTranslations } from './types_backup_transfer'

// Impostazioni ▸ Backup e trasferimento, composta da it.ts come `settings.backup`.
export const itBackupTransfer: BackupTransferTranslations = {
  intro: 'Salva questo agente in un file, oppure copia i tuoi agenti sulla tua macchina Hermes Cloud.',
  backupCommand: 'Fai il backup di questo agente',
  transferCommand: 'Trasferisci su Hermes Cloud',
  backupTitle: 'Fai il backup di questo agente',
  backupHelp:
    'Un solo file con tutto: profili, impostazioni, memoria, skill, attività pianificate, cronologia delle chat e chiavi. Conservalo al sicuro.',
  unavailableHere:
    'Non disponibile per questo agente: le sue impostazioni sono in una configurazione remota anziché in un file di impostazioni sulla sua macchina, e backup e trasferimento copiano quel file.',
  backup: 'Backup',
  backupRunning: 'Backup in corso…',
  backupSaved: 'Salvato.',
  backupKept: path => `Conservato sull’agente in ${path}`,
  backupFailed: 'Il backup non è stato completato',
  transferTitle: 'Trasferisci su Hermes Cloud',
  transferHelp:
    'Copia i tuoi agenti sulla tua macchina Hermes Cloud. Si aggiungono agli agenti già presenti: lì non viene sostituito nulla e nulla cambia su questo computer.',
  signInTitle: 'Accedi a Hermes Cloud',
  signInHelp: 'Usa l’account Nous a cui appartengono i tuoi agenti cloud.',
  signIn: 'Accedi',
  allowAccessTitle: 'Consenti l’accesso alle tue macchine Hermes Cloud',
  allowAccessHelp:
    'Hai effettuato l’accesso a Nous Portal. Consenti una volta a questo Hermes di aprire le tue macchine Hermes Cloud e compariranno qui.',
  allowAccess: 'Consenti l’accesso alle tue macchine Hermes Cloud',
  signInWebappHelp: 'Accedi a Nous Portal da Impostazioni ▸ Provider, poi torna qui.',
  openProviders: 'Apri Provider',
  pickOrg: 'Scegli un team',
  chooseAgent: 'Scegli la macchina cloud',
  provisioning: 'Configurazione…',
  down: 'Offline',
  noAgentsTitle: 'Ancora nessuna macchina cloud',
  noAgentsHelp: 'Creane una nel Nous Portal, poi torna qui.',
  openPortal: 'Apri portale',
  newAgentTitle: 'Nuova macchina cloud',
  machinesNotListed: 'Non è ancora stato possibile elencare le tue macchine cloud.',
  newAgentHelp: 'Creane una nel Nous Portal, poi torna qui.',
  pitchTitle: 'Perché passare a Hermes Cloud?',
  pitchPoints: [
    'Sempre attivo: i tuoi agenti continuano a lavorare, rispondere ed eseguire le attività pianificate anche quando questo computer è in sospensione o spento.',
    'Senza interruzioni nell’app mobile: chatta con gli stessi agenti, cronologia compresa, dal telefono.',
    'Gli stessi agenti ovunque: desktop, web e mobile parlano con un unico posto.',
    'Il tuo computer resta com’è: gli agenti vengono copiati, non spostati.'
  ],
  agentsTitle: 'Agenti da copiare',
  collision: (cloud, name) => `${cloud} ha già un agente chiamato ${name}. Scegli un nuovo nome per questo.`,
  invalidName: 'Usa lettere minuscole, cifre, - e _ (non «default»).',
  duplicateName: 'Un altro agente qui ha già questo nome.',
  renameLabel: agent => `Nuovo nome per ${agent}`,
  copyAgents: (count, cloud) => `Copia ${count} ${count === 1 ? 'agente' : 'agenti'} su ${cloud}`,
  botNote: agent =>
    `I bot di messaggistica (Telegram, Discord…) arrivano disattivati su ${agent} e le attività pianificate arrivano in pausa, così questo computer continua a rispondere. Gli accessi restano qui: lì andrà rifatto l’accesso.`,
  cancel: 'Annulla',
  stepBackup: 'Preparazione dei tuoi agenti',
  stepUpload: 'Caricamento',
  stepRestore: agent => `Aggiunta su ${agent}`,
  doneTitle: 'Copiati',
  doneAgents: (count, cloud) =>
    count === 1
      ? `1 agente ora è su ${cloud}, accanto a quelli già presenti.`
      : `${count} agenti ora sono su ${cloud}, accanto a quelli già presenti.`,
  signInsAgain: (providers, cloud) =>
    `Rifai l’accesso a ${providers} su ${cloud}: gli accessi non lasciano mai questo computer.`,
  notAdded: (name, error) => `Non aggiunto: ${name}. ${error}`,
  botsOff: (bots, agent) =>
    `${bots} sono arrivati disattivati su ${agent}. Quando vuoi, spostali dalla pagina Messaggistica: spenti qui, attivi lì.`,
  routinesPaused: (count, agent) =>
    `${count} ${count === 1 ? 'attività pianificata è arrivata in pausa' : 'attività pianificate sono arrivate in pausa'} su ${agent}, quindi ognuna viene ancora eseguita solo qui. Quando vuoi, spostale dalla pagina Attività pianificate: in pausa qui, riprese lì.`,
  undo: 'Annulla',
  undoing: 'Annullamento…',
  openAgent: 'Apri agente',
  undoneTitle: 'Annullato',
  undoneHelp: agent => `Gli agenti aggiunti a ${agent} da questo trasferimento sono stati rimossi. Nient’altro è cambiato lì.`,
  startAgain: 'Ricomincia',
  errorTitle: 'Il trasferimento si è interrotto',
  sourceChanged: 'L’indirizzo di origine è cambiato o non è stato possibile verificarlo. Ricomincia per confermare l’origine prima del trasferimento.',
  partialHelp: agent => `Alcuni agenti potrebbero essere già su ${agent}. Annulla rimuove quelli aggiunti da questo trasferimento.`,
  retry: 'Riprova'
}

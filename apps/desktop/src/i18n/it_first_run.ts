import type { FirstRunCopy } from './types_first_run'

export const itFirstRun: FirstRunCopy = {
  guide: {
    title: 'Configura il tuo agente',
    resume: 'Riprendi la configurazione',
    upgradeRequired:
      'Hermes su questa macchina va aggiornato per la configurazione senza sessione. Su quella macchina esegui hermes update, riavvia Hermes e riprova. Le tue chat restano invariate.',
    intro: 'Qualche preferenza facoltativa e poi la tua chat normale. La configurazione non crea mai una conversazione.',
    appearance: 'Aspetto',
    model: 'Scegli un modello',
    ready: 'Il tuo modello è pronto.',
    providerNeeded: 'Collega un provider o usa il modello gratuito prima di inviare un messaggio.',
    freeModel: 'Usa il modello gratuito',
    freeUnavailable: 'Il modello gratuito non è disponibile qui. Collega un provider oppure scegline uno più tardi.',
    providers: 'Collega un provider',
    finish: 'Termina la configurazione',
    skip: 'Salta la configurazione',
    back: 'Indietro',
    check: 'Verifica la preparazione',
    checking: 'Verifica…',
    privacy: 'La condivisione delle metriche di utilizzo è facoltativa.'
  },
  beats: {
    name: 'Nome',
    theme: 'Colore d’accento',
    layout: 'Layout',
    connectors: 'App',
    plugins: 'Plugin',
    tour: 'Tour',
    build: 'Prima attività'
  },
  namePlaceholder: 'Il tuo nome',
  useName: name => `Usa “${name}”`,
  install: 'Installa',
  installed: 'Installato',
  loading: 'Caricamento…',
  noPlugins: 'Al momento non ci sono plugin da mostrare.',
  noneChosen: 'Nessuno',
  noAnswer: 'Senza risposta',
  answerRefused: 'Risposta non accettata',
  tours: {
    quick: 'Tour rapido',
    full: 'Mostrami tutto',
    skip: 'Salta, costruiamo qualcosa'
  },
  skippedAll: 'Configurazione saltata',
  skip: 'Salta la configurazione',
  skipTip: 'Chiude la configurazione guidata e apre una nuova chat.',
  skipFailed: 'Impossibile saltare la configurazione',
  localModel: {
    title: 'Questo computer può eseguire un modello in locale',
    text: (model, size) =>
      `${model} (${size}) è adatto al tuo hardware. È gratuito e le chat restano su questo computer.`,
    setUp: 'Configuralo',
    notNow: 'Non ora'
  },
  intro: {
    greeting: 'Ciao, sono Hermes.',
    plan: 'Prepariamo tutto per te. Poi facciamo qualcosa di bello.'
  },
  rerun: {
    title: 'Riesegui la configurazione iniziale',
    description:
      'Apre una nuova chat di configurazione che ripercorre i passaggi del primo avvio con il modello attuale.',
    action: 'Esegui di nuovo',
    failed: 'Impossibile avviare la configurazione'
  },
  slashOffBody: 'Funzionano come al solito una volta completata la configurazione.',
  slashOffTitle: 'I comandi slash sono disattivati durante la configurazione'
}

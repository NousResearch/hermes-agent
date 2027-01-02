import type { GatewayAutostartCopy } from './types_gateway_autostart'

export const itGatewayAutostart: GatewayAutostartCopy = {
  sectionTitle: 'Avvio',
  title: 'Esegui Hermes in background all’accesso',
  tooltip:
    'Le routine e le connessioni al telefono funzionano senza aprire l’app. Se è disattivato, apri Hermes dopo l’accesso per usarle.',
  changeLater: 'Puoi cambiarlo quando vuoi in Impostazioni → Gateway.',
  infoLabel: 'Informazioni sull’esecuzione di Hermes in background',
  status: {
    updating: 'Aggiornamento…',
    activeLaunchd: 'Attivo · LaunchAgent di macOS',
    activeSystemd: 'Attivo · servizio utente systemd',
    activeWindows: 'Attivo · avvio all’accesso di Windows',
    activeGeneric: 'Attivo · servizio di accesso installato'
  },
  applyFailed: 'Impossibile attivare l’esecuzione in background. Puoi cambiarlo più tardi nelle Impostazioni.',
  loadFailed: 'Impossibile leggere l’impostazione dell’esecuzione in background',
  saveFailed: 'Impossibile cambiare l’impostazione dell’esecuzione in background',
  unavailable: {
    managed: 'È gestito dalla configurazione del sistema, quindi Hermes non può cambiarlo qui.',
    aliasUnavailable:
      'Attiva l’alias di esecuzione dell’app Hermes in Impostazioni di Windows > App > Impostazioni app avanzate > Alias di esecuzione app, poi riprova.',
    container: 'Non disponibile quando Hermes è eseguito in un container.',
    unsupported: 'Questo computer non può eseguire Hermes in background all’accesso.'
  }
}

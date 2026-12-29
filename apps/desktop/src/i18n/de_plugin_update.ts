import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const dePluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Host-Berechtigungen',
  pinInspectionFailed: (pin, reason) => `Commit ${pin} konnte nicht geprüft werden: ${reason}`,
  pinInspectionMismatch: pin => `Commit ${pin} wurde nicht geprüft. Wiederhole die Prüfung vor der Installation.`,
  folderAccess: {
    title: 'Ordnerzugriff',
    hint: (name: string) =>
      `${name} darf Dateien in diesen Ordnern lesen und ändern, außer dem, was unten jeweils ausgeschlossen ist. Ein Widerruf gilt sofort.`,
    revoke: 'Widerrufen',
    revokeLabel: (path: string) => `Zugriff auf ${path} widerrufen`,
    revoked: (name: string, path: string) => `${name} kann ${path} nicht mehr verwenden.`,
    revokeFailed: (name: string) => `Ordnerzugriff für ${name} konnte nicht widerrufen werden`,
    excludedLabel: 'Ausgeschlossen:',
    excludedReasonSensitive: 'Schlüssel oder Zugangsdaten',
    excludedReasonProtected: 'Dateizugriff eingeschränkt',
    excludedMore: (count: number) => `und ${count} weitere`,
    excludedNone: 'Bei dieser Prüfung wurden keine ausgeschlossenen Pfade gefunden.',
    excludedTruncated: 'Nur ein Teil dieses Ordners wurde geprüft; dieselben Regeln gelten für seinen gesamten Inhalt.',
    excludedLoadFailed: 'Konnte nicht prüfen, was dieser Ordner ausschließt.',
    enforcementScope: (name: string) =>
      `Diese Grenzen gelten, wenn ${name} Dateien über seinen Ordnerzugriff öffnet. Der eigene Code von ${name} läuft nicht in einer Sandbox und ist nicht an sie gebunden.`,
    pickerTitle: (name: string) => `Ordner für ${name} auswählen`,
    pickerButton: 'Zugriff erlauben',
    refusedProtected: (name: string) =>
      `${name} kann diesen Ordner nicht verwenden: Er enthält Hermes-Einstellungen, Schlüssel oder Plugin-Daten. Wählen Sie einen Ordner, der sie nicht enthält.`,
    loadFailed: (name: string) => `Die für ${name} freigegebenen Ordner konnten nicht geladen werden.`
  },
  updateToPin: sha => `Auf ${sha} aktualisieren`,
  updateFailed: name => `${name} konnte nicht aktualisiert werden`,
  updateDesktopHalfFailed: (name, reason) =>
    `${name} wurde in Hermes aktualisiert, aber die Seite in dieser App nicht: ${reason}`,
  updated: name =>
    `${name} wurde auf den aktuellen Katalog-Pin aktualisiert. Starten Sie das Gateway neu, damit es wirksam wird.`,
  updateConsentTitle: (name: string) => `${name} fordert mehr an`,
  updateConsentBody: (name: string, sha: string) =>
    `Der neue Katalog-Pin von ${name} (${sha}) fügt Oberflächen hinzu, die die installierte Version nicht hat. Wenden Sie ihn nur an, wenn Sie ihnen vertrauen:`,
  updateConsentConfirm: 'Update anwenden',
  updateScanTitle: name => `Sicherheitsprüfung hat ${name} markiert`,
  updateScanBody: (name, count) =>
    `Das Update von ${name} erhielt das Urteil „Vorsicht“ (${count} ${count === 1 ? 'Fund' : 'Funde'}). Jedes Update wird geprüft. Wenden Sie es nur an, wenn Sie der Quelle vertrauen:`,
  updateScanMore: count => `+ ${count} weitere`,
  updateScanConfirm: 'Trotzdem aktualisieren',
  updateScanBlocked: name =>
    `Die Sicherheitsprüfung hat das Update von ${name} blockiert (Urteil „gefährlich“). Das lässt sich nicht übergehen.`,
  updatedGit: name => `${name} wurde auf den neuesten Commit aktualisiert.`
}

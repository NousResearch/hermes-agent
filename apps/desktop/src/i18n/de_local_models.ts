import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const deLocalModels: TranslationOverride<Translations['settings']['localModels']> = {
  connectionChanged: 'Verbindung für lokale Modelle geändert',
  title: 'Lokale Modelle',
  runtimeTitle: 'Lokale Laufzeit',
  runtimeReady: backend => `Bereit · ${backend}`,
  serverRunning: 'Läuft',
  runtimeInstalled: 'llama.cpp-Laufzeit installiert',
  runtimeInstalledDetail: (tag, backend) =>
    `Build ${tag}, ${backend}-Backend. Hermes startet und verwaltet den Server für Sie.`,
  installTitle: 'Lokale Laufzeit installieren',
  installDetail:
    'Lädt die llama.cpp-Inferenz-Engine herunter (einige hundert MB). Heruntergeladene Modelle laufen komplett auf diesem Rechner – kein Konto, nichts verlässt Ihren Computer.',
  installAction: 'Laufzeit installieren',
  installing: 'Laufzeit wird installiert…',
  installFailed: 'Laufzeit-Installation fehlgeschlagen',
  hardwareTitle: 'Dieser Rechner',
  hardwareTitleOn: machine => `Hardware von ${machine}`,
  installDetailOn: machine =>
    `Lädt die llama.cpp-Inferenz-Engine (einige hundert MB) auf ${machine} herunter. Heruntergeladene Modelle laufen vollständig auf ${machine}, ohne Konto.`,
  quickstartDetailOn: (model, size, machine) =>
    `Ein Klick richtet auf ${machine} alles ein: die lokale Engine, ${model} (${size} Download) und Ihre Voreinstellung für neue Chats.`,
  quickstartDetailReadyOn: (model, machine) =>
    `Ein Klick macht ${model} zu Ihrer Voreinstellung für neue Chats. Alles läuft auf ${machine}.`,
  hardwareLoading: 'Ihre Hardware wird geprüft…',
  vram: label => `${label} GPU-Speicher`,
  ram: label => `${label} RAM`,
  unifiedMemory: 'Kombinierter Speicher',
  modelsTitle: 'Modelle',
  recommended: 'Empfohlen',
  recommendedReason: {
    'product-default': 'Das Standardmodell für dieses Gerät, vom Hersteller ausgewählt.',
    'best-quality-resident':
      'Das Modell mit der höchsten Qualität, das komplett auf Ihrer GPU mit voller Geschwindigkeit läuft. Die Auswahl wägt Qualität gegen die erwartete Geschwindigkeit auf dieser Hardware ab.',
    'speed-gated-quality':
      'Ein besseres Modell würde auf diesen Rechner passen, aber bei seiner Speicherbandbreite zu langsam reagieren — das ist das beste Modell, das schnell bleibt.'
  },
  missingDefaultTitle: 'Ihr Standardmodell fehlt',
  missingDefaultDetail: model =>
    `Neue Chats sollen ${model} verwenden, aber die Datei ist nicht mehr auf der Festplatte. Wählen Sie ein anderes Modell oder laden Sie dieses erneut herunter.`,
  detectedServerTitle: 'Neue Chats nutzen einen anderen lokalen Server',
  detectedServerDetail: (model, server) =>
    `${model} ist nicht in Hermes gespeichert. Neue Chats gehen an den llama-server unter ${server}, der möglicherweise ein anderes Modell ausführt. Wenn Sie das nicht möchten, wählen Sie ein anderes Modell.`,
  noRecommendationTitle: 'Keine automatische Empfehlung für diesen Rechner',
  noRecommendationDetail:
    'Die automatische Einrichtung braucht ein kuratiertes Modell, das vollständig im Grafikspeicher oder im gemeinsamen Speicher mit voller Geschwindigkeit läuft. Sie können unten trotzdem ein Modell wählen oder weitere Modelle durchsuchen.',
  noRecommendationAction: 'Modelle durchsuchen',
  downloaded: 'Heruntergeladen',
  downloadAction: size => `Download · ${size}`,
  downloadProgress: (done, total) => `${done} von ${total} werden heruntergeladen`,
  downloadDoneToast: model => `${model} ist bereit.`,
  installDoneToast: 'Lokale Laufzeit installiert und bereit.',
  quickstartTitle: 'Ein Modell auf diesem Rechner ausführen',
  quickstartDetail: (model, size) =>
    `Ein Klick richtet alles ein: die lokale Engine, ${model} (${size} Download) und Ihre Voreinstellung für neue Chats. Nichts verlässt diesen Computer.`,
  quickstartDetailReady: model =>
    `Ein Klick macht ${model} zu Ihrer Voreinstellung für neue Chats. Alles läuft auf diesem Rechner.`,
  quickstartAction: 'Für mich einrichten',
  quickstartConfigure: 'Konfigurieren…',
  quickstartDoneToast: model => `${model} ist eingerichtet — neue Chats laufen auf diesem Rechner.`,
  quickstartFailed: 'Einrichtung des lokalen Modells fehlgeschlagen',
  quickstartStageEngine: 'Engine',
  quickstartStageModel: 'Modell',
  quickstartStageFinish: 'Fertig',
  useAction: 'Verwenden',
  activePill: 'Voreinstellung',
  updateTitle: 'Engine-Update verfügbar',
  updateDetail: (next, current) =>
    `Eine neuere llama.cpp-Version (${next}) ist bereit zur Installation – Sie verwenden ${current}. Während des Downloads laufen die Modelle weiter.`,
  updateSameBuildDetail: tag =>
    `Hermes liefert llama.cpp ${tag} jetzt mit Dateien aus, die es zum Ausführen braucht. Beim Aktualisieren wird die Engine erneut heruntergeladen; während des Downloads laufen die Modelle weiter.`,
  updateAction: 'Engine aktualisieren',
  updating: 'Engine wird aktualisiert…',
  upToDateTitle: 'Engine aktuell',
  upToDateDetail: (tag, backend) =>
    `llama.cpp ${tag} (${backend}) wird ausgeführt — der neueste Build, den Hermes mitliefert.`,
  activeDetail: 'Neue Chats verwenden dieses Modell – es wird geladen, wenn Sie Ihre erste Nachricht senden',
  activeNotLoaded: 'Wird bei Ihrer ersten Nachricht geladen',
  loadedPill: 'Im Speicher',
  placementResident: 'komplett auf GPU',
  placementSpilled: 'teils im RAM',
  placementResidentTip: 'Läuft komplett im GPU-Speicher bei diesem Kontextfenster — volle Geschwindigkeit.',
  placementSpilledTip:
    'Ein Teil dieses Modells läuft aus dem Arbeitsspeicher — es funktioniert, aber langsamer. Ein kompakterer Build oder ein kleinerer Kontext würde komplett passen.',
  loadingPill: 'Wird geladen…',
  ejectTip: 'GPU-Speicher freigeben (wird bei der nächsten Nachricht wieder geladen)',
  ejected: 'Modell entladen — GPU-Speicher freigegeben.',
  ejectFailed: 'Das Modell konnte nicht entladen werden',
  stopServer: 'Ausschalten',
  startServer: 'Einschalten',
  runtimeRunningDetail:
    'Der lokale Server läuft. Wenn Sie ihn ausschalten, wird der gesamte GPU-Speicher freigegeben, und neue Chats können keine lokalen Modelle verwenden, bis Sie ihn wieder einschalten.',
  serverStopped: 'Lokaler Server gestoppt — GPU-Speicher freigegeben.',
  serverStarted: 'Lokaler Server läuft.',
  serverStopFailed: 'Der lokale Server konnte nicht gestoppt werden',
  serverStartFailed: 'Der lokale Server konnte nicht gestartet werden',
  activating: 'Wird gestartet…',
  activateFailed: model => `Konnte nicht zu ${model} wechseln`,
  activateDoneToast: model => `Neue Chats verwenden ${model}.`,
  downloadFailed: model => `Download von ${model} fehlgeschlagen`,
  pillFitsGpu: 'Passt auf Ihre GPU',
  pillUsesRam: 'Verwendet Arbeitsspeicher',
  pillTooBig: 'Zu groß für diesen Rechner',
  browseTitle: 'Weitere Modelle finden',
  browseHint:
    'Durchsuchen Sie ganz Hugging Face. Hier heruntergeladene Modelle werden automatisch an Ihren Rechner angepasst, aber nicht von uns getestet.',
  browsePlaceholder: 'Modelle nach Name oder Autor suchen…',
  browseSearching: 'Hugging Face wird durchsucht',
  browseListing: 'Modelldateien werden gelesen',
  browseShowFiles: 'Dateien anzeigen',
  browseRefresh: 'Aktualisieren',
  browseDownloads: 'Downloads',
  browseLikes: 'Likes',
  browseGated: 'erfordert Hugging-Face-Anmeldung',
  browseNoGguf: 'Keine kompatiblen Modelldateien gefunden.',
  browseFitUnknown: 'Passform unbekannt',
  browseAlreadyDownloaded: 'Bereits heruntergeladen.',
  addedByYou: 'Von Ihnen hinzugefügt',
  browseDownloadStarted: '{name} wird heruntergeladen',
  browseDownloadAria: '{name} herunterladen',
  sideloadButton: 'Modelldatei hinzufügen',
  sideloadTitle: 'Eine GGUF-Modelldatei wählen',
  sideloadDone: '{name} hinzugefügt.',
  sideloadAlreadyPresent: 'Bereits in Ihrer Bibliothek.',
  pillFullContext: max => `Voller ${max}-Kontext`,
  pillFullContextTip: 'Läuft von Anfang an mit dem kompletten Kontextfenster des Modells',
  pillUpTo: max => `Bis zu ${max} Kontext`,
  pillGrowsTip: 'Wächst automatisch, wenn Ihr Gespräch mehr Platz braucht',
  pillVision: 'Sieht Bilder',
  deleteAction: 'Modell löschen',
  deleteConfirm: model => `${model} von der Festplatte löschen?`,
  deleted: model => `${model} gelöscht.`,
  deleteFailed: 'Löschen fehlgeschlagen'
}

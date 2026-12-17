export const deSharedMetrics = {
  consentTitle: 'Nutzungsstatistiken teilen?',
  dialogTitle: 'Nutzungsstatistiken',
  consentBody:
    'Hermes kann zählen, wie Sie es nutzen: Sitzungsdauer, welche Modelle und Tools laufen und wann etwas fehlschlägt. Ihre Nachrichten, Dateien, Pfade oder Fehlertexte werden nie aufgezeichnet.',
  whatIsCollected: 'Was gezählt wird',
  collectedActivity: 'Sitzungen: Dauer, Ergebnis, Fehlertyp, aktive Zeit pro Tag',
  collectedModels: 'Modelle, Token-Summen, Welcome- oder Portal-Routen, erneute Versuche und Ausweichrouten. Außerdem: Auslöser von Installationen, unterbrochene Aufgaben und Übertragungsstatus der Metriken',
  collectedNames:
    'Funktionen: genutzte integrierte Tools, Befehle und App-Bereiche sowie geänderte oder abgeschaltete Einstellungen',
  collectedMilestones:
    'Einrichtung: welche Schritte abgeschlossen sind, Anbieterverbindungen, wie viele Skills, Plugins und Jobs',
  collectedReliability: 'App-Zustand: Abstürze, Start- und Antwortgeschwindigkeit, Updates, Messaging-Verbindungen, wie viele Gateways welcher Art du verbindest, wie sie sich anmelden und starten und ob die Verbindung klappt',
  collectedUsage:
    'Agentenqualität: verfehlte Bearbeitungen, fehlerhafte Tool-Aufrufe, festgefahrene Schleifen, Kosten pro Aufgabe',
  collectedMachine: 'Gerät: Betriebssystem, RAM-Bereich, GPU-Typ, Hermes-Version, Nutzung lokaler Modelle',
  sending:
    'Wenn Sie teilen, sendet Hermes Statistiken einmal täglich mit einer zufälligen ID für dieses Profil an Nous. Abgesehen von einem einmaligen Hinweis, dass Hermes installiert wurde, werden Statistiken von vor Ihrer Zustimmung nie gesendet. Sie können das jederzeit in den Einstellungen ändern.',
  readDocs: 'Alle Details lesen',
  share: 'Mit Nous teilen',
  off: 'Nein, danke',
  saveFailed: 'Ihre Auswahl konnte nicht gespeichert werden',
  sendLabel: 'Nutzungsstatistiken mit Nous teilen',
  sendDesc:
    'Nur Zählwerte, einmal täglich mit einer zufälligen ID für dieses Profil gesendet. Niemals Ihre Nachrichten, Dateien, Pfade oder Fehlertexte.',
  unavailable: 'Aktualisieren Sie das Hermes-Backend, um diese Einstellung zu ändern.',
  stripBody: 'Nur Zählwerte. Niemals Ihre Nachrichten oder Dateien.',
  stripReaskBody:
    'Wir fragen noch einmal: Eine frühere Version konnte „Nein danke“ speichern, bevor Sie diese Frage gesehen haben.',
  stripChoices: { share: 'Mit Nous teilen', off: 'Nein danke' },
  stripDetails: 'Details',
  dataUse: {
    title: 'Datennutzung durch den Modellanbieter',
    intro: 'Nutzungsstatistiken betreffen nur Hermes. Sie abzuschalten ändert nicht, was Ihr Modellanbieter mit Ihren Chats macht.',
    chats: 'Chats und Dateien in Nutzungsstatistiken',
    chatsValue: 'Nie enthalten',
    training: 'Modelltraining',
    retention: 'Aufbewahrung',
    notByDefault: 'Standardmäßig nicht für Training verwendet',
    trains: 'Wird zum Training der Modelle des Anbieters verwendet',
    depends: 'Hängt vom vorgelagerten Anbieter und Ihren Kontoeinstellungen ab',
    unknown: 'Unbekannt: für diese Route nicht geprüft',
    days: (days: number) => `Standardmäßig bis zu ${days} Tage aufbewahrt`,
    source: 'Richtlinie des Anbieters',
    controls: 'Datenschutzeinstellungen des Kontos',
    noRoute: 'Für diesen Agenten ist kein Modell eingerichtet.',
    unverified: 'Keine geprüfte Richtlinie für diesen Endpunkt.'
  }
}

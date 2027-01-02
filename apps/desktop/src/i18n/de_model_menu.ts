export const deModelMenu = {
  pickDeferred: (model: string) => `${model} gilt ab deiner nächsten Nachricht`,
  search: 'Modelle durchsuchen',
  noModels: 'Keine Modelle gefunden',
  editModels: 'Modelle bearbeiten…',
  followDefault: 'Standard aus den Einstellungen verwenden',
  refreshModels: 'Modelle aktualisieren',
  refreshModelsUpdated: 'Modellliste aktualisiert.',
  refreshModelsUnchanged: 'Keine Änderungen an der Modellliste.',
  refreshModelsFailed: 'Die Modellliste konnte nicht aktualisiert werden.',
  refreshModelsUnreachable: (names: string) => `Nicht erreichbar: ${names}`,
  refreshModelsFallback: (names: string) => `Live-Liste nicht verfügbar: ${names}`,
  catalogStatus: {
    fallback: 'Aktuelle Liste nicht abrufbar. Einige integrierte Modelle sind eventuell nicht verfügbar.',
    pending: 'Verfügbare Modelle werden geprüft. Die Liste kann sich ändern.'
  },
  favorites: 'Favoriten',
  addFavorite: 'Zu Favoriten hinzufügen',
  removeFavorite: 'Aus Favoriten entfernen',
  favoriteShortcut: '⇧ Klick',
  fast: 'Schnell',
  free: 'kostenlos',
  cacheRead: 'Cache-Lesung',
  priceTitle: (input: string, output: string, cache: string) =>
    `Eingabe ${input}/Mtok · Ausgabe ${output}/Mtok` + (cache ? ` · Cache-Lesung ${cache}/Mtok` : ''),
  localSetup: {
    title: 'Lokal ausführen · kostenlos, privat',
    text: (model: string, size: string) => `${model} passt auf diesen Rechner · ${size} Download`,
    action: 'Einrichten'
  },
  limited: 'Limitiert',
  limitedUntil: (time: string) => `Limitiert bis ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} hat sein Nutzungslimit erreicht. Es wird um ${time} zurückgesetzt; du kannst schon jetzt ein Modell für danach wählen.`
      : `${provider} hat sein Nutzungslimit erreicht. Du kannst schon jetzt ein Modell für die Zeit nach dem Zurücksetzen wählen.`,
  modelResets: (time: string) => `wieder ab ${time}`,
  modelLimitedTip: (time: string) =>
    `Dieses Modell hat sein eigenes Limit erreicht und ist ab ${time} wieder verfügbar. Andere Modelle hier funktionieren weiterhin.`,
  allowanceUsed: (percent: string) => `${percent} % verbraucht`,
  allowanceRemaining: (percent: string) => `${percent} % übrig`,
  modelShares: 'Nutzungsanteil je Modell',
  usageUnavailable: 'Nutzung vorübergehend nicht verfügbar',
  usageLastKnown: (percent: number, ago: string) => `${percent}% übrig, Stand ${ago}`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `${percent} % übrig · zurückgesetzt ${time}` : `${percent} % übrig`,
  poolAccounts: (count: number) => `${count} ${count === 1 ? 'Konto' : 'Konten'}`,
  poolLimited: (limited: number, total: number) => `${limited}/${total} Konten limitiert`,
  poolAccount: (number: number) => `Konto ${number}`,
  poolUnknown: 'Nutzung nicht verfügbar',
  sessionExpired: 'Sitzung abgelaufen',
  sessionExpiredDetail: 'Deine Sitzung ist abgelaufen. Verbinde dich erneut, um fortzufahren.',
  signInExpired: (provider: string) => (provider ? `Anmeldung bei ${provider} abgelaufen` : 'Anmeldung abgelaufen'),
  poolUnavailable: 'Erneut anmelden',
  usageTip: (provider: string) => `${provider} ist fast am Nutzungslimit.`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}: ${percent} % übrig, zurückgesetzt ${time}` : `${label}: ${percent} % übrig`
}

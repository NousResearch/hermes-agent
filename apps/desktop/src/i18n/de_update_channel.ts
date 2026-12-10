export const deUpdateChannel = {
  title: 'Update-Kanal',
  backendTitle: 'Backend-Update-Kanal',
  description:
    'Stabil installiert nur veröffentlichte Releases. Canary folgt Nightly-Vorabversionen. Jeder Commit folgt dem main-Branch, sobald Änderungen eintreffen.',
  stable: 'Stabile Releases',
  main: 'Jeder Commit',
  stableConfirmTitle: 'Zu stabilen Releases wechseln?',
  stableConfirmBody:
    'Hermes wechselt zum neuesten veröffentlichten Release, das älter sein kann als der Code, den du gerade nutzt. Von neuerem Code geschriebene Daten werden eventuell nicht korrekt gelesen – sichere sie vorher.',
  stableConfirm: 'Zu Stabil wechseln',
  failed: 'Update-Kanal konnte nicht geändert werden',
  detailsLabel: 'Kanal',
  branch: (b: string) => `Branch: ${b}`,
  change: 'Ändern',
  latestRelease: (v: string) => `Du nutzt das neueste stabile Release (${v}).`,
  rollbackTitle: (v: string) => `Zurück zum stabilen Release ${v}`,
  rollbackBody: (v: string) =>
    `Dieser Build ist neuer als das stabile Release ${v}. Die Installation setzt Hermes auf dieses Release zurück.`,
  heldBody: (v: string) =>
    `Dieser Build ist neuer als das stabile Release ${v}, und deine Sitzungen nutzen bereits seine Gateway-Laufzeit, die ${v} nicht öffnen kann. Hermes bleibt bei diesem Build, bis ein neueres stabiles Release erscheint.`,
  rollbackAction: (v: string) => `Zurück auf ${v}`,
  allChanges: 'Alle Änderungen ansehen',
  packagedStableDescription:
    'Dieses Paket folgt stabilen Releases. Installiere Canary parallel, um Nightly-Vorabversionen zu testen, ohne diese App zu ersetzen.',
  packagedStoreDescription:
    'Der Microsoft Store verwaltet Updates für diesen Stabil-Build. Canary ist eine separate Parallelinstallation zum Testen von Nightly-Vorabversionen.',
  packagedCanaryDescription:
    'Dieses Paket folgt Canary-Nightly-Vorabversionen. Installiere Stabil parallel, wenn du auch veröffentlichte Releases nutzen möchtest.',
  packagedChannelDescription: (c: string) =>
    `Dieses Paket ist für den Kanal ${c} erstellt. Installiere Stabil parallel, wenn du auch veröffentlichte Releases nutzen möchtest.`,
  aboutCanary: 'Über Canary',
  downloadCanary: 'Canary herunterladen',
  downloadStable: 'Stabil herunterladen'
}

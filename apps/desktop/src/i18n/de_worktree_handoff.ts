import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const deWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'Arbeit in den Haupt-Checkout verschieben',
  moveBack: name => `Arbeit zurück nach ${name} verschieben`,
  titleToMain: 'Arbeit in den Haupt-Checkout verschieben',
  description: (branch, to) =>
    `Checkt ${branch} mit den nicht committeten Änderungen in ${to} aus und verschiebt diesen Chat dorthin. Der verlassene Ordner bleibt sauber zurück.`,
  thisCommit: 'diesen Commit',
  ahead: count => (count === 1 ? '1 Commit voraus' : `${count} Commits voraus`),
  changes: count =>
    count === 1
      ? '1 nicht committete Änderung wird mitgenommen'
      : `${count} nicht committete Änderungen werden mitgenommen`,
  noChanges: 'Keine nicht committeten Änderungen',
  stagedKept: 'Gestagte Änderungen bleiben gestagt.',
  ignoredStay: 'Ignorierte Dateien (etwa .env und Build-Ausgaben) bleiben, wo sie sind.',
  status: { added: 'neu', deleted: 'gelöscht', modified: 'geändert', untracked: 'nicht verfolgt' },
  checking: 'Beide Checkouts werden geprüft…',
  checkFailed: 'Die Checkouts konnten nicht geprüft werden',
  move: 'Arbeit verschieben',
  moving: 'Wird verschoben…',
  blockDestinationDirty: where =>
    `${where} hat nicht committete Änderungen. Committe oder stashe sie dort und verschiebe dann erneut. Es wurde nichts geändert.`,
  blockOverlap: paths => `An beiden Orten geändert: ${paths}`,
  blockOperation: (where, operation) =>
    `In ${where} läuft gerade ein ${operation}. Schließe ihn ab oder brich ihn zuerst ab.`,
  blockHandoffRunning:
    'Ein anderes Hermes-Fenster verschiebt noch Arbeit in diesem Repository. Warte, bis es fertig ist, und versuche es erneut. Es wurde nichts geändert.',
  blockLocked: where =>
    `Git ist in ${where} beschäftigt (index.lock). Warte, bis es fertig ist, und versuche es erneut.`,
  blockDifferentRepo: 'Diese Ordner gehören zu verschiedenen Repositorys.',
  blockSameCheckout: 'Dieser Chat arbeitet bereits in diesem Checkout.',
  blockNoCommit: 'Dieser Checkout hat noch keine Commits.',
  blockBusyChat: 'In einem dieser Ordner arbeitet noch ein Chat. Warte, bis er fertig ist.',
  movedTitle: 'Arbeit verschoben',
  movedBody: (branch, to) => `${branch} und die Änderungen sind jetzt in ${to}.`,
  unwoundTitle: 'Es wurde nichts verschoben',
  unwoundBody: reason => `Das Verschieben ist fehlgeschlagen; beide Checkouts wurden wiederhergestellt. ${reason}`,
  unwindFailedTitle: 'Das Verschieben wurde unterwegs abgebrochen',
  unwindFailedBody: (ref, where) =>
    `Deine Arbeit ist unter ${ref} gesichert. Zum Wiederherstellen in ${where} ausführen: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'Arbeit zurückgebracht',
  rebindFailedBody:
    'Der Chat konnte den Ordner nicht wechseln, daher wurde die Arbeit an ihren Ursprungsort zurückverschoben.',
  returnFailedTitle: 'Arbeit konnte nicht zurückgebracht werden',
  returnFailedBody: (where, reason) =>
    `Der Chat konnte den Ordner nicht wechseln, und das Zurückbringen der Arbeit ist fehlgeschlagen. Deine Arbeit liegt weiterhin in ${where}. ${reason}`,
  seedToggle: 'Nicht committete Änderungen mitnehmen',
  seedHint: 'Kopiert die markierten Dateien in den neuen Worktree. Dieser Checkout bleibt unverändert.',
  seedUntrackedHint: 'Neue Dateien werden nur kopiert, wenn du sie markierst. Ignorierte Dateien werden nie kopiert.',
  seedNone: 'Keine nicht committeten Änderungen in diesem Checkout.',
  seedCount: (selected, total) => `${selected} von ${total} Dateien`,
  seedConflict:
    'Die markierten Änderungen lassen sich nicht sauber auf diese Basis anwenden, daher wurde kein Worktree erstellt.'
}

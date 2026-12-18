import type { ReviewCompareCopy } from './types_review_compare'

export const deReviewCompare: ReviewCompareCopy = {
  menu: 'Vergleichen…',
  pastTurns: 'Frühere Runden',
  noTurns: 'In diesem Ordner wurden noch keine Runden erfasst',
  turnNotRecorded: prompt => `${prompt} (nicht erfasst)`,
  untitledTurn: 'Runde ohne Eingabe',
  chooseBase: 'Branch, Tag oder Commit…',
  refLabel: 'Vergleichen mit',
  refPlaceholder: 'release/1.2, v2.0 oder ein Commit',
  modeMergeBase: 'Wo dieser Branch davon abzweigte',
  modeCommit: 'Genau dieser Commit',
  compare: 'Vergleichen',
  cancel: 'Abbrechen',
  errorInvalid: 'Gib einen Branch-, Tag- oder Commit-Namen ein.',
  errorUnknown: ref => `Kein Branch, Tag oder Commit namens ${ref}.`,
  errorUnrelated: ref => `${ref} hat keine gemeinsame Historie mit diesem Branch.`,
  pinnedTurn: prompt => `Runde: ${prompt}`,
  pinnedTarget: (ref, sha) => `Seit ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'Schreibgeschützt',
  committedDuringTurn: 'Enthält Commits, die in dieser Runde erstellt wurden.',
  changedBeforeTurn:
    'Vor dieser Runde wurden Dateien außerhalb des Agenten geändert; diese Änderungen werden nicht angezeigt.',
  movedSameBase: (ref, target) => `${ref} zeigt jetzt auf ${target}; die Vergleichsbasis bleibt gleich.`,
  movedNewBase: (ref, sha) =>
    `${ref} hat sich bewegt; die Basis wäre jetzt ${sha}. Angezeigt wird weiter die festgelegte Basis.`,
  baseMoved: (ref, sha) =>
    `Die Verzweigungsbasis zu ${ref} ist jetzt ${sha}. Angezeigt wird weiter die festgelegte Basis.`,
  tipMoved: head => `HEAD steht jetzt auf ${head}. Angezeigt wird weiter das festgelegte Ende.`,
  refGone: ref => `${ref} lässt sich nicht mehr auflösen. Angezeigt wird weiter die festgelegte Basis.`,
  useNewBase: 'Neue Basis verwenden',
  useNewTip: 'Neue Commits einbeziehen',
  unavailable:
    'Dieser Bereich ist nicht mehr verfügbar: Git hat den Snapshot aufgeräumt. Stattdessen wird nichts anderes angezeigt.',
  clear: 'Vergleich aufheben',
  askReview: 'Agent um Review bitten',
  askReviewPrompt: (repo, what, command, snapshot) =>
    `Prüfe ${what} in ${repo}. Lies die Änderungen genau mit diesem Befehl: \`${command}\`.${snapshot ? ' Mindestens ein Ende ist ein Hermes-Turn-Snapshot außerhalb des Repositorys; die Einstellung GIT_ALTERNATE_OBJECT_DIRECTORIES lässt git ihn nur für diesen einen Befehl lesen. Kopiere nichts davon ins Repository und schreibe nicht in dieses Verzeichnis.' : ''} Nur lesen: keine Dateien ändern. Kriterien: `
}

// The project instructions dialog's copy (fr), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const frProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'Instructions du projet…',
  title: 'Instructions du projet',
  description:
    "Les règles qu'un nouveau chat de ce projet charge, pour chaque dossier. Un enregistrement s'applique aux nouveaux chats ; les chats déjà ouverts gardent leurs instructions.",
  loading: 'Lecture des instructions…',
  loadFailed: 'Impossible de lire les instructions du projet',
  conflict: 'Ces dossiers chargent des règles différentes. Un nouveau chat suit le dossier où il démarre.',
  primary: 'Les nouveaux chats démarrent ici',
  missingFolder: 'Dossier introuvable',
  noRules: "Aucun fichier d'instructions. Un nouveau chat démarre ici sans règles de projet.",
  status: {
    loaded: 'Chargé',
    truncated: 'Chargé, tronqué à la taille maximale',
    flagged: "Chargé, signalé par l'analyse de sécurité",
    shadowed: 'Non chargé : un fichier prioritaire l’emporte',
    blocked: "Non chargé : bloqué par l'analyse de sécurité",
    empty: 'Non chargé : vide',
    unreadable: 'Non chargé : illisible',
    skipped: 'Non chargé : hors du projet',
    suppressed: "Non chargé : dossier d'installation de Hermes"
  },
  tokens: count => `~${count.toLocaleString()} jetons`,
  fileLabel: name => `${name} de ce dossier`,
  editHint: 'Un .hermes.md ici a priorité sur AGENTS.md, CLAUDE.md et .cursorrules.',
  editPlaceholder: 'Règles que chaque nouveau chat de ce dossier doit suivre…',
  notCreated: "Pas encore créé. L'enregistrement le crée.",
  saved: "Enregistré. Les nouveaux chats de ce dossier l'utilisent.",
  saveFailed: "Impossible d'enregistrer les instructions du projet",
  stale:
    "Ce fichier a changé sur le disque après son ouverture, votre modification n'a donc pas été enregistrée. Rechargez pour voir le fichier actuel.",
  reload: 'Recharger',
  linked: 'Ce fichier est un lien. Modifiez plutôt le fichier vers lequel il pointe.',
  managed: 'Les instructions du projet sont gérées pour cet agent et ne peuvent pas être consultées ni modifiées ici.'
}

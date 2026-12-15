import type { ProjectCommandsCopy } from './types_project_commands'

export const frProjectCommands: ProjectCommandsCopy = {
  menu: 'Commandes du projet',
  heading: project => `Commandes du projet · ${project}`,
  review: 'Vérifier les commandes du projet…',
  reviewChanged: 'Les commandes ont changé. Vérifiez-les…',
  reviewTitle: 'Vérifier les commandes du projet',
  reviewIntro: file =>
    `Ces commandes viennent de ${file}. Chacune ne s’exécute que si vous la choisissez, dans un nouvel onglet de terminal sur cet appareil.`,
  reviewChangedIntro: file =>
    `${file} a changé depuis que vous lui avez fait confiance. Vérifiez chaque commande avant de faire confiance à cette version.`,
  trust: 'Faire confiance à ces commandes',
  folder: 'Dossier',
  environment: 'Environnement',
  platforms: 'Plateformes',
  allPlatforms: 'Toutes',
  none: 'Aucune',
  neverRun: 'Pas encore exécutée dans ce worktree',
  lastPassed: when => `Dernière exécution réussie · ${when}`,
  lastFailed: (code, when) => `Dernière exécution en échec (code ${code}) · ${when}`,
  skipped: count => (count === 1 ? '1 entrée ignorée : elle enfreint une règle' : `${count} entrées ignorées : elles enfreignent une règle`),
  invalid: 'Le fichier de commandes n’est pas un JSON valide avec une liste « commands ».',
  tooLarge: 'Le fichier de commandes est trop volumineux pour être lu.',
  missing: label => `« ${label} » ne figure plus dans le fichier de commandes du projet.`,
  exited: (label, code) => `${label} s’est terminé avec le code ${code}. Relancez-le depuis le menu du terminal.`
}

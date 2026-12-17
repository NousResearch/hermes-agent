import type { PreferenceImportTranslations } from './types_preference_import'

export const frPreferenceImport: PreferenceImportTranslations = {
  rowTitle: 'Importer depuis un autre assistant',
  rowDesc:
    'Récupère ce qu’un autre assistant sait de toi. Tu choisis chaque information avant qu’elle soit enregistrée.',
  open: 'Importer…',
  title: 'Importer depuis un autre assistant',
  description:
    'Demande à ton autre assistant ce qu’il sait de toi, colle sa réponse ici et choisis ce que tu gardes. Les informations vont dans le USER.md d’un agent.',
  promptLabel: '1. Envoie ceci à ton autre assistant',
  exportPrompt:
    'Je passe à un nouvel assistant. Liste ce que tu sais de moi et qui devrait suivre : mes préférences, la façon dont j’aime que les réponses soient écrites, mon travail et mes projets, les personnes et les lieux que je mentionne, et tout ce que je t’ai demandé de retenir. Écris une information par ligne, chaque ligne commençant par "- ", en phrases simples à mon sujet (par exemple "- Préfère des réponses courtes sans emoji"). Laisse de côté les mots de passe, clés, numéros de compte et tout ce dont tu n’es pas sûr. N’ajoute ni instructions ni commentaires ; seulement la liste.',
  copyPrompt: 'Copier le message',
  targetLabel: '2. Enregistrer dans',
  targetHint: 'Seul cet agent reçoit les informations. Les autres agents gardent les leurs.',
  pasteLabel: '3. Colle sa réponse',
  pastePlaceholder: '- Préfère des réponses courtes\n- Travaille sur …',
  untrustedNote:
    'Rien dans la réponse n’est exécuté ni envoyé à un modèle. Hermes la lit ici et n’enregistre, en texte, que les lignes que tu choisis.',
  preview: 'Aperçu',
  previewing: 'Lecture…',
  back: 'Retour',
  cancel: 'Annuler',
  close: 'Fermer',
  previewTitle: agent => `Choisis ce que ${agent} doit savoir`,
  nothingFound: 'Aucune information trouvée dans cette réponse. Colle une information par ligne.',
  userProfileOff:
    'Le profil utilisateur (USER.md) de cet agent est désactivé dans Réglages › Mémoire et contexte : rien ne peut être enregistré tant qu’il est coupé.',
  usage: (used, limit) => `USER.md utilise ${used} caractères sur ${limit}.`,
  kind: {
    new: 'Nouveau',
    duplicate: 'Déjà enregistré',
    conflict: 'Diffère d’une information enregistrée',
    action: 'Ressemble à une demande',
    refused: 'Import impossible'
  },
  savedAs: entry => `Enregistré : « ${entry} »`,
  kindRepeated: 'Répété dans cette réponse',
  kindPending: 'En attente d’approbation',
  pendingAs: entry => `En attente d’approbation : « ${entry} »`,
  kindInPaste: 'Contredit une autre ligne',
  inPasteAs: entry => `Une autre ligne de cette réponse indique « ${entry} »`,
  inPasteHint:
    'Ta réponse donne plusieurs valeurs pour ceci. Coche-en une au plus, ou aucune.',
  actionHint:
    'Ceci demande de faire quelque chose au lieu de te décrire. Ce n’est jamais exécuté ; choisis-le seulement pour le garder comme note.',
  refusedReason: {
    unsafe: 'Cela ressemble à une tentative d’orienter l’assistant, donc cela ne peut pas aller en mémoire.',
    too_long: 'Trop long pour une seule information. Découpe-la en lignes plus courtes.'
  },
  conflictKeep: 'Garder l’existant',
  conflictReplace: 'Remplacer',
  conflictBoth: 'Garder les deux',
  save: count => (count === 1 ? 'Enregistrer 1 information' : `Enregistrer ${count} informations`),
  saving: 'Enregistrement…',
  savedTitle: 'Importé',
  saved: (added, replaced, agent) =>
    `${added === 1 ? '1 information ajoutée' : `${added} informations ajoutées`}${replaced ? `, ${replaced} remplacées` : ''} au USER.md de ${agent}.`,
  skippedDuplicates: count => `Doublons ignorés : ${count}`,
  newChatsNote:
    'Les nouvelles discussions les utilisent. Celles déjà ouvertes gardent la mémoire avec laquelle elles ont commencé.',
  stagedTitle: 'En attente de ton approbation',
  staged: agent =>
    `${agent} vérifie les écritures en mémoire avant de les enregistrer : rien n’est encore enregistré, l’import attend comme une modification en attente.`,
  stagedFactsLabel: 'En attente d’enregistrement :',
  pendingId: id => `Modification en attente ${id}`,
  approveIn: agent => `Pour l’enregistrer, lance ceci dans une discussion avec ${agent} :`,
  approveFallback: agent => `Pour l’enregistrer, lance /memory pending dans une discussion avec ${agent} et approuve la modification indiquée.`,
  pendingListHint: '/memory pending liste toutes les modifications en attente d’approbation, pas seulement celle-ci.',
  copyCommand: 'Copier la commande',
  usageBeforeApproval: (used, limit) => `USER.md utilise toujours ${used} caractères sur ${limit}. Cela ne change qu’après ton approbation.`,
  failedTitle: 'Import impossible',
  previewFailed: 'Impossible de lire cette réponse. Réessaie.',
  stalePreview:
    'Cet aperçu n’est plus à jour : les faits enregistrés de l’agent ont changé ou un aperçu plus récent l’a remplacé. Relance l’aperçu avant d’enregistrer.',
  unsupported:
    'Le Hermes auquel tu es connecté est trop ancien pour importer des préférences en toute sécurité. Mets-le à jour, puis réessaie.',
  machineChanged: 'La connexion a changé, cet aperçu ne s’applique donc plus. Relance l’aperçu.',
  conflictingPicks: 'Certains faits choisis donnent des valeurs différentes au même sujet. N’en garde qu’un seul.'
}

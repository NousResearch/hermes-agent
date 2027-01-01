import type { TranslationOverrides } from './define-locale'

// Provider-source copy for Capabilities > Skills, wired into fr.ts as `catalog`.
export const frCatalog = {
  about: 'À propos',
  added: 'Ajouté',
  documentation: 'Documentation',
  repository: 'Dépôt',
  requires: 'Nécessite',
  tierLabels: { official: 'Officiel', verified: 'Vérifié', community: 'Communauté' },
  provider: {
    review: (action: string) => `Vérifier ${action}`,
    confirm: (action: string) => `Confirmer ${action}`,
    actions: { install: 'l’installation', update: 'la mise à jour', uninstall: 'la désinstallation' },
    managed:
      'Installé depuis cette source. Les mises à jour et la suppression sont d’abord examinées ; la source décide du traitement des modifications locales.',
    loading: 'Chargement de la source…',
    empty: 'Cette source ne contient aucune compétence correspondante.',
    signIn: 'Connectez-vous via le plugin fournisseur pour parcourir cette source.',
    unavailable: 'Cette source est indisponible. Vos compétences locales sont inchangées.',
    incomplete: 'La vérification est incomplète ou la politique du fournisseur n’autorise pas la confirmation.',
    changed: 'Cette vérification n’est plus à jour. Fermez-la et demandez une nouvelle vérification.',
    unknown:
      'Le résultat n’est pas encore connu. Récupérez la confirmation d’origine avant de lancer une autre action.',
    recover: 'Récupérer l’opération d’origine',
    setup: 'Instructions de configuration uniquement. La confirmation n’exécute pas ces instructions.',
    more: (source: string) => `Charger plus : ${source}`,
    scanVerdict: 'Verdict de l’analyse',
    verdicts: { safe: 'sûr', caution: 'prudence', dangerous: 'dangereux', unknown: 'inconnu' },
    preview: 'Aperçu de la compétence',
    status: {
      not_installed: 'Non installée',
      installed: 'Installée',
      removed: 'Supprimée hors de cette source',
      unmanaged_local: 'Copie locale non gérée',
      pending: 'Opération en attente',
      unavailable: 'Source indisponible',
      unknown: 'Résultat inconnu',
      completed: 'Terminée',
      failed: 'Opération refusée'
    }
  }
} satisfies TranslationOverrides['catalog']

# Kanban Mission Control — activation

Panneau desktop **en lecture seule** : board par lanes, filtres, alerte `running`,
vue Bots (roster + agrégats), vue « À décider » (file humaine). Aucune écriture,
aucun SSH, aucun secret affiché.

## Où vivent les deux moitiés (source de vérité : ce dépôt)

| Moitié | Emplacement versionné | Emplacement installé |
|---|---|---|
| Backend (dashboard API, 8 routes GET) | `plugins/kanban-mission-control/dashboard/plugin_api.py` | — (bundled : monté automatiquement, **aucune** entrée `plugins.enabled`) |
| Panneau desktop | `plugins/kanban-mission-control/desktop/plugin.js` | `~/.hermes/desktop-plugins/kanban-mission-control/plugin.js` |

Le backend est **bundled** parce que `ctx.rest` est limité au namespace du plugin
(`/api/plugins/kanban-mission-control/*`) : un backend de plugin utilisateur
devrait être recopié dans chaque profil pour y être servi. Une seule copie
bundled sert tous les profils.

Routes : `GET /boards`, `/board?board=<slug>`, `/boards/aggregate`,
`/tasks/{id}?board=<slug>`, `/bots`, `/hist`, `/hist/profiles`, `/ro-inbox`.
`/boards` et `/boards/aggregate` renvoient `errors[]` : un board illisible est nommé dans un
bandeau non bloquant, les autres restent sélectionnables. `/ro-inbox` classe sur les colonnes
structurées ; une carte sans `block_kind` tombe dans « Autres », visible et filtrable,
comptée séparément comme « à trier » sans être actionnable.

## Installer / mettre à jour le panneau

```bash
cp plugins/kanban-mission-control/desktop/plugin.js \
   ~/.hermes/desktop-plugins/kanban-mission-control/plugin.js
```

Le test `tests/test_plugin_api_contract.py::test_installed_desktop_half_matches_the_versioned_one`
échoue si la copie installée diverge de celle du dépôt.

## Activer (opt-in)

Le plugin desktop est livré avec `defaultEnabled: false`.

1. **Settings → Plugins** : activer « Kanban Mission Control » ;
2. si `plugin.js` a atterri après le démarrage de l'application :
   **Cmd+K → Reload desktop plugins** ;
3. le panneau s'ouvre par l'entrée de barre latérale « Mission Control », la puce
   de barre de statut « MC », ou Cmd+K → « Kanban Mission Control: open the board ».

## Vérifications d'usage

- la colonne **blocked** et la lane **review** sont distinctes (aucun pseudo-statut) ;
- une carte restée `running` au-delà du seuil (30 min par défaut, réglable) déclenche
  une alerte visuelle ;
- « À décider » classe sur les colonnes structurées (`block_kind`, lane,
  `scheduled_until`) — jamais sur le texte : un `block_kind` NULL tombe dans « Autre » ;
- erreurs de lecture : `ErrorState` explicite avec bouton Rafraîchir ; aucun résultat
  simulé.

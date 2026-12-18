import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const dePluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} braucht weitere Plugins`,
  prerequisitesBody: (name, profileHome) => `Wenn du ${name} für diesen Agenten (${profileHome}) einschaltest, werden auch die benötigten Plugins eingeschaltet:`,
  prerequisiteEnable: (key, requiredBy) => `${key} einschalten (benötigt von ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `${key} aus dem Hermes-Katalog bei ${pin} installieren und einschalten (benötigt von ${requiredBy})`,
  prerequisiteSource: source => `Quelle: ${source}`,
  prerequisiteAdds: adds => `Fügt hinzu: ${adds}`,
  prerequisitesOptional: ids => `Optional, bleibt aus: ${ids}`,
  prerequisitesConfirm: 'Alle einschalten',
  prerequisitesLeftOff: name => `${name} ist installiert, bleibt aber aus, bis du die benötigten Plugins bestätigst.`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `${name} trotzdem deinstallieren?` : `${name} trotzdem ausschalten?`),
  dependentsBody: (name, dependents) => `Benötigt von: ${dependents}. Diese Plugins bleiben aktiviert, funktionieren ohne ${name} aber möglicherweise nicht.`,
  dependentsDisableConfirm: 'Trotzdem ausschalten',
  dependentsRemoveConfirm: 'Trotzdem deinstallieren'
}

import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const enPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} needs other plugins`,
  prerequisitesBody: (name, profileHome) => `Turning on ${name} for this agent (${profileHome}) also turns on the plugins it requires:`,
  prerequisiteEnable: (key, requiredBy) => `Turn on ${key} (required by ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `Install ${key} from the Hermes catalog at ${pin} and turn it on (required by ${requiredBy})`,
  prerequisiteSource: source => `Source: ${source}`,
  prerequisiteAdds: adds => `Adds: ${adds}`,
  prerequisitesOptional: ids => `Optional, left off: ${ids}`,
  prerequisitesConfirm: 'Turn on all',
  prerequisitesLeftOff: name => `${name} is installed but stays off until you approve the plugins it requires.`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `Uninstall ${name} anyway?` : `Turn off ${name} anyway?`),
  dependentsBody: (name, dependents) => `Required by: ${dependents}. These plugins will stay enabled but may not work without ${name}.`,
  dependentsDisableConfirm: 'Turn off anyway',
  dependentsRemoveConfirm: 'Uninstall anyway'
}

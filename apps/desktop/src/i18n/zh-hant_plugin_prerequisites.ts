import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const zhHantPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} 需要其他外掛`,
  prerequisitesBody: (name, profileHome) => `在此智慧體（${profileHome}）中啟用 ${name} 時，也會啟用它需要的外掛：`,
  prerequisiteEnable: (key, requiredBy) => `啟用 ${key}（${requiredBy} 需要）`,
  prerequisiteInstall: (key, pin, requiredBy) => `從 Hermes 目錄依 ${pin} 安裝 ${key} 並啟用（${requiredBy} 需要）`,
  prerequisiteSource: source => `來源：${source}`,
  prerequisiteAdds: adds => `新增：${adds}`,
  prerequisitesOptional: ids => `選用，保持關閉：${ids}`,
  prerequisitesConfirm: '全部啟用',
  prerequisitesLeftOff: name => `${name} 已安裝，但在你核准它需要的外掛之前保持關閉。`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `仍要解除安裝 ${name}？` : `仍要關閉 ${name}？`),
  dependentsBody: (name, dependents) => `依賴它的外掛：${dependents}。這些外掛將保持啟用，但沒有 ${name} 可能無法正常運作。`,
  dependentsDisableConfirm: '仍要關閉',
  dependentsRemoveConfirm: '仍要解除安裝'
}

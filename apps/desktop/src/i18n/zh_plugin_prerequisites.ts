import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const zhPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} 需要其他插件`,
  prerequisitesBody: (name, profileHome) => `在此智能体（${profileHome}）中启用 ${name} 时，也会启用它需要的插件：`,
  prerequisiteEnable: (key, requiredBy) => `启用 ${key}（${requiredBy} 需要）`,
  prerequisiteInstall: (key, pin, requiredBy) => `从 Hermes 目录按 ${pin} 安装 ${key} 并启用（${requiredBy} 需要）`,
  prerequisiteSource: source => `来源：${source}`,
  prerequisiteAdds: adds => `新增：${adds}`,
  prerequisitesOptional: ids => `可选，保持关闭：${ids}`,
  prerequisitesConfirm: '全部启用',
  prerequisitesLeftOff: name => `${name} 已安装，但在你批准它需要的插件之前保持关闭。`,
  dependentsTitle: name => `其他插件需要 ${name}`,
  dependentsBody: (name, dependents) => `${dependents} 需要 ${name}。继续操作后，它们将在没有它的情况下运行。`,
  dependentsDisableConfirm: '仍然关闭',
  dependentsRemoveConfirm: '仍然卸载'
}

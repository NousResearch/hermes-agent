// The project instructions dialog's copy (zh), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const zhProjectInstructions: ProjectInstructionsTranslations = {
  menu: '项目指令…',
  title: '项目指令',
  description: '此项目中新对话按文件夹加载的规则。保存仅对新对话生效；已打开的对话保留开始时的指令。',
  loading: '正在读取指令…',
  loadFailed: '无法读取项目指令',
  conflict: '这些文件夹加载的规则不同。新对话遵循其开始所在的文件夹。',
  primary: '新对话从这里开始',
  missingFolder: '找不到文件夹',
  noRules: '没有指令文件。在这里开始的新对话没有项目规则。',
  status: {
    loaded: '已加载',
    truncated: '已加载，已截断到大小上限',
    flagged: '已加载，安全扫描已标记',
    shadowed: '未加载：优先级更高的文件生效',
    blocked: '未加载：被安全扫描拦截',
    empty: '未加载：文件为空',
    unreadable: '未加载：无法读取',
    skipped: '未加载：位于项目之外',
    suppressed: '未加载：Hermes 安装文件夹'
  },
  tokens: count => `约 ${count.toLocaleString()} 个 token`,
  fileLabel: name => `此文件夹的 ${name}`,
  editHint: '此处的 .hermes.md 优先于 AGENTS.md、CLAUDE.md 和 .cursorrules。',
  editPlaceholder: '此文件夹中每个新对话都应遵循的规则…',
  notCreated: '尚未创建。保存后会创建。',
  saved: '已保存。此文件夹中的新对话将使用它。',
  saveFailed: '无法保存项目指令',
  stale: '打开后此文件已在磁盘上被修改，因此你的编辑没有保存。请重新加载以查看当前文件。',
  reload: '重新加载',
  linked: '此文件是链接。请改为编辑它指向的文件。',
  managed: '此智能体的项目指令由管理方控制，无法在此查看或编辑。'
}

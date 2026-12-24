import type { ProjectCommandsCopy } from './types_project_commands'

export const zhProjectCommands: ProjectCommandsCopy = {
  menu: '项目命令',
  heading: project => `项目命令 · ${project}`,
  review: '检查项目命令…',
  reviewChanged: '命令已更改，请检查…',
  reviewTitle: '检查项目命令',
  reviewIntro: file =>
    `这些命令来自 ${file}。只有在你选择时，才会在此设备的新终端标签页中运行。`,
  reviewChangedIntro: file =>
    `自你上次信任以来，${file} 已更改。信任此版本前，请检查每条命令。`,
  trust: '信任这些命令',
  folder: '文件夹',
  environment: '环境变量',
  platforms: '平台',
  allPlatforms: '全部',
  none: '无',
  neverRun: '尚未在此 worktree 中运行',
  lastPassed: when => `上次运行成功 · ${when}`,
  lastFailed: (code, when) => `上次运行失败（退出码 ${code}） · ${when}`,
  skipped: count => `已忽略 ${count} 个不符合规则的条目`,
  invalid: '命令文件不是包含 "commands" 列表的有效 JSON。',
  tooLarge: '命令文件太大，无法读取。',
  missing: label => `“${label}”已不在项目的命令文件中。`,
  exited: (label, code) => `${label} 已退出，退出码 ${code}。可从终端菜单再次运行。`
}

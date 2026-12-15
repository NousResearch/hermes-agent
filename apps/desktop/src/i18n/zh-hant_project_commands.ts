import type { ProjectCommandsCopy } from './types_project_commands'

export const zhHantProjectCommands: ProjectCommandsCopy = {
  menu: '專案命令',
  heading: project => `專案命令 · ${project}`,
  review: '檢查專案命令…',
  reviewChanged: '命令已變更，請檢查…',
  reviewTitle: '檢查專案命令',
  reviewIntro: file =>
    `這些命令來自 ${file}。只有在你選擇時，才會在此裝置的新終端機分頁中執行。`,
  reviewChangedIntro: file =>
    `自你上次信任以來，${file} 已變更。信任此版本前，請檢查每個命令。`,
  trust: '信任這些命令',
  folder: '資料夾',
  environment: '環境變數',
  platforms: '平台',
  allPlatforms: '全部',
  none: '無',
  neverRun: '尚未在此 worktree 中執行',
  lastPassed: when => `上次執行成功 · ${when}`,
  lastFailed: (code, when) => `上次執行失敗（結束代碼 ${code}） · ${when}`,
  skipped: count => `已忽略 ${count} 個不符合規則的項目`,
  invalid: '命令檔不是包含 "commands" 清單的有效 JSON。',
  tooLarge: '命令檔太大，無法讀取。',
  missing: label => `「${label}」已不在專案的命令檔中。`,
  exited: (label, code) => `${label} 已結束，結束代碼 ${code}。可從終端機選單再次執行。`
}

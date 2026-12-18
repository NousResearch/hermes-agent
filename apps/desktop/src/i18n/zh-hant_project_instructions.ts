// The project instructions dialog's copy (zh-hant), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const zhHantProjectInstructions: ProjectInstructionsTranslations = {
  menu: '專案指示…',
  title: '專案指示',
  description: '此專案中新對話依資料夾載入的規則。儲存只對新對話生效；已開啟的對話保留開始時的指示。',
  loading: '正在讀取指示…',
  loadFailed: '無法讀取專案指示',
  conflict: '這些資料夾載入的規則不同。新對話會遵循其開始所在的資料夾。',
  primary: '新對話從這裡開始',
  missingFolder: '找不到資料夾',
  noRules: '沒有指示檔案。在這裡開始的新對話沒有專案規則。',
  status: {
    loaded: '已載入',
    truncated: '已載入，已截斷至大小上限',
    flagged: '已載入，安全掃描已標記',
    shadowed: '未載入：優先順序較高的檔案生效',
    blocked: '未載入：遭安全掃描封鎖',
    empty: '未載入：檔案為空',
    unreadable: '未載入：無法讀取',
    skipped: '未載入：位於專案之外',
    suppressed: '未載入：Hermes 安裝資料夾'
  },
  tokens: count => `約 ${count.toLocaleString()} 個 token`,
  fileLabel: name => `此資料夾的 ${name}`,
  editHint: '此處的 .hermes.md 優先於 AGENTS.md、CLAUDE.md 和 .cursorrules。',
  editPlaceholder: '此資料夾中每個新對話都應遵循的規則…',
  notCreated: '尚未建立。儲存後會建立。',
  saved: '已儲存。此資料夾中的新對話會使用它。',
  saveFailed: '無法儲存專案指示',
  stale: '開啟後此檔案已在磁碟上被修改，因此你的編輯未儲存。請重新載入以查看目前的檔案。',
  reload: '重新載入',
  linked: '此檔案是連結。請改為編輯它指向的檔案。',
  managed: '此代理的專案指示由管理方控制，無法在此檢視或編輯。'
}

import type { MemoryLayersTranslations } from './types_memory_layers'

export const zhHantMemoryLayers: MemoryLayersTranslations = {
  activeProvider: '目前的記憶提供者',
  selectedProvider: '已選的記憶提供者',
  selectedDesc: current => `尚未生效：在儲存此選擇之前，工作階段仍使用 ${current}。`,
  builtinMemory: '僅內建記憶',
  noProvider: '無 — 僅內建記憶',
  noProviderDesc: 'Hermes 只使用下方的內建層。如需新增，請在 設定 › 記憶與脈絡 中選擇外部提供者。',
  providerDesc: name => `${name} 會在內建層之外，為每個工作階段加入自己的回憶。`,
  providerNotReadyDesc: name => `${name} 是已儲存的提供者，但在就緒之前不會加入回憶。內建層在任何情況下都可運作。`,
  providerUnknownDesc: name => `${name} 是已儲存的提供者；Hermes 無法讀取它是否就緒。`,
  statusUnavailable: '記憶狀態無法取得',
  statusUnavailableDesc: '無法讀取目前的記憶提供者及其是否就緒。',
  retry: '重試',
  status: {
    ready: '就緒',
    needs_config: '需要設定',
    unavailable: '無法使用',
    missing: '未安裝'
  },
  builtinLayer: '內建層',
  onByDefault: '預設開啟',
  on: '開啟',
  off: '關閉',
  onlyFile: file => `僅 ${file}`,
  builtinDesc:
    'MEMORY.md 和 USER.md 是 Hermes 自己的記憶，獨立於任何外部提供者。兩者預設都會載入工作階段；可在 設定 › 記憶與脈絡 中以記憶和使用者檔案開關分別關閉。提供者是對這一層的補充，絕不會取代它。',
  reviewChat: {
    title: '回顧此對話',
    action: '回顧此對話',
    running: '回顧中…',
    untitled: '未命名對話',
    noChatDesc: '請先開啟一個對話。回顧只讀取一個對話，不會根據其他對話重建記憶。',
    scopeDesc: title => `使用已設定的回顧模型，只讀取「${title}」。不讀取其他對話。`,
    lastReview: '上次回顧',
    readMessages: count => `已讀取此對話的 ${count} 則訊息`,
    pendingDesc: '正在背景執行。完成前不會儲存任何內容。',
    notStartedDesc: '回顧未啟動。',
    failedDesc: error => `失敗：${error}。未做任何變更。`,
    unknownError: '回顧模型傳回了錯誤',
    stoppedDesc: '因新一輪對話開始而停止。沒有進一步變更。',
    unchangedDesc: '已完成：此對話中沒有值得儲存的內容。記憶未變。',
    savedDesc: count => `已儲存 ${count} 項變更。新對話會載入它們；已開啟的對話保留開始時的記憶。`,
    stagedDesc: count => `${count} 項變更等待你的核准（/memory pending 或 /skills pending）。核准前不會生效。`,
    state: {
      pending: '執行中',
      not_started: '未啟動',
      failed: '失敗',
      stopped: '已停止',
      unchanged: '無變更',
      saved: '已儲存',
      staged: '待核准'
    }
  }
}

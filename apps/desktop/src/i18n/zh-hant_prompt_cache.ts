import type { PromptCacheCopy } from './types_prompt_cache'

export const zhHantPromptCache: PromptCacheCopy = {
  live: '快取有效',
  cold: '快取失效',
  liveTitle: until => `提示快取有效至 ${until} — 下一則訊息會重用它，更便宜也更快開始`,
  coldTitle: '提示快取已失效 — 下一則訊息會以全價重新處理完整提示',
  toggle: '提示快取',
  missHeading: '最近一次快取未命中',
  missNone: '此對話尚無快取未命中。',
  missUnreported: '此供應商不回報快取讀取，因此無法看到未命中。',
  missCounts: (expected, surprises) => `預期重建 ${expected} 次 · 意外未命中 ${surprises} 次`,
  missRecached: tokens => `意外未命中重新快取了約 ${tokens} 個權杖`,
  missScope: '僅限此對話：不計入子代理與保活請求。',
  missCause: {
    compaction: '上下文壓縮',
    route_change: '切換了模型或路由',
    new_session: '新工作階段',
    tools_changed: '工具清單已變更',
    system_changed: '系統提示已變更',
    history_changed: '較早的訊息已變更',
    effort_changed: '推理強度已變更',
    thinking_changed: '思考模式已變更',
    expired: '快取已過期',
    provider: '被供應商捨棄'
  },
  missConfidence: {
    expected: '預期內',
    likely: '很可能',
    possible: '可能',
    unknown: '原因未知'
  }
}

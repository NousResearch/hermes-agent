import type { PromptCacheCopy } from "./types_prompt_cache";

export const zhHantPromptCache: PromptCacheCopy = {
  live: "快取有效",
  cold: "快取失效",
  liveTitle: (until) =>
    `提示快取有效至 ${until} — 下一則訊息會重用它，更便宜也更快開始`,
  coldTitle: "提示快取已失效 — 下一則訊息會以全價重新處理完整提示",
  toggle: "提示快取",
  unknown: "快取",
  unknownTitle: "此路由未說明提示快取的有效時長 — 開啟以查看最近一次未命中",
  retentionUnknown: (retention, readTokens) =>
    `已回報保留時間 ${retention}；到期時間未知${readTokens == null ? " · 未回報快取讀取" : ` · 最近一次快取讀取：${readTokens.toLocaleString()} 個權杖`}`,
  retentionKnown: (retention, readTokens) =>
    `已回報保留時間 ${retention}${readTokens == null ? " · 未回報快取讀取" : ` · 最近一次快取讀取：${readTokens.toLocaleString()} 個權杖`}`,
  missHeading: "最近一次快取未命中",
  missNone: "此對話尚無快取未命中。",
  missReplyUnreported: "最近一次回覆未回報快取讀取。",
  missUnreported: "此供應商不回報快取讀取，因此無法看到未命中。",
  missCounts: (expected, surprises) =>
    `預期重建 ${expected} 次 · 意外未命中 ${surprises} 次`,
  missLastTokens: (read, written) =>
    `讀取 ${read} · 寫入 ${written} 個權杖（供應商回報）`,
  missWriteUnknown: "未回報",
  missWritten: (tokens) => `意外未命中寫入了 ${tokens} 個權杖（供應商回報）`,
  missRecached: (tokens) => `約 ${tokens} 個權杖未從快取讀取（Hermes 估計）`,
  scopeMain: "範圍：此對話。不計入保活請求。",
  scopeChild: "範圍：此子代理。不計入保活請求。",
  missChildren: (expected, surprises) =>
    `子代理：預期 ${expected} 次 · 意外 ${surprises} 次`,
  missCause: {
    compaction: "上下文壓縮",
    route_change: "切換了模型或路由",
    new_session: "新工作階段",
    tools_changed: "工具清單已變更",
    system_changed: "系統提示已變更",
    history_changed: "較早的訊息已變更",
    effort_changed: "推理強度已變更",
    thinking_changed: "思考模式已變更",
    expired: "快取已過期",
    upstream_changed: "由另一個上游提供",
    scope_changed: "快取範圍已變更",
    unexplained: "未發現 Hermes 一側有任何變化",
  },
  missConfidence: {
    expected: "預期內",
    likely: "很可能",
    possible: "可能",
    unknown: "原因未知",
  },
};

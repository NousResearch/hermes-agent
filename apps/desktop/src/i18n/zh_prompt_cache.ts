import type { PromptCacheCopy } from "./types_prompt_cache";

export const zhPromptCache: PromptCacheCopy = {
  live: "缓存有效",
  cold: "缓存失效",
  liveTitle: (until) =>
    `提示缓存有效至 ${until} — 下一条消息会复用它，更便宜也更快开始`,
  coldTitle: "提示缓存已失效 — 下一条消息会按全价重新处理完整提示",
  toggle: "提示缓存",
  unknown: "缓存",
  unknownTitle: "此路由未说明提示缓存的有效时长 — 打开查看最近一次未命中",
  retentionUnknown: (retention, readTokens) =>
    `已报告保留时长 ${retention}；过期时间未知${readTokens == null ? " · 未报告缓存读取" : ` · 最近一次缓存读取：${readTokens.toLocaleString()} 个令牌`}`,
  retentionKnown: (retention, readTokens) =>
    `已报告保留时长 ${retention}${readTokens == null ? " · 未报告缓存读取" : ` · 最近一次缓存读取：${readTokens.toLocaleString()} 个令牌`}`,
  missHeading: "最近一次缓存未命中",
  missNone: "此对话尚无缓存未命中。",
  missReplyUnreported: "最近一次回复未报告缓存读取。",
  missUnreported: "此提供商不报告缓存读取，因此无法看到未命中。",
  missCounts: (expected, surprises) =>
    `预期重建 ${expected} 次 · 意外未命中 ${surprises} 次`,
  missLastTokens: (read, written) =>
    `读取 ${read} · 写入 ${written} 个令牌（提供商报告）`,
  missWriteUnknown: "未报告",
  missWritten: (tokens) => `意外未命中写入了 ${tokens} 个令牌（提供商报告）`,
  missRecached: (tokens) => `约 ${tokens} 个令牌未从缓存读取（Hermes 估计）`,
  scopeMain: "范围：此对话。不计入保活请求。",
  scopeChild: "范围：此子代理。不计入保活请求。",
  missChildren: (expected, surprises) =>
    `子代理：预期 ${expected} 次 · 意外 ${surprises} 次`,
  missCause: {
    compaction: "上下文压缩",
    route_change: "切换了模型或路由",
    new_session: "新会话",
    tools_changed: "工具列表已变更",
    system_changed: "系统提示词已变更",
    history_changed: "较早的消息已变更",
    effort_changed: "推理强度已变更",
    thinking_changed: "思考模式已变更",
    expired: "缓存已过期",
    upstream_changed: "由另一个上游提供",
    scope_changed: "缓存范围已更改",
    unexplained: "未发现 Hermes 一侧有任何变化",
  },
  missConfidence: {
    expected: "预期内",
    likely: "很可能",
    possible: "可能",
    unknown: "原因未知",
  },
};

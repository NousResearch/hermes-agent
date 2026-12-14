import type { PromptCacheCopy } from './types_prompt_cache'

export const zhPromptCache: PromptCacheCopy = {
  live: '缓存有效',
  cold: '缓存失效',
  liveTitle: until => `提示缓存有效至 ${until} — 下一条消息会复用它，更便宜也更快开始`,
  coldTitle: '提示缓存已失效 — 下一条消息会按全价重新处理完整提示',
  toggle: '提示缓存',
  missHeading: '最近一次缓存未命中',
  missNone: '此对话尚无缓存未命中。',
  missUnreported: '此提供商不报告缓存读取，因此无法看到未命中。',
  missCounts: (expected, surprises) => `预期重建 ${expected} 次 · 意外未命中 ${surprises} 次`,
  missRecached: tokens => `意外未命中重新缓存了约 ${tokens} 个令牌`,
  missScope: '仅限此对话：不计入子代理和保活请求。',
  missCause: {
    compaction: '上下文压缩',
    route_change: '切换了模型或路由',
    new_session: '新会话',
    tools_changed: '工具列表已变更',
    system_changed: '系统提示词已变更',
    history_changed: '较早的消息已变更',
    effort_changed: '推理强度已变更',
    thinking_changed: '思考模式已变更',
    expired: '缓存已过期',
    provider: '被提供商丢弃'
  },
  missConfidence: {
    expected: '预期内',
    likely: '很可能',
    possible: '可能',
    unknown: '原因未知'
  }
}

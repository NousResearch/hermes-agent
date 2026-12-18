import type { MemoryLayersTranslations } from './types_memory_layers'

export const zhMemoryLayers: MemoryLayersTranslations = {
  activeProvider: '当前记忆提供方',
  selectedProvider: '已选记忆提供方',
  selectedDesc: current => `尚未生效：在保存此选择之前，会话仍使用 ${current}。`,
  builtinMemory: '仅内置记忆',
  noProvider: '无 — 仅内置记忆',
  noProviderDesc: 'Hermes 仅使用下方的内置层。如需添加，请在 设置 › 记忆与上下文 中选择外部提供方。',
  providerDesc: name => `${name} 会在内置层之外，为每个会话添加自己的回忆。`,
  providerNotReadyDesc: name => `${name} 是已保存的提供方，但在就绪之前不会添加回忆。内置层在任何情况下都可用。`,
  providerUnknownDesc: name => `${name} 是已保存的提供方；Hermes 无法读取它是否就绪。`,
  statusUnavailable: '记忆状态不可用',
  statusUnavailableDesc: '无法读取当前记忆提供方及其是否就绪。',
  retry: '重试',
  status: {
    ready: '就绪',
    needs_config: '需要设置',
    unavailable: '不可用',
    missing: '未安装'
  },
  builtinLayer: '内置层',
  onByDefault: '默认开启',
  on: '开启',
  off: '关闭',
  onlyFile: file => `仅 ${file}`,
  builtinDesc:
    'MEMORY.md 和 USER.md 是 Hermes 自己的记忆，独立于任何外部提供方。两者默认都会载入会话；可在 设置 › 记忆与上下文 中用记忆和用户档案开关分别关闭。提供方是对这一层的补充，绝不会取代它。',
  reviewChat: {
    title: '复盘此对话',
    action: '复盘此对话',
    running: '复盘中…',
    untitled: '未命名对话',
    noChatDesc: '请先打开一个对话。复盘只读取一个对话，不会根据其他对话重建记忆。',
    scopeDesc: title => `使用已配置的复盘模型，只读取“${title}”。不读取其他对话。`,
    lastReview: '上次复盘',
    readMessages: count => `已读取此对话的 ${count} 条消息`,
    pendingDesc: '正在后台运行。完成前不会保存任何内容。',
    notStartedDesc: '复盘未启动。',
    failedDesc: error => `失败：${error}。未做任何更改。`,
    unknownError: '复盘模型返回了错误',
    stoppedDesc: '因新一轮对话开始而停止。没有进一步更改。',
    unchangedDesc: '已完成：此对话中没有值得保存的内容。记忆未变。',
    savedDesc: count => `已保存 ${count} 项更改。新对话会加载它们；已打开的对话保留开始时的记忆。`,
    stagedDesc: count => `${count} 项更改等待你的批准（/memory pending 或 /skills pending）。批准前不会生效。`,
    state: {
      pending: '运行中',
      not_started: '未启动',
      failed: '失败',
      stopped: '已停止',
      unchanged: '无更改',
      saved: '已保存',
      staged: '待批准'
    }
  }
}

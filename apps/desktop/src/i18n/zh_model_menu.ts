export const zhModelMenu = {
  pickDeferred: (model: string) => `${model} 将从你的下一条消息开始生效`,
  search: '搜索模型',
  noModels: '未找到模型',
  editModels: '编辑模型…',
  followDefault: '使用设置中的默认模型',
  refreshModels: '刷新模型',
  refreshModelsUpdated: '模型列表已更新。',
  refreshModelsUnchanged: '模型列表没有变化。',
  refreshModelsFailed: '无法刷新模型列表。',
  refreshModelsUnreachable: (names: string) => `无法连接：${names}`,
  refreshModelsFallback: (names: string) => `无法获取最新列表：${names}`,
  catalogStatus: {
    fallback: '未能获取最新模型列表。部分内置模型可能不可用。',
    pending: '正在检查可用模型，列表可能会变化。'
  },
  favorites: '收藏',
  addFavorite: '添加到收藏',
  removeFavorite: '从收藏中移除',
  favoriteShortcut: '⇧ 单击',
  fast: '快速',
  free: '免费',
  cacheRead: '缓存读取',
  priceTitle: (input: string, output: string, cache: string) =>
    `输入 ${input}/Mtok · 输出 ${output}/Mtok` + (cache ? ` · 缓存读取 ${cache}/Mtok` : ''),
  localSetup: {
    title: '本地运行 · 免费、私密',
    text: (model: string, size: string) => `${model} 适合这台电脑 · 下载 ${size}`,
    action: '设置'
  },
  limited: '已限额',
  limitedUntil: (time: string) => `限额至 ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} 已达到用量上限，将于 ${time} 重置；现在就可以先选好之后要用的模型。`
      : `${provider} 已达到用量上限；现在就可以先选好重置后要用的模型。`,
  modelResets: (time: string) => `${time} 恢复`,
  modelLimitedTip: (time: string) => `该模型已达到自身上限，将于 ${time} 恢复。这里的其他模型仍可使用。`,
  allowanceUsed: (percent: string) => `${percent}% 已用`,
  allowanceRemaining: (percent: string) => `${percent}% 剩余`,
  modelShares: '各模型用量占比',
  usageUnavailable: '暂时无法获取用量',
  usageLastKnown: (percent: number, ago: string) => `剩余 ${percent}%（${ago}的数据）`,
  usageLeft: (percent: number, time: null | string) => (time ? `剩余 ${percent}% · ${time} 重置` : `剩余 ${percent}%`),
  poolAccounts: (count: number) => `${count} 个账户`,
  poolLimited: (limited: number, total: number) => `${limited}/${total} 个账户已限额`,
  poolAccount: (number: number) => `账户 ${number}`,
  poolUnknown: '用量暂不可用',
  sessionExpired: '会话已过期',
  sessionExpiredDetail: '你的会话已过期。请重新连接以继续。',
  signInExpired: (provider: string) => (provider ? `${provider} 登录已过期` : '登录已过期'),
  poolUnavailable: '请重新登录',
  usageTip: (provider: string) => `${provider} 即将达到用量上限。`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}：剩余 ${percent}%，${time} 重置` : `${label}：剩余 ${percent}%`
}

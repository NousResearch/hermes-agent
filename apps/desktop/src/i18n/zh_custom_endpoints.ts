import type { CustomEndpointsTranslations } from './types_custom_endpoints'

// Settings > Providers > Custom endpoints (zh), used by zh.ts as `settings.customEndpoints`.
export const zhCustomEndpoints: Partial<CustomEndpointsTranslations> = {
  active: '已启用',
  apiKeySet: '已设置 API 密钥',
  use: '使用',
  editTitle: '编辑端点',
  addTitle: '添加端点',
  fields: {
    name: '名称',
    providerId: '提供商 ID',
    endpointUrl: '端点 URL',
    defaultModel: '默认模型',
    context: '上下文',
    apiKey: 'API 密钥',
    apiKeyNewPlaceholder: '留空以保留当前密钥',
    apiKeyPlaceholder: '可选',
    useNewChats: '用于新对话',
    discoverModels: '发现模型'
  },
  test: '测试',
  save: '保存',
  newEndpoint: '新建端点',
  apiMode: 'API 模式',
  autoDetect: '自动检测',
  couldNotLoad: '无法加载自定义端点',
  endpointSaved: '自定义端点已保存。',
  saveFailed: '保存失败',
  endpointReachable: '端点可连接。',
  endpointReachableTransport: transport => `端点可连接（${transport} 路由已响应）。`,
  endpointReachableModels: (reachable, count) => `${reachable} 找到 ${count} 个模型。`,
  endpointValidationFailed: '端点验证失败。',
  validationFailed: '验证失败',
  activationFailed: '启用失败',
  deleteConfirm: name => `删除 ${name}？`,
  deleteFailed: '删除失败',
  title: '自定义端点',
  deleteEndpoint: '删除端点',
  emptyDescription: '每个智能体都有自己的自定义端点。在下方添加兼容 OpenAI 的端点。',
  emptyTitle: '暂无自定义端点',
  namePlaceholder: '我的代理',
  contextPlaceholder: '自动'
}

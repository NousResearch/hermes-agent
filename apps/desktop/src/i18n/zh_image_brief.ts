import type { ImageBriefCopy } from './types_image_brief'

export const zhImageBrief: ImageBriefCopy = {
  menuItem: '图像简报…',
  title: '图像简报',
  description: '下一张图像的草稿要求。这里不会生成任何内容：准备好后在聊天中请求生成图像。',
  shapeLabel: '形状',
  shapeNames: { landscape: '横向', square: '方形', portrait: '纵向' },
  shapeUnset: '未设置',
  textLabel: '需原样保留的文字',
  textPlaceholder: '例如：夏季大促',
  textHint: '仅保存在此草稿中：如果图像需要，请在聊天中说明。',
  referenceLabel: '参考图像',
  referencePlaceholder: '路径或 URL',
  optional: '（可选）',
  starterLabel: '起始模板',
  starterNone: '无',
  starterNames: {
    poster: '海报',
    'social-post': '社交帖子',
    infographic: '信息图',
    'product-shot': '产品图',
    banner: '横幅'
  },
  backendLabel: '当前图像后端',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: '未配置图像后端',
  backendShapes: shapes => `支持：${shapes}`,
  providerSize: '服务商尺寸',
  converted: (intent, shape, size) => `此后端无法生成“${intent}”图像：将改用 ${shape}（${size}）。`,
  statusDraft: '草稿，未确认',
  statusConfirmed: '已针对此后端确认',
  statusNeedsReconfirm: '确认后后端已更改',
  statusEdited: '确认后已编辑：生成下一张图像前请重新确认',
  changedTarget: (pinned, active) =>
    `已确认目标：${pinned}。当前后端为 ${active}。在你确认新目标或清除简报之前，图像生成将暂停。`,
  unsavedHint: '确认前请先保存修改。',
  save: '保存草稿',
  confirm: '确认目标',
  confirmChanged: '确认新目标',
  clear: '清除简报',
  working: '处理中…',
  loadFailed: '无法从此后端加载图像简报。',
  draftOnly:
    '文字、参考图像和起始模板只是草稿备注：不会发送给模型或图像后端。确认只会锁定下方的后端、形状和尺寸。',
  resolved: (shape, size) => `将生成：${shape}（${size}）`,
  resolvedUnset: (shape, size) => `未设置形状：将生成 ${shape}（${size}）`,
  resolvedDefault: '将使用后端默认的形状和尺寸生成',
  staleWarning:
    '在你的确认送达之前，简报或图像后端已更改。未确认任何内容：请检查更新后的信息，然后重新确认。',
  unreadable: '已保存的图像简报已损坏，无法读取。清除后即可重新开始。',
  clearConfirm: '清除已保存的图像简报？此操作无法撤销。',
  clearUnreadableConfirm: '清除已损坏的图像简报？其内容无法恢复，此操作无法撤销。'
}

import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const zhPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: '发布',
  tip: '以选定的访问范围发布此应用',
  title: '发布此应用',
  description: '选择谁可以打开它。只能选择已安装托管方能强制执行的访问范围；否则它仍是这台电脑上的私有预览。',
  loading: '正在检查已安装的发布托管方…',
  loadFailed: r => `无法检查发布状态：${r}`,
  noHost: '未安装发布托管方，因此不会有任何内容离开这台电脑。它仍是这里的私有预览。',
  audienceLegend: '谁可以打开',
  audiences: { only_me: '仅我自己', named_people: '指定的人', organization: '我的组织', public: '任何拥有链接的人' },
  enforcedBy: h => `由 ${h} 强制执行`,
  notEnforced: '没有已安装的托管方能强制执行此范围',
  hostLegend: '托管方',
  viewersLabel: '可以打开的人',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `将从 ${d} 上传 ${f} 个文件（${s}）到 ${h}。`,
  publish: '发布',
  releaseUpdate: '向同一链接发布更新',
  working: '处理中…',
  checkStatus: '检查状态',
  withdraw: '撤回',
  liveBadge: '已上线',
  draftBadge: '有草稿更改',
  withdrawnBadge: '已撤回',
  recordLine: (h, r, a) => `${h} · 修订 ${r} · ${a}`,
  viewersLine: v => `已共享给 ${v}`,
  draftNote: r => `发布后已编辑：链接仍提供修订 ${r}。`,
  withdrawnNote: '托管方已确认不再提供。你的文件未改变。',
  lastError: m => `上次尝试失败：${m}`
}

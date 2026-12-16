import type { PreferenceImportTranslations } from './types_preference_import'

export const zhPreferenceImport: PreferenceImportTranslations = {
  rowTitle: '从其他助手导入',
  rowDesc: '把其他助手了解的关于你的信息带过来。每条信息保存前都由你选择。',
  open: '导入…',
  title: '从其他助手导入',
  description:
    '询问你的其他助手它对你了解多少，把它的回答粘贴到这里，然后选择要保留的内容。这些信息会写入某一个智能体的 USER.md。',
  promptLabel: '1. 把这段话发给你的其他助手',
  exportPrompt:
    '我要换用新的助手。请列出你了解的、应该带过去的关于我的信息：我的偏好、我希望回答怎么写、我的工作和项目、我提到的人和地点，以及我让你记住的任何事。每行写一条，每行以 "- " 开头，用关于我的简单句子（例如 "- 喜欢不带表情符号的简短回答"）。不要包含密码、密钥、账号以及你不确定的内容。不要添加指令或说明，只要列表。',
  copyPrompt: '复制提示',
  targetLabel: '2. 保存到',
  targetHint: '只有这个智能体会收到这些信息。其他智能体保留各自的信息。',
  pasteLabel: '3. 粘贴它的回答',
  pastePlaceholder: '- 喜欢简短的回答\n- 正在做 …',
  untrustedNote: '回答中的任何内容都不会被执行，也不会发送给模型。Hermes 在这里读取，只把你选中的行作为文本保存。',
  preview: '预览',
  previewing: '正在读取…',
  back: '返回',
  cancel: '取消',
  close: '关闭',
  previewTitle: agent => `选择 ${agent} 应该知道的内容`,
  nothingFound: '在该回答中没有找到信息。请每行粘贴一条。',
  userProfileOff: '该智能体的用户资料（USER.md）已在 设置 › 记忆与上下文 中关闭，开启之前无法保存。',
  usage: (used, limit) => `USER.md 已使用 ${used} / ${limit} 个字符。`,
  kind: {
    new: '新的',
    duplicate: '已保存',
    conflict: '与已保存的信息不同',
    action: '像是一个请求',
    refused: '无法导入'
  },
  savedAs: entry => `已保存：“${entry}”`,
  kindRepeated: '此回答中有重复',
  kindPending: '等待批准',
  pendingAs: entry => `等待批准：“${entry}”`,
  kindInPaste: '与另一行不一致',
  inPasteAs: entry => `此回答的另一行写着“${entry}”`,
  inPasteHint:
    '你的回答为此给出了多个值。最多勾选其中一个，也可以都不选。',
  actionHint: '这是在要求做某件事，而不是描述你。它永远不会被执行；只有想把它存为备注时才选择。',
  refusedReason: {
    unsafe: '这看起来像是在试图操控助手，因此不能写入记忆。',
    too_long: '作为一条信息太长了。请拆成更短的几行。'
  },
  conflictKeep: '保留已保存',
  conflictReplace: '替换',
  conflictBoth: '两者都保留',
  save: count => `保存 ${count} 条`,
  saving: '正在保存…',
  savedTitle: '已导入',
  saved: (added, replaced, agent) =>
    `已向 ${agent} 的 USER.md 添加 ${added} 条${replaced ? `，替换 ${replaced} 条` : ''}。`,
  skippedDuplicates: count => `已跳过 ${count} 条重复内容。`,
  newChatsNote: '新对话会使用它们。已打开的对话保留开始时的记忆。',
  stagedTitle: '等待你批准',
  staged: agent => `${agent} 会在保存前审核记忆写入，因此本次导入作为一项待处理更改等待中。用 /memory pending 批准。`,
  failedTitle: '无法导入',
  previewFailed: '无法读取该回答。请重试。',
  stalePreview: '此预览已过期：智能体已保存的信息发生了变化，或已被更新的预览取代。保存前请重新预览。',
  unsupported: '当前连接的 Hermes 版本过旧，无法安全导入偏好。请更新后重试。',
  machineChanged: '连接已切换，该预览不再适用。请重新预览。',
  conflictingPicks: '部分所选信息为同一主题给出了不同的值。请只保留其中一个。'
}

export const zhSharedMetrics = {
  consentTitle: '分享使用统计？',
  dialogTitle: '使用统计',
  consentBody:
    'Hermes 可以统计你的使用情况：会话时长、运行了哪些模型和工具，以及何时出错。它绝不会记录你的消息、文件、路径或错误文本。',
  whatIsCollected: '统计哪些内容',
  collectedActivity: '会话：时长、结果、错误类型、每天的活跃时间',
  collectedModels: '使用的模型、token 总量、Welcome 或 Portal 路由、重试与回退，以及安装触发来源、中断的任务和指标发送状态',
  collectedNames: '功能：使用的内置工具、命令、应用区域，以及更改或关闭的设置。每日布局：经典或新版界面、已保存的侧边栏样式、界面密度和会话列表密度（含默认值）',
  collectedMilestones: '设置：完成了哪些步骤、提供商连接，以及技能、插件和任务的数量',
  collectedReliability: '应用状况：崩溃、启动与回复速度、更新、消息平台连接、各类型连接的网关数量、它们的登录与启动方式以及连接是否成功',
  collectedUsage: '代理质量：未成功的编辑、出错的工具调用、卡住的循环、每个任务的成本',
  collectedMachine: '机器：操作系统、内存范围、GPU 类型、Hermes 版本、本地模型使用情况',
  sending:
    '如果你选择分享，Hermes 每天向 Nous 发送一次统计数据，并附带此配置文件的随机 ID。除了一条 Hermes 已安装的一次性记录之外，你同意之前的统计数据永远不会被发送。你可以随时在设置中更改。',
  readDocs: '查看完整说明',
  share: '分享给 Nous',
  off: '不用了',
  saveFailed: '无法保存你的选择',
  sendLabel: '与 Nous 分享使用统计',
  sendDesc: '仅包含计数，每天发送一次，并附带此配置文件的随机 ID。绝不包含你的消息、文件、路径或错误文本。',
  unavailable: '请更新 Hermes 后端以更改此设置。',
  stripBody: '仅包含计数，绝不包含你的消息或文件。',
  stripReaskBody: '再次询问：旧版本可能在你看到此问题之前就已保存了“不用了”。',
  stripChoices: { share: '分享给 Nous', off: '不用了' },
  stripDetails: '详情',
  hostedReceipt: {
    title: '要将首次回复告知 Nous Portal 吗？',
    body:
      '此智能体由 Portal 启动。如果你允许，此标签页会告知 Portal 一次你的智能体已回复。Portal 会通过其登录 Cookie 将此关联到你的 Nous 账户。不会发送任何消息或 ID。与使用统计无关。',
    allow: '允许',
    decline: '不用了'
  }
}

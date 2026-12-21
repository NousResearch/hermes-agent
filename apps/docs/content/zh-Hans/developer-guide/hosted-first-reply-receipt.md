# 托管 Webapp 首次回复回执

此功能默认关闭。只有在构建 Webapp 时设置 `VITE_HOSTED_FIRST_REPLY_RECEIPT=1`，才会显示授权提示或发送回执。关闭时仍会从地址栏移除启动标记。

此回执不属于共享指标（shared metrics）。它有单独的授权，开启共享指标并不会授权它。托管智能体的 Webapp 可以在一次由 Portal 启动的会话中，告知 Portal 一次：该会话已收到第一个成功的回复。规则如下：

- **适用范围：** 仅限 Portal 打开的 `https://<单级标签>.agents.nousresearch.com`（生产）或 `https://<单级标签>.agents.staging-nousresearch.com`（预发布）浏览器标签页，且 URL 带有查询标记 `hermes_launch=1`。只有 Portal 的首次使用漏斗开启时，Portal 才会加这个标记。自托管或本地 Webapp、原生 Desktop 以及其他主机不会询问，也不会发送。
- **启动标记：** 启动时，Webapp 用 `history.replaceState` 从地址栏移除 `hermes_launch`，其他参数和应用路由保持不变。标签页在 `sessionStorage` 中只记录一个过期时间，最长 24 小时。如果浏览器开启了全球隐私控制（GPC）或请勿跟踪（`DNT: 1`），则不会进入待发送状态。
- **哪些回复计入：** 只计入从本标签页提交的轮次：其 admission id 必须由本标签页自己的 `prompt.submit` 返回。如果完成事件先于该回执到达，会先暂存，等回执到达后再判断。定时任务、消息平台、其他标签页以及没有 admission id 的轮次一律不计入。该轮还必须以 `complete` 状态结束并有非空回答：错误、停止和空回复不计入，加载历史记录也不计入。
- **授权：** 任何人都可以在 URL 中加上这个标记，所以标记本身不算授权。第一次计入的回复出现时，标签页会显示一条本地化提示，说明 Portal 会通过其登录 Cookie 把回执关联到用户的 Nous 账户，并提供 **允许** 和 **不用了** 两个选项（默认不发送）。只有选择 **允许** 才会发送。选择 **不用了** 或关闭提示都会撤销待发送状态：不发送任何内容，也不会再次询问。用户的选择不会保存在本标签页之外。
- **请求：** 向标签页所属环境的 Portal 发送一次 CORS 简单 `POST`：生产为 `https://portal.nousresearch.com/api/first-use/reply`，预发布为 `https://portal.staging-nousresearch.com/api/first-use/reply`。浏览器会附带本标签页的 `Origin`；请求体固定为 `text/plain` 字符串 `first_reply`。`credentials: 'include'` 会带上 Portal 自己的 Cookie，Portal 据此从 HttpOnly Cookie 识别账户。请求同时使用 `referrerPolicy: 'no-referrer'` 和 `redirect: 'error'`。请求体不包含消息内容，也不包含会话、账户或设备 ID。Portal 返回 `204`，只允许有效的托管来源，并返回精确的 `Access-Control-Allow-Origin` 和凭据许可。请求失败会被忽略。

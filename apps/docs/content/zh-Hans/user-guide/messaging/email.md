---
sidebar_position: 7
title: "电子邮件"
description: "通过 IMAP/SMTP 将 Hermes Agent 设置为电子邮件助手"
---

# 电子邮件设置

Hermes 可以使用标准 IMAP 和 SMTP 协议接收并回复电子邮件。向 Agent 的邮箱地址发送邮件，它会在同一线程中回复——无需特殊客户端或 bot API。支持 Gmail、Outlook、Yahoo、Fastmail，以及任何支持 IMAP/SMTP 的邮件服务商。

:::info[无外部依赖]
Email 适配器使用 Python 内置的 `imaplib`、`smtplib` 和 `email` 模块，无需额外安装软件包或外部服务。
:::

---

## 前提条件

- **为 Hermes Agent 准备一个专用邮箱账户**（不要使用个人邮箱）
- **在该邮箱账户上启用 IMAP**
- **如果使用 Gmail 或其他开启了双重验证的服务商，需要准备应用专用密码**

### Gmail 设置

1. 在 Google 账户上启用双重验证（2FA）
2. 前往 [应用专用密码](https://myaccount.google.com/apppasswords)
3. 创建一个新的应用专用密码（选择"邮件"或"其他"）
4. 复制这个 16 位密码——使用它代替常规密码

### Outlook / Microsoft 365

1. 前往 [安全设置](https://account.microsoft.com/security)
2. 如尚未启用，请开启双重验证
3. 在"其他安全选项"下创建应用专用密码
4. IMAP 主机：`outlook.office365.com`，SMTP 主机：`smtp.office365.com`

### 其他服务商

大多数邮件服务商支持 IMAP/SMTP。请查阅服务商文档，了解：
- IMAP 主机和端口（通常为端口 993，使用 SSL）
- SMTP 主机和端口（通常为端口 587，使用 STARTTLS）
- 是否需要应用专用密码

---

## 第一步：配置 Hermes

最简便的方式：

```bash
hermes gateway setup
```

从平台菜单中选择 **Email**。向导会提示输入邮箱地址、密码、IMAP/SMTP 主机以及允许的发件人。

### 手动配置

在 `~/.hermes/.env` 中添加：

```bash
# 必填
EMAIL_ADDRESS=hermes@gmail.com
EMAIL_PASSWORD=abcd efgh ijkl mnop    # 应用专用密码（非常规密码）
EMAIL_IMAP_HOST=imap.gmail.com
EMAIL_SMTP_HOST=smtp.gmail.com

# 安全设置（推荐）
EMAIL_ALLOWED_USERS=your@email.com,colleague@work.com
# 必填：接收服务器在最上层 Authentication-Results 中写入的精确 authserv-id（Gmail 为 mx.google.com）。
# 该服务器须先移除声称此 id 的入站头部，再写入自己的结果。
EMAIL_AUTHSERV_ID=mx.google.com

# 可选
EMAIL_IMAP_PORT=993                    # 默认：993（IMAP SSL）
EMAIL_SMTP_PORT=587                    # 默认：587（SMTP STARTTLS）
EMAIL_POLL_INTERVAL=15                 # 收件箱检查间隔（秒），默认：15
EMAIL_HOME_ADDRESS=your@email.com      # cron 任务的默认投递目标
```

---

## 第二步：启动 Gateway

```bash
hermes gateway              # 在前台运行
hermes gateway install      # 安装为用户服务
sudo hermes gateway install --system   # 仅 Linux：开机自启的系统服务
```

启动时，适配器会：
1. 测试 IMAP 和 SMTP 连接
2. 将收件箱中所有现有邮件标记为"已读"（仅处理新邮件）
3. 开始轮询新邮件

---

## 工作原理

### 接收邮件

适配器按可配置的间隔（默认：15 秒）轮询 IMAP 收件箱中的未读邮件。对于每封新邮件：

- **主题行**作为上下文包含在内（例如 `[Subject: Deploy to production]`）
- **回复邮件**（主题以 `Re:` 开头）跳过主题前缀——线程上下文已经建立
- **附件**会缓存到本地：
  - 图片（JPEG、PNG、GIF、WebP）→ 可供视觉工具使用
  - 文档（PDF、ZIP 等）→ 可供文件访问工具使用
- **纯 HTML 邮件**会剥离标签以提取纯文本
- **自发邮件**会被过滤，防止回复循环
- **自动化/无回复发件人**会被静默忽略——`noreply@`、`mailer-daemon@`、`bounce@`、`no-reply@`，以及包含 `Auto-Submitted`、`Precedence: bulk` 或 `List-Unsubscribe` 头部的邮件

### 发送回复

回复通过 SMTP 发送，并正确维护邮件线程：

- **In-Reply-To** 和 **References** 头部用于维持线程
- **主题行**保留并添加 `Re:` 前缀（不会出现 `Re: Re:` 重复）
- **Message-ID** 使用 Agent 的域名生成
- 回复以纯文本（UTF-8）发送

### 文件附件

Agent 可以在回复中发送文件附件。在响应中包含 `MEDIA:/path/to/file`，该文件将作为附件添加到发出的邮件中。

### 跳过附件

如需忽略所有传入附件（用于防范恶意软件或节省带宽），在 `config.yaml` 中添加：

```yaml
platforms:
  email:
    skip_attachments: true
```

启用后，附件和内嵌部分会在解码前被跳过，邮件正文文本仍正常处理。

---

## 访问控制

电子邮件访问遵循与所有其他 Hermes 平台相同的模式：

1. **设置了 `EMAIL_ALLOWED_USERS`** → 处理来自这些地址、全局允许名单或已配对地址的邮件
2. **未设置允许名单** → 默认忽略未知发件人
3. **`EMAIL_ALLOW_ALL_USERS=true`** → 接受任意发件人（请谨慎使用）
4. **`platforms.email.unauthorized_dm_behavior: pair`** → 向通过发件人认证的未知发件人发送配对码
5. **`platforms.email.unauthorized_dm_behavior: decline`** → 向通过发件人认证的未知发件人发送一次拒绝回复，24 小时内不重复发送

### 发件人认证

Hermes 在分发邮件、发送配对码或拒绝回复前验证 `From:` 域名。开放访问时也要验证。域名认证不能证明具体邮箱的所有权，请同时限制发件人允许名单。

**配置可信接收服务器。** 查看投递邮件最上方的 `Authentication-Results` 字段，向管理员确认第一个分号前的标识。若服务器写入 `mx.google.com`，设置 `EMAIL_AUTHSERV_ID=mx.google.com`。对于固定的多个节点，可在环境变量中使用逗号分隔，或在 `platforms.email.authserv_id` 下列出标识。配置列表会替代环境变量值。下面的例子包含两个接收节点。

```yaml
platforms:
  email:
    authserv_id:
      - mx1.example.net
      - mx2.example.net
```

标识按 ASCII 忽略大小写精确匹配。配置中用空格或制表符分隔标识和数字版本号（例如 `mx.example.org 1`）。收到的邮件头中，该分隔处可以使用多个空格、制表符或折行空白。字符串中的问号和花括号按字面匹配。请照抄接收方标识，保留 +、:、/ 等标点和原有双引号。例如 YAML 值 '"mx.example.net"' 只匹配带双引号的标识。双引号内的逗号和空格属于标识本身。每个配置项最多 1,024 个可打印 ASCII 字符。空条目、引号格式错误或未加引号的星号会使整组配置失效。没有有效标识时，需认证的邮件将被拒绝。节点经常变化时优先配置稳定的统一标识。每个接收节点都要先清除声称使用任一可信标识的外部认证字段，再写入自己的认证结果。

Hermes 默认只读取最上方的字段。DMARC 通过，或 SPF、DKIM 通过且域名对齐，才可通过认证。SPF 支持 `smtp.mail`、`mailfrom` 和 `return-path` 等信封身份属性。每条通过的 DKIM 签名优先使用 `header.d`。仅在该属性缺失时，才从接收方报告的 `header.i` 提取域名。此兼容规则不等同于 DMARC 通过。可见发件人不能提供 DKIM 身份。

### 按接收节点启用的可选策略

默认不启用。仅在自行管理接收服务器或确认过其实际行为时启用。每个选项都必须是 `authserv_id` 的子集，错误的选择会停用该项能力，不能通过这些选项新增可信接收节点。

```yaml
platforms:
  email:
    authserv_id: ["mx1.example.net", "mx2.example.net"]
    split_authserv_ids: ["mx1.example.net"]
    smtp_authserv_ids: ["mx2.example.net"]
```

- **分散认证结果**仅适用于会清除冒用所有可信标识的外来字段、并连续写入自身认证结果的接收方。Hermes 从最上方认证字段开始，最多读取同一节点连续写入的八条结果。遇到其他字段或不同节点即停止。一个字段通过而另一字段失败或报错时，无论顺序如何都拒绝认证。`none` 不代表失败。连续同源字段超过八条时拒绝。IMAP 先读取指定字段。只有这些字段可能构成连续的拆分结果时，才会再读取完整邮件头。若已看到其他字段隔开两条结果，或第二条来自不同接收节点，就可省去这次请求。若出现格式不完整或不支持的认证方法（如孤立的 `dkim` 或 `dkim2`），则不能依靠后续字段通过认证。任一次邮件头请求被拒或补取结果为空时，Hermes 会记录待重试的 UID，在恢复时限内重启后也会重试。每次读取上限为 64 KiB。第二次读取超限时不会下载正文，邮件保留未读，供人工检查。单独的有界缓存可避免重复读取超限邮件头，缓存条目被淘汰或服务重启后可能重新检查。
- **已认证提交**要求接收服务器核实并通过 `smtp.auth` 报告授权邮箱（RFC 8601 第 2.7.4 节）。仅允许一条通过的 AUTH 结果。授权邮箱按 Hermes 的 ASCII 大小写规则与 From 完整地址比较，同一子句中的信封身份也必须一致。仅在没有域名认证结论或结论全为 `none` 时使用。只要 SPF 结果重复，或出现不完整或不支持的 DMARC、DKIM 或 SPF 结果，无论字段顺序如何，都不会使用此回退方式。单独的信封地址、登录别名或同域关系均不足以放行。这与 Hermes 登录 SMTP 发信服务器的方式无关。

仅显式 YAML 区间条目会在启动时展开，例如 `authserv_id: [{range: "mx{02..10}.example.net"}]`。仅在接收方支持拆分结果时才在 `split_authserv_ids` 中使用相同条目。普通字符串不展开。端点最多六位，有前导零时宽度须相同。每组最多展开 1,024 个名称。

**编码字段。** 默认关闭 `platforms.email.allow_encoded_auth_results`。仅当服务器对整个字段编码且会清除外部明文和编码认证字段时，才可启用。建议填入需要解码的可信节点列表。YAML 布尔值 `true` 对所有可信节点启用。Hermes 只解码一次由 UTF-8 或 US-ASCII 标记的完整 RFC 2047 Q 或 B 编码词序列，要求结果是可打印 ASCII 字符，并继续核对接收方标识。不会解码明文中的局部片段。

如果接收方无法提供可用结论，请联系管理员配置可信认证字段。单独存在 DKIM 签名不足以通过。关闭认证将直接信任未验证的发件人地址，并影响回信和会话身份。

:::warning
**建议使用专用收件箱，并配置 `EMAIL_ALLOWED_USERS`。** 共享收件箱可能已有大量未读邮件，请谨慎开启配对或自动回复。
:::

---

## 故障排查

| 问题 | 解决方案 |
|---------|----------|
| 启动时出现 **"IMAP connection failed"** | 检查 `EMAIL_IMAP_HOST` 和 `EMAIL_IMAP_PORT`。确保账户已启用 IMAP。对于 Gmail，在设置 → 转发和 POP/IMAP 中启用。 |
| 启动时出现 **"SMTP connection failed"** | 检查 `EMAIL_SMTP_HOST` 和 `EMAIL_SMTP_PORT`。确认密码正确（Gmail 请使用应用专用密码）。 |
| **未收到邮件** | 检查 `EMAIL_ALLOWED_USERS` 是否包含发件人邮箱。若 gateway 日志出现 `authserv-id is not configured`，请将 `EMAIL_AUTHSERV_ID` 设为服务器写入的最上层 `Authentication-Results` 头中的精确 id。检查垃圾邮件文件夹——部分服务商会将自动回复标记为垃圾邮件。 |
| **"Authentication failed"** | 对于 Gmail，必须使用应用专用密码，而非常规密码。请先确保已启用双重验证。 |
| **重复回复** | 确保只有一个 gateway 实例在运行。检查 `hermes gateway status`。 |
| **响应缓慢** | 默认轮询间隔为 15 秒。设置 `EMAIL_POLL_INTERVAL=5` 可加快响应速度（但会增加 IMAP 连接次数）。 |
| **回复未归入线程** | 适配器使用 In-Reply-To 头部。部分邮件客户端（尤其是网页版）可能无法正确将自动回复归入线程。 |

---

## 安全

:::warning
**请使用专用邮箱账户。** 不要使用个人邮箱——Agent 会将密码存储在 `.env` 文件中，并通过 IMAP 拥有完整的收件箱访问权限。
:::

- 使用**应用专用密码**代替主密码（Gmail 开启双重验证后必须如此）
- 设置 `EMAIL_ALLOWED_USERS` 以限制可与 Agent 交互的用户
- 将 `EMAIL_AUTHSERV_ID` 设为接收 MTA 最上层 `Authentication-Results` 头的精确 id，并确认该 MTA 会移除伪造此 id 的入站头部
- 密码存储在 `~/.hermes/.env` 中——请保护此文件（`chmod 600`）
- IMAP 默认使用 SSL（端口 993），SMTP 默认使用 STARTTLS（端口 587）——连接已加密

---

## 环境变量参考

| 变量 | 是否必填 | 默认值 | 说明 |
|----------|----------|---------|-------------|
| `EMAIL_ADDRESS` | 是 | — | Agent 的邮箱地址 |
| `EMAIL_PASSWORD` | 是 | — | 邮箱密码或应用专用密码 |
| `EMAIL_IMAP_HOST` | 是 | — | IMAP 服务器主机（例如 `imap.gmail.com`） |
| `EMAIL_SMTP_HOST` | 是 | — | SMTP 服务器主机（例如 `smtp.gmail.com`） |
| `EMAIL_IMAP_PORT` | 否 | `993` | IMAP 服务器端口 |
| `EMAIL_SMTP_PORT` | 否 | `587` | SMTP 服务器端口 |
| `EMAIL_POLL_INTERVAL` | 否 | `15` | 收件箱检查间隔（秒） |
| `EMAIL_ALLOWED_USERS` | 否 | — | 允许的发件人地址，逗号分隔 |
| `EMAIL_AUTHSERV_ID` | 是（除非关闭发件人认证） | — | 最上层 `Authentication-Results` 的精确接收方标识，多个标识用逗号分隔；未设置时所有需要已认证 `From:` 的邮件都会被丢弃 |
| `EMAIL_HOME_ADDRESS` | 否 | — | cron 任务的默认投递目标 |
| `EMAIL_ALLOW_ALL_USERS` | 否 | `false` | 允许所有发件人（不推荐） |
| `EMAIL_IMAP_SECURITY` | 否 | `tls` | IMAP 连接安全方式：`tls`、`starttls` 或 `plain` |
| `EMAIL_SMTP_SECURITY` | 否 | 端口 465 为 `tls`，否则为 `starttls` | SMTP 连接安全方式：`tls`、`starttls` 或 `plain` |
| `EMAIL_IMAP_TLS_VERIFY` | 否 | `true` | 校验 IMAP 服务器证书；仅对本机回环桥接关闭 |
| `EMAIL_SMTP_TLS_VERIFY` | 否 | `true` | 校验 SMTP 服务器证书；仅对本机回环桥接关闭 |

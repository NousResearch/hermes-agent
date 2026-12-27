---
name: hermes-machine-migration
description: "Use when 迁移Hermes到另一台电脑: profile/项目/会话迁移+resume修复."
version: 1.1.0
author: "Jinxiang Wang / 王进祥"
license: MIT
metadata:
  hermes:
    tags: [hermes, migration, profile, export, import, cross-platform]
---

# 迁移 Hermes 到另一台电脑 (尤其跨 OS, 如 Windows→Ubuntu)

## 何时用
用户要把 Hermes (智能体状态 + 项目) 搬到另一台电脑, 尤其跨 OS (Windows↔Ubuntu/Linux/macOS); 或要裁剪/导出 profile 到别机; 或要安全测试 profile 导入(可沙箱隔离, 详见四·坑)。

分两部分, 不要混: **Hermes 大脑**走 profile 导出导入; **项目工作文件**走 git 克隆 + rsync 拷贝。几百 GB 的项目文件绝不塞进 profile 导出。

## 一、Hermes 大脑 (profile)

```bash
hermes profile export <name>            # → ~/.hermes/profile-exports/<name>-<ts>.tar.gz
# 目标机: hermes profile import <file>.tar.gz --name <newname>   # 不能叫 default
#         hermes profile use <newname>   # 设为 sticky 默认
```

**导出包只含用户面** (`_DEFAULT_EXPORT_INCLUDE_ROOT`): config.yaml / SOUL.md / memories / skills / sessions / cron / scripts / plugins。**有意排除**: `.env`、`auth.json` 等凭据、`state.db`(会话索引)、`logs/`、代码库。密钥不随导出走 → 目标机用 `hermes model`/`hermes setup`/`hermes auth` 重配。**注意**: 导出的 `sessions/` JSONL 只是**转录文件**——目标机 `session_search` 读的是目标自己的 `state.db`(SQLite+FTS5), **不会**自动把这些 JSONL 索引进去 → 纯导出/导入后过往会话在目标机**不可检索**(会话历史坑见五)。

**裁剪 skill (跨 OS 迁移时)**: 源 `skills/` 是**混合扁平 + 分类子目录**布局 (例 `skills/autonomous-ai-agents/hermes-agent`、`skills/software-development/windows-gitbash-quirks`)。**按 SKILL.md 递归扫描**逐个 skill 判定, 别只看顶层目录 (会把整个分类夹当成一个 skill, 漏掉嵌套的 Windows 专属 skill)。
- 排除 `.archive/`(已归档)、`.hub/`(hub 管理态, 目标机 `hermes skills install` 重装)。
- 剥离可再生运行时态: `node_modules`/`.git`/`__pycache__`/`.venv`/`.locks`/`*.lock`/`*.pyc`(常占绝大头, 例某 skill 的 tools/node_modules 302MB)。
- 平台过滤: 读各 skill frontmatter 的 `platforms:` 字段为硬信号; `platforms:[linux,macos,windows]` 是跨平台, **保留**; 只 windows 或名称/内容强 Windows 专属 (wps/wix/msvc/mingw/git-bash) 才排除。启发式误判的边界 skill 列出来让用户定夺。

**跨 OS 必改**: config.yaml 的 `model.base_url`(常指本机本地推理如 gufo:8080)、`terminal.cwd`、`projects.db` 里的路径全是源 OS 的 → 目标机重跑 `hermes model` + 改 cwd + 在 Desktop Projects 重新指认路径。

## 二、项目工作文件 (不打包)

- 有 git 远端的 → 目标机 `git clone --recurse-submodules -b <branch> <remote>` (私有 Gitea 需先配凭据; 第三方镜像如 ghfast.top 可换直连)。
- 非 git 数据目录 → rsync 拷贝, 排除 `node_modules/.git/__pycache__/.venv/*.pyc`; 大模型权重 (几十 GB) 不拷, 目标机用 ModelScope/HF 重下。
- 生成 manifest (每个文件夹: 动作 clone/copy/exclude、大小、远端、分支) + 可执行脚本; 源机够不到目标机时, 脚本交用户在中转环境跑。

## 三、校验 (交付断言必附证据)

```bash
gzip -t work.tar.gz && echo OK
tar -tzf work.tar.gz | head          # 必须单一顶层目录 = profile 名
tar -tzf work.tar.gz | grep -c SKILL.md   # skill 数
# 精确按路径分量扫禁用项: .env/state.db/auth.json/.git/node_modules/凭据/被排除skill名 (别用子串匹配, 会误伤 .gitignore/.github)
bash -n *.sh                         # 脚本语法
```

## 四、坑 (实测)

- **`hermes profile import` 遵守 `HERMES_HOME`**(实测纠正, 旧文档说反了): 解析链 `import_profile→get_profile_dir→_get_profiles_root→get_default_hermes_root→_hermes_root_of`——`HERMES_HOME` 在 `~/.hermes` **之外**时该目录即根(profile 落 `$HERMES_HOME/profiles/<name>`、wrapper 落 `$HOME/.local/bin/<name>`), 仅当 `HERMES_HOME` **未设**或落在其**内**才回退真实 `~/.hermes`。故**能沙箱测导入**: `HOME=$TMP/fh HERMES_HOME=$TMP/ch hermes profile import x.tar.gz --name t` → 落 `ch/profiles/t` + `fh/.local/bin/t`, 不碰真实 `~/.hermes`。「污染真实环境」只在未设或在其内时成立。
- 导入后的 profile 可能被**吸收进运行中的 default gateway (multiplexer)**, 于是 gateway 长驻进程**持有该 profile 的 `state.db` 句柄** → `hermes profile delete <name>` 报 `WinError 32 / Device or resource busy`、profile list 显示 `delete incomplete`。
- **无法从会话内修复**: 在 gateway 进程内跑 `hermes gateway restart/stop` 会被 Hermes 守卫拦截 ("cannot restart the gateway from inside the gateway process … would kill this command")。收尾须由**用户在 gateway 之外的普通终端**跑 `hermes gateway restart` 释放句柄, 再 `hermes profile delete <name>` (确认时**输入 profile 名本身**, 不是 y; `yes|` 无效)。
- 期间该残留 profile 是 parked/不运行的, 只剩几个被锁的小文件, 无害; 下次 gateway 自然重启也会清掉。
- 删 profile 的确认是 **typed-token**: `Type '<name>' to confirm` —— 管道喂 profile 名 (`printf '<name>\n' | hermes profile delete <name>`), 不是 y/yes。
- Windows git 对象/只读文件会让 `shutil.rmtree`/`rm -rf` 报 PermissionError/Device busy: 先 `os.chmod` 去只读位再删; 被活进程锁着的文件删不掉属正常, 别死磕。

## 五、实战补遗 (Windows→Ubuntu 全量迁移跑通后)

- **源端无 rsync (Windows git-bash 实测无)** → 用 **tar-over-ssh 逐文件夹**: `tar cf - -C <srcroot> <excludes> <rel> | ssh host 'tar xf - -C <dstroot> && echo __REMOTE_OK__'`。用命令替换捕获输出 + `case "$out" in *__REMOTE_OK__*)` 判成败——**别用 `grep -q`**(它命中即提前退出 → 上游 SIGPIPE → 配 `pipefail` 会假阴性)。幂等可续传; 排除 `node_modules/.venv/venv/__pycache__/*.pyc/.pytest_cache/.mypy_cache`, **保留 `.git`**(忠实平移, 保住未推分支/submodule)。中文路径 UTF-8 直传无碍(Linux 端解包正常)。后台跑 + `notify_on_complete`; 查存活用 process_manage poll(git-bash `kill -0 <winpid>` 是假阴性, 别信)。
- **让目标 Hermes「打开就能看到迁移来的项目」**: 若目标机**已有一套在用的 Hermes**(自己的 auth.json/身份), **不要**导入整个 profile 覆盖它; 改为**把项目追加进目标现有 `~/.hermes/projects.db`**: 每项目 INSERT `projects`(新唯一 `p_`+8hex id、slug/name 沿用源、`primary_path` 重映射到目标路径) + `project_folders`(is_primary=1) + `project_agents`(profile='default'); 源里的「附加子目录」作 is_primary=0 的 project_folders 挂到对应父项目。脚本务必: **先 `shutil.copy2` 备份 → 单事务 → 只 INSERT(同 slug 跳过) → 事后查增量 → 异常自动还原备份**; 远端无 sqlite3 CLI 时用 `ssh host python3 -X utf8 - <<'PYEOF'`(喂 stdin, `-X utf8` 保中文读写)。注册后目标 Desktop 若没立刻显示, 重开/重启其 Desktop(可能启动时缓存项目列表)。
- **完整性核验**: 别用裸 `du`/文件数直接比(源含被排除项 → 远端必然偏小)。用**源端按相同排除规则统计的可迁移文件数** vs **远端实收数**, 逐目录相等才叫完整: `find <rel> \( -name node_modules -o -name .venv -o -name venv -o -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache \) -prune -o -type f ! -name '*.pyc' ! -name '*.pyo' -print | wc -l` == 远端 `find <dstrel> -type f | wc -l`。tar 解包哨兵(`tar xf` 退出 0)本身即「未截断」强证。
- **排除可再生项的代价要告知用户**: 剥了 `node_modules/.venv` → 目标端这些项目要 `npm install`/`pip install`(按各自 package.json/requirements)才能跑; 保留 `.git` → 本地未推分支/未提交态随迁。大模型权重(几十 GB)默认不迁, 目标端用 ModelScope/HF 重下更划算。
- **目标机已有在用的 Hermes → 大脑做加法合并, 不整包覆盖**(用户纠正: 不另立独立 profile, 并进现有 profile)。动手前**先备份**目标 `memories/skills/sessions/config.yaml/SOUL.md/projects.db` 作回滚点; **绝不碰**目标在用的 `config.yaml`(其 model/provider)、`auth.json`、`.env`、`projects.db`(已注册)、`SOUL.md`。**skills** 目录级去重——同名 skill **保留目标版**(用户偏好), 只加源端独有的; **暂存后须按名/内容复扫暂存集里的平台锁定项**(排除集会过期: 分类后才加进源 `skills/` 的新 skill 会漏网, 曾因此漏进一个 windows 专属 skill, 靠事后名称扫描才抓到)。**memory** 去重合并成一份干净文件, **事实原文照搬**(别改写个人记忆, 零容忍出错), 去掉 `[A]/[B]` 拼接脚手架与冗长免责, **机器专属事实按主机范围标注**(目标 OS vs 源 OS, 如【Ubuntu本机】/【Windows源机·仅参考】)以免跨机矛盾; 覆盖前备份合并前版本。**SOUL/人设** 换或并前先**比对两端内容**——源端 `SOUL.md` 可能只是**未改的默认模板**(全是注释示例、无人设正文), 目标端可能已是真·定制人设, **别拿源端空模板降级目标端定制人设**; 源端无可并内容时保留目标端即可。
- **会话历史迁移坑(实测+官方文档定论)**: 把 `sessions/*.jsonl` 拷去目标**不会让历史可检索**——`session_search` 只查 `state.db`(SQLite+FTS5 搜索索引), JSONL 仅是转录文件; Hermes **没有「把外部 .jsonl 灌进 state.db」的干净动词**(`hermes sessions import` 只收 Claude Code/Codex 的会话; `hermes sessions recover` 只把损坏的 state.db 重建成另一个输出库)。要让迁移的会话可检索 = **把源 state.db 的会话/消息行并进目标 state.db + 重建 FTS 索引**, 但官方文档明写**在有任一 Hermes 进程写 state.db 时重写它**(gateway/Desktop/cron 都持有它)会触发 WAL-refusal 甚至损坏 → **必须先停目标所有 Hermes 进程**(停机窗口)+承担风险。默认推荐: **.jsonl 留作转录存档(不检索), 过往工作召回靠已合并的 MEMORY 覆盖**(比原始转录更实用); 仅在用户明确同意+安排目标停机窗口时才做 state.db 合并。**实测跑通的安全合并法(停机+备份前提下)**: ①源端只读抽目标会话行成小载体 db——`sessions`+`messages`+**这些会话引用的 `system_prompts` 行**(因 `sessions.system_prompt_hash→system_prompts.hash` 有 FK, 漏带会留悬挂 FK 违反); ②scp 载体到目标; ③目标**先备份 `state.db`+`-wal`+`-shm` 三件套**(one image, 别只 cp state.db), 再**在副本上干跑验通才动真身**(验: `PRAGMA integrity_check`=ok、`PRAGMA foreign_key_check`=0、`hermes sessions stats` 见合并后总数); ④合并: 目标 state.db `ATTACH` 载体, 插入顺序 **system_prompts→sessions→messages**、**按列名映射**(两端同 schema_version 但列序可不同), `messages` **不插 id**(AUTOINCREMENT 重分配), 目标既有触发器(messages_fts_insert/trigram/rare_rows 等)**自动建 FTS 索引**(无需手动 rebuild); ⑤坑: 该 sqlite **拒绝 schema 限定列名 `e.col`**(报 `no such column: e.id`), 改**表名限定 `sessions.col`** 或不限定; `system_prompts` 用 `INSERT OR IGNORE`(撞目标已有 hash 即跳); ⑥源 `display_name` 空的会话在 `sessions list` 显 '—'(仅标题空, 内容仍可检索); ⑦收尾重启目标 gateway(+Desktop) 刷出 UI。实测: 12 会话/1279 消息并入 → 18 会话、FTS 1872、0 FK、integrity ok、Hermes `sessions stats/list` 自认。**迁入会话要在目标按项目分组, 还须重挂 `project_id`**: 只 `project_id IS NOT NULL` 那批是「项目会话」(`project_id=None` 的是通用会话、不挂项目、也不在 `.jsonl` 里); 源会话带的是**源 projects.db 的旧 `p_` id**, 目标 projects.db 重生成的是**新 `p_` id** → 旧 id 对不上 → Desktop 不按项目分组; 修法=按 **slug/name 对齐**把 `sessions.project_id` 从源 id `UPDATE` 成目标 id(两端 slug 一致才行; 排除掉的项目对应的会话无处挂、只能留通用); **但光挂 `project_id` 不分组——workspace 跟的是 `cwd`**: 会话只有 `cwd` 对上项目的 `project_folders.path` 才聚到项目下(jack 正常会话 `cwd`=项目文件夹即证); 故迁入的项目会话须**再重挂 `cwd`**(按 project_id 对应的 project_folders 主路径 `UPDATE sessions SET cwd=?`, 源 OS 路径→目标路径); 重挂 `cwd` 后 `sessions list` 的 Workspace 列才显目标项目名、打开项目才见其历史(只改 `project_id` 时 Workspace 仍显源 OS 死路径、不分组)。**要与源机项目会话 parity, 判据是 `cwd` 落项目夹、非 `project_id`**(按 `project_id IS NOT NULL` 抽会漏掉 cwd 在夹内但 project_id=NULL 的会话——实测漏一大半); Desktop 两侧同样**自动滤子代理**(title `Subagent:`/id `run_`)→ 故迁**全量 cwd 集**(项目夹下所有会话、含子代理 run, 它们被 Desktop 滤掉不显、迁了不亏) + 把每条 `cwd` 重挂到目标项目夹(`UPDATE ... SET cwd=目标夹 WHERE cwd 落在源夹`) → 每项目 cwd 数即与源机相等。验收硬标准=**per-project `cwd`-under-folder 计数两端相等**(不是总 session 数); 目标机没有的项目(被排除的)其会话无处挂、跳过; 源机各夹路径/目标机各夹路径/目标项目 id 按 **slug 对齐**凑映射。**🔴 但「迁到≠可 resume」**: 本地会话 resume 靠 `state_meta` 的 `gateway.local_policy.v1:<sid>` receipt(嵌 `profile_id`=铸它 home 路径、`principal_id`=OS用户SID、`route`、`entry.origin`、`policy.cwd`), 且会话 id 与 receipt 身份是 `(home, principal_id, request_id)` 的 **sha256** → **不可改写 profile_id/request_id**(一改哈希崩, issue#173976); Windows→Linux 迁移还绑 `policy.cwd=C:\…`(POSIX 上 `Path('C:\').is_absolute()=False`→`restore_policy` 拒, #154192)+`config_secret_ref` 绑 Win home→resume 报 `storage_unavailable`/`profile_mismatch`; **「OS 用户也变(SID→uid)」是未了案**(#146480→PR#161542, main 只修了同用户搬 home `67c9a47c`)。正牌动词(v1.1.1 实测 report/dry-run): `sessions adopt`(纳管 pre-gateway/routing-less 聊天、铸当前 authority 下 receipt→对路由-less 那批或可补 receipt, 但治不了 cwd/config_secret_ref)、`repair-routing`(重盖章搁浅路由, 本例 34 只 1 可修)、`repair-profiles`(跨 profile settle, 本例 0 findings)、`recover`(正典重建); **无 `move`**; 跨机搬**运行中**会话的官方器=marketplace **`ctx_handover`**(`/handover to/take/export→import`)。**✅ 实测可救(v1.1.1 走通, 别提前判死)**: ① 迁源机 `state_meta` 的 `gateway.local_policy.v1:<sid>`(+`gateway.local_legacy.v1:<sid>`) receipt 到远端, 并对齐**三处 cwd**——`policy.cwd` / `policy.terminal_json`里的`TERMINAL_CWD` / `policy.request_json`里的`cwd`(`C:\work\X`→`/home/jack/work/X`、`C:\Users\me`→`/home/jack`); **`profile_id`/`principal_id`/`request_id` 千万别动**(会话id=三者sha256, 一改哈希崩)。v1.1.1 已不校验 home 路径相等(#146480 修复`67c9a47c`), 故 receipt 里残留 Win home/SID **不挡** resume; 真卡点是 `gateway/session_policy.py` 的 `terminal_json.TERMINAL_CWD != policy.cwd`(报「TERMINAL_CWD does not match the stored cwd」, 裸 storage_unavailable 是它的包装)。② 无 receipt 但 `session_key` 空的 pre-gateway 老聊天→`hermes sessions adopt`(resume一次+铸当前authority下receipt)再捞一批。③ **凭据层**(跑turn才炸、载入测不出): receipt 的 `policy.config_secret_ref`=`profile-config-v1:{home,profile,bound,entries}`,其 `home`/`profile` 绑铸它机器的 HERMES_HOME→异机跑turn报 `launch_credentials_unavailable (home:…belong to another home)`(`session_policy_credentials._check_scope` 首道就比 home/profile);修法=把 ref 里 `home`/`profile` 重写成远端 HERMES_HOME(如`/home/jack/.her`es)+杀gateway清策略缓存(`adapter.policies` 会缓存旧ref)。`entries`(voice/feishu/mcp密钥)远端缺/值异→只 dropped(警告、非路由、不致命);模型key多走 `key_env`(环境变量)不入entries→不受影响。④ 验证必须**跑真turn**: `(echo 消息; sleep 60) | hermes chat --resume <sid> --no-restore-cwd`(stdin 保持住别秒EOF否则TUI不提交);`hermes --resume </dev/null` 只载入历史、测不出cwd/凭据错。收尾 `sessions adopt --dry-run` 应归零。实测 122 会话→**70 可 resume**(余下源机本就没 receipt, 只读+可检索, 与源机一致)。跨机搬**运行中**会话才用 marketplace `ctx_handover`(Windows 导出未端到端测)。

## 六、脚本化执行 + 会话迁移新增坑(当前会话迁移实测)

**🔧 脚本化, 别让大模型逐步推理**: 会话迁移是**确定性流程**, 应写成 python 脚本一次跑完(抽取→传输→合并→重映射→校验), 大模型只调参数/读结果、不逐步现场推理——又快又稳(逐步推理会又慢又容易撞坑)。本 skill 附两个脚本: `scripts/extract_source.py`(源端抽 carrier, 只读) + `scripts/migrate_target.py`(目标端合并+全套重映射+校验, **默认先在副本干跑、通过才动真身**)。流程: ①源端 `extract_source.py --by-cwd <夹>` 出 carrier.db → ②`scp carrier` 到目标 → ③目标端 `migrate_target.py --carrier … --db ~/.hermes/state.db --hermes-home … --cwd-map 'SRC=DST' … --provider … --base-url …`(它自动: drain提示→停gateway→备份→副本干跑→真身合并→重映射 cwd/凭据/model_config→校验)。

- **🔴 停 gateway 前必须排空(drain)**: 关 gateway 会**打断正在跑的 session**。正确顺序 = 先确认远端没有 session 在跑 turn(等它们都跑完)→ 再停 gateway → 合并 → 重启 gateway 恢复。`migrate_target.py` 开头有 drain 提示(查最近 `last_activity_at` 作代理), **务必确认空闲再动**, 别粗暴关库。
- **🔴 model_config 也绑源机(比 cwd/凭据更隐蔽, 跑turn才炸)**: 会话 `model_config` 里 `_context_route.base_url` / `gateway_runtime.provider` / 顶层 `provider` 绑着**源机 provider**(例: 本地引擎名 + `127.0.0.1:8080`)、`_worktrees` 绑源机死路径 → 异机 resume 能载入、但跑turn报 `Unknown provider 'xxx'` / 连接错误。修法(已并入 `migrate_target.py`): provider/base_url 重写成目标机的(**对照目标机一个能跑通的同类会话的 model_config 抄**)、删掉 `_worktrees`。
- **🔴 pgrep 自匹配坑**: 脚本里 `pgrep -f 'gateway run'` 会匹配到**脚本自己派生的 `sh -c "pgrep -f 'gateway run'"` 子进程**(其命令行含同一串)→ 误报「gateway 停不下」而空杀几轮。用**方括号技巧** `pgrep -f "[g]ateway run"`(正则匹配 gateway run, 但命令行里的字面 `[g]ateway` 不被匹配)。
- **超大会话续跑提醒**: 数十万 tokens 的会话(如超长工作对话)迁过去后**续跑**会撞压缩阈值(compression cooldown)+ provider 对超大请求反复重试——**迁移本身没问题、是会话体量所致**; 要在目标机 actively 干活建议**开新会话**, 大会话仅作存档/检索(本例 365K tokens 的会话在远端跑turn 3分多钟出不来, 而 350K 以下的一般正常)。

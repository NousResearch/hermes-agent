---
title: "Adf Desktops — Use when a task needs sandboxed desktops (adf microVMs)"
sidebar_label: "Adf Desktops"
description: "Use when a task needs sandboxed desktops (adf microVMs)"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Adf Desktops

Use when a task needs sandboxed desktops (adf microVMs).

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/autonomous-ai-agents/adf-desktops` |
| Path | `optional-skills/autonomous-ai-agents/adf-desktops` |
| Version | `1.0.0` |
| Author | Hermes Agent (adapted from CodeGeek04/agent-desktop-fleet adf-desktops skill, Apache-2.0) |
| License | Apache-2.0 |
| Platforms | linux, macos |
| Tags | `computer-use`, `sandbox`, `microvm`, `desktops`, `browser`, `mcp`, `parallel`, `qa` |
| Related skills | [`computer-use`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-computer-use.md), [`dogfood`](../../bundled/software-development/software-development-dogfood.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# adf: sandboxed Linux desktops for computer use

[adf](https://github.com/CodeGeek04/agent-desktop-fleet) (Apache-2.0) runs
disposable Linux desktops (Debian, Xvfb, openbox, Firefox, 1280x800) as
[smolvm](https://github.com/smol-machines/smolvm) microVMs on this machine and
serves 15 computer-use tools over MCP (`adf mcp`). A desktop starts in about
half a second from a warm template, so you can run several at once, one
subagent each, while the user watches all of them in a local console.

Hermes's own `computer_use` tool drives the user's REAL desktop. adf is the
opposite: every click, download and `run_command` lands inside a throwaway VM,
so it is the right choice for untrusted sites, GUI app testing, or parallel
browsing where you do not want to touch the host.

## When to Use

- The task needs a real GUI browser or Linux desktop app, not a fetch:
  JavaScript-heavy sites, forms, multi-step web apps, a Linux app to test.
- Several independent pieces can run at the same time (compare N vendors,
  test N roles/accounts, check N pages), one desktop per piece.
- The user mentions adf, "sandboxed desktops", or wants computer use that
  cannot touch their own machine.

Don't use for a plain page read (`web_extract` / browser tools are cheaper),
or for driving the user's own apps (use `computer_use`).

## Prerequisites

- Apple silicon macOS, or Linux on x86_64/arm64 with KVM (`ls /dev/kvm`).
- About 0.5 GB RAM per running desktop, plus a 2 GB reserve adf keeps free.
- No API key. Nothing leaves the machine except what the desktops browse.

## 1. Install adf (once)

Ask the user before installing: it puts `adf` in `~/.local/bin` and smolvm
(the microVM runtime adf drives) on PATH. Pinned, checksum-verified install
(Linux shown; macOS uses `darwin_arm64` / `darwin-arm64`):

```sh
ARCH=$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')
gh release download v0.1.2 --repo CodeGeek04/agent-desktop-fleet \
  -p "adf_0.1.2_linux_${ARCH}.tar.gz" -p checksums.txt
grep "linux_${ARCH}" checksums.txt | sha256sum -c   # must print OK
tar xzf "adf_0.1.2_linux_${ARCH}.tar.gz"
install -m 755 "adf_0.1.2_linux_${ARCH}/adf" ~/.local/bin/adf
```

smolvm: download `smolvm-1.37.7-linux-<arch>.tar.gz` (Linux arch names:
`arm64`, `x86_64`) plus `checksums.sha256` from
https://github.com/smol-machines/smolvm releases (1.37.7 is the version adf
0.1.2 was verified with), check it with `sha256sum -c` (macOS:
`shasum -a 256 -c`), then
`mkdir -p ~/.smolvm && tar xzf smolvm-1.37.7-linux-<arch>.tar.gz --strip-components=1 -C ~/.smolvm`.
adf finds `~/.smolvm/smolvm` on its own; keep the whole directory, since the
binary needs the `*-template.ext4.zst` files and `lib/` beside it. Upstream's
`install.sh` (in the adf repo) fetches both if the user prefers it.
Homebrew: `brew tap CodeGeek04/adf
https://github.com/CodeGeek04/agent-desktop-fleet && brew install
CodeGeek04/adf/adf`.

```sh
adf doctor          # expect: ok smolvm ... / ok hardware virtualization
adf init            # downloads the ~291 MB desktop image once (~30 s)
```

Pass `--smolvm /path/to/smolvm` to any `adf` command if smolvm is not on PATH.

## 2. Connect it to Hermes

```sh
printf 'Y\n' | hermes mcp add adf -- "$(command -v adf)" mcp
```

`hermes mcp add` asks "Enable all 15 tools?"; the `printf` answers it (an
EOF on stdin cancels the add). Open sessions pick the server up without a
restart. If smolvm is not on the PATH Hermes passes to MCP servers, add
`--env PATH=<dir with smolvm>:/usr/bin:/bin` before `--`.

The tools appear with the server prefix (`mcp__adf__create_desktop`,
`mcp__adf__screenshot`, ...): `create_desktop`, `list_desktops`,
`delete_desktop`, `start_desktop`, `pause_desktop`, `fleet_status`,
`screenshot`, `click`, `move_mouse`, `drag`, `scroll`, `type_text`,
`press_key`, `cursor_position`, `run_command`. When Hermes defers MCP tools,
they are not in your tool list: `tool_search` for "adf", `tool_describe` the
names you need once, then invoke them through `tool_call` (batch independent
calls, e.g. one `press_key` per desktop, in one `tool_call`). Each action's
screenshot comes back attached to the result for native vision. The full
surface is ~2.8k tokens of schema when loaded directly; remove it with
`hermes mcp remove adf` when you are done with adf work.

## 3. Plan the split and check the room

1. Break the task into independent pieces, one desktop each (3 destinations x
   flights/hotels = 6 desktops; one desktop per test account). A single
   linear task gets one desktop.
2. Call `fleet_status` before creating several. Its `more_that_fit` is the
   ceiling; with more pieces than room, run waves: delete a finished desktop,
   then start the next. Never raise adf's limits yourself.
3. Name desktops short, lowercase and descriptive (`seattle-flights`,
   `qa-checkout`), and check `list_desktops` so you don't reuse one.

## 4. Run them in parallel with delegate_task

Spawn one subagent per desktop in a single `delegate_task` call (up to the
fleet room). Each child sees nothing of this conversation, so its brief must
carry:

- its desktop name, and to `create_desktop` it if it does not exist;
- to use ONLY that desktop and never create, delete or touch others;
- the goal and exactly which facts to bring back, in a few short lines;
- a budget of about 25 actions, then stop and report, marking anything
  unconfirmed;
- currency/language/region if it matters;
- not to log in, buy, send, post or delete anything unless the user asked,
  and to stop and report at a login, captcha or payment;
- to leave the desktop running when done (the parent cleans up).

Without subagents, drive the desktops in rounds (one action on each per round)
rather than finishing one before starting the next.

Driving tips worth passing on:

- Every action returns a screenshot; call `screenshot` with `wait_seconds`
  only when a page is still loading.
- `press_key` `ctrl+l`, then `type_text` a URL, then `press_key` `Return` is
  faster than clicking; `ctrl+minus` zooms out to show more of a long page.
- Sites see this machine's location; set currency/language in the URL
  (Google Flights/Hotels: `&curr=USD&hl=en&gl=us`) instead of converting.
- `run_command` runs `sh -c` as root inside the desktop: `apt-get install -y
  <app>` then `DISPLAY=:1 <app> &` to test a Linux GUI app.

## 5. Hand over to the human when needed

For a login, captcha, 2FA code, payment or anything irreversible, don't guess.
Tell the user which desktop needs them and to run `adf console` (it prints a
127.0.0.1 link with a one-time token), click that desktop and press
"Take control". Then poll with `screenshot` (`wait_seconds: 20`) for up to
about 5 minutes until the screen shows they are done.

## 6. Report and clean up

1. Combine the findings into one answer (usually a table plus a pick). Name
   pieces that failed or were blocked instead of filling gaps with guesses.
2. `delete_desktop` every desktop you created, failed ones included, then
   `fleet_status` to confirm the room is back. Keep one only if the user asked
   or a human still has to finish on it (say which). Never delete desktops you
   did not create.
3. adf keeps a warm `adf-template` VM running after `init` / the first
   `create` (2 GiB reserved, ~200 MB resident) so later desktops start in
   ~0.5 s. When the user is done with adf for the day, stop it with
   `smolvm machine stop --name adf-template` (`~/.smolvm/smolvm` if not on
   PATH); the next `create` restarts it in ~4 s.

## Pitfalls

- Lifecycle tools (`create_desktop`, `delete_desktop`, `start_desktop`,
  `pause_desktop`) take `name`; every action tool (`screenshot`, `click`,
  `type_text`, `press_key`, `run_command`, ...) takes `desktop`. A wrong key
  fails with `unexpected additional properties`. `press_key` takes `keys`.
- The first `create_desktop` after install prepares the template (a minute or
  two); later ones take about a second.
- "not enough room on this computer": delete or pause one of yours first.
- "no running desktop named ...": `create_desktop` it, or check `list_desktops`.
- No `/dev/kvm` (most containers, WSL without nested virt): adf cannot run;
  fall back to the browser tools.

## Verification

- `adf doctor` prints two `ok` lines.
- `hermes mcp list` shows `adf` with 15 tools.
- In chat: `create_desktop` a desktop named `smoke`, open `example.com`
  (`ctrl+l`, type, `Return`), and the returned screenshot shows the
  "Example Domain" page in Firefox; then `delete_desktop` it and
  `fleet_status` shows `running: 0`.

# Hermes Agent Catalog

Reviewed Hermes agents. Each YAML file in this directory (except `removed.yaml`) is one entry, shown in the
Agents tab of the Marketplace. An agent is a
[distribution](../apps/docs/content/en/user-guide/profile-distributions.md): instructions, skills, paused
routines and a list of what it needs.

To package and submit one, follow the step-by-step guide:
[Submitting an agent](https://hermes-agent.nousresearch.com/docs/developer-guide/agent-catalog-submission). It covers
agents you already use, starting from scratch, and what each failed check means. An archive from
`hermes profile export` is a backup, not a package, and is refused.

## Admission policy

Presence in this directory **is** the trust signal. The rules that keep it meaningful:

<!-- admission-rules:start (mirrored in apps/docs/content/en/developer-guide/agent-catalog-submission.md; tests/docs_site/test_catalog_rules_mirror.py keeps them identical) -->
1. **Human-merged gate.** Entries are added *only* via a PR to the `hermes-agent` repository, reviewed and
   merged by a maintainer. There is no self-serve registry and no automated ingestion.
2. **Exact SHA pins are mandatory.** Every entry that names a repository pins a full 40-character commit SHA.
   Branches, tags and short SHAs are rejected. Adding the agent checks out exactly that commit.
3. **No self-updating.** An agent must not fetch and replace its own instructions, skills, scripts or
   routines. The pin is the trust model. Updates reach users only through a SHA-bump PR here.
4. **SHA bumps are new PRs.** A new pin is reviewed like a new entry. Reviewers read the commits between the
   old pin and the new one.
5. **Submitted by the owner.** The repository's owner or a major contributor submits the entry. Nous
   maintainers may also add agents from a reviewed sweep; the owner can still change or remove the entry.
6. **The listing matches the package.** Everything the listing shows (what the agent does, its tools, setup,
   skills and routines) must equal what `distribution.yaml` declares at the pinned commit. CI fails any
   difference.
7. **Every file is read.** The scanner that plugins and skills use runs over all text, whatever the file is
   called, and over routine prompts as the agent will read them. `dangerous` fails the entry, and so do
   invisible characters. `caution` is a warning, and the reviewer reads each one before merging. The report
   lists every file, script and web address, and warns when text tells the agent to follow what a web page says.
   It says what was found, never that an agent is safe.
8. **No memories, chats or private data.** A package is clean, authored files. Memories, sessions, chat
   history, logs, databases, local settings (`config.yaml`, `mcp.json`, `.env`) and anything exported from a
   working agent are refused. So are symlinks.
9. **Credentials only through Hermes.** Never ship a key, token or password. Declare the variable name in
   `env_requires` and refer to it as `${NAME}`, or use a connector. CI fails a `${NAME}` in an MCP header or
   variable that is not declared there, and any `${NAME}` in an MCP address. An agent never reads `.env` files,
   another app's login or any other credential store.
10. **Declarations are honest.** List every toolset, connector, plugin, MCP server and environment variable the
    agent uses, and mark `required` only what the main task cannot work without. Say what costs money before the
    agent spends it, in the listing text and in the PR.
11. **MCP servers are read before merging.** Adding an agent writes its MCP servers into that agent's
    settings, and a local command runs on the user's computer. CI lists every declared command and URL, header
    name and requested `${NAME}` as a caution. An entry fails when part of a command looks like a secret and
    cannot be shown. Pin the version a command downloads (`npx -y package@1.2.3`), so it cannot change after review.
    Hermes's blocked command shapes fail the entry. Every server arrives switched off, and so does its use of
    the user's model. The user turns it on after reading what it runs or connects to. Only
    the servers of an `official` agent that ships with Hermes start on.
12. **Routines arrive paused.** A package cannot turn a routine on. The agent says what each one does and where
    its result goes, and the user decides to start it. When an update changes a running routine's
    instructions, schedule, or delivery, `SOUL.md`, or any file of a skill it uses, the update pauses it unless the user
    keeps it on. Only an `official` agent that ships with Hermes keeps it running by itself. A routine that lists no skills counts as using all of them.
13. **Approvals are respected.** Instructions, skills and scripts never tell Hermes or the user to skip
    approvals, turn off guards or run unattended with them off.
14. **Plugins come from the plugin catalog.** An agent names a listed plugin and gets the catalog's current
    version. It never pins a plugin commit or ships plugin code, another repository or permission grants. The
    user still reviews and approves each plugin.
15. **Risky behavior is disclosed.** The PR says what data the agent reads, keeps or sends, which outside
    services it contacts, and what its scripts do. Usage reporting is opt-in.
16. **Only files a person can read.** UTF-8 text, and whole images, fonts, audio and PDF that match their
    extension and hold nothing else. No binaries, bytecode or archives. The whole package has at most 400 files
    and 10 MB in total, and no single file is over 1 MB. Files under `skills/` belong to a folder with a
    `SKILL.md`.
17. **Compatibility is truthful.** `version` matches the pinned package. `requires_hermes` is the oldest Hermes
    that works, and never newer than the current release.
18. **One listing per agent.** A copy of a listed agent with a new name or small changes is declined; send the
    change to its author. No lookalikes of an official agent or another company's product. CI fails a title that
    reads the same as a listed one. It also fails a `title` or `maintainer` that says Official or Verified, has a
    check mark or invisible characters, or names Nous Research, unless the agent is official.
19. **No agents built to reach infringing content.** An agent whose main purpose is to find, stream or
    download films, music, books, games or software from unlicensed sources is declined.
20. **No coin or token promotion.** An agent built around one coin, token or NFT collection that is not broadly
    adopted, or used to promote its maker's own token, is declined.
21. **The file is named after the entry.** An entry lives in `agent-catalog/<name>.yaml`, where `<name>` is
    exactly its `name`. `removed` is not available, and names starting with `shared-` are reserved for a later
    feature.
<!-- admission-rules:end -->

## Tiers

| Tier | Meaning | Who sets it |
| --- | --- | --- |
| `official` | Maintained by Nous Research. | Nous only |
| `verified` | Checked by the Nous team to come from the company that makes the product or service the agent works with. That company is well known or reputable. | Nous only |
| `community` | Everything else. Anyone can submit one. | The author |

`verified` says who made the agent. It does not promise that the agent is right, or that it is safe with every
account.

The required `Plugin catalog trusted-tier approval` check covers this catalog too. (GitHub's branch rules know
it by that name, so it keeps it.) It blocks a PR until @teknium1 or @unsupportedpastels approves the current
commit, when the PR:

- adds an entry at `official` or `verified`, or moves an entry onto, off or between them;
- deletes an entry that was `official` or `verified`, renames its file, or changes its `name`, `repo` or `subdir`;
- changes any file under `bundled/`, or makes an entry start or stop using `bundled: true`, at any tier;
- deletes or renames an entry that has `bundled: true`;
- takes an agent's name or repository off `removed.yaml`;
- touches a catalog YAML file whose path is not all lower case;
- changes an entry or a `removed.yaml` the check cannot read, or more files than GitHub will list.

An installed copy follows its agent by name, so giving up a trusted name is reviewed like granting one. A new pin
for an entry that keeps its tier does not need the named approval, and neither does deleting, renaming or editing a
`community` entry that names its own repository. They get the same ordinary review as a plugin's.

## Entry schema

```yaml
name: palette-notes          # [a-z0-9_-]{1,64}, same as the file name and the package's name
title: Palette Notes
description: One plain line.
maintainer: your-github-handle
tier: community              # official | verified | community; Nous sets the first two
category: design             # CATALOG_CATEGORIES in scripts/validate_agent_catalog.py
toolsets: [skills, file]     # ALLOWED_AGENT_TOOLSETS in the same file
repo: https://github.com/owner/repo
sha: "<40-hex commit sha>"   # mandatory exact pin
subdir: agents/palette-notes # optional; omit when the package is the repository root
version: "1.0.0"             # same as the package
requires_hermes: ">=0.23"    # optional; the package calls it hermes_requires
tags: []                     # optional
# Optional links. Leave them out when unused; an empty one fails.
# docs_url: https://example.com/docs
# image: https://raw.githubusercontent.com/<owner>/<repo>/<40-hex sha>/<path>   # own repo only

# Copied from the package. CI compares them.
job: What it does.
not_my_job: What it will not do.
instructions: How to start.
starters: [{label: "...", prompt: "..."}]
playbooks: [{name: "...", title: "...", description: "..."}]
routines: [{id: "...", name: "...", description: "...", schedule: "0 9 * * 1", deliver: inbox}]
plugins: [{name: accent-picker, required: false}]   # required is true when left out
connectors: [{slug: "...", name: "...", description: "...", required: false}]
mcp_servers: [{name: "...", description: "...", url: "https://...", required: false}]
env_requires: [{name: SOME_KEY, description: "...", required: true}]
```

`playbooks` is the list of the agent's skills. The agent's page shows it as **Skills**.

`plugins` names entries in `plugin-catalog/`. An agent gets the catalog's current version of each, so a `ref` on
a plugin fails validation.

`deliver` is `inbox` or `local`, and `local` when it is left out. Use `inbox`, so the user sees the result; `local` keeps
it only in the run history. A routine that depends on something the user has to choose starts its prompt with a
[setup check](https://hermes-agent.nousresearch.com/docs/developer-guide/agent-catalog-submission#routines-check-the-setup-first).

A routine's prompt stays in the package, not in the listing. The guide has a
[field by field table](https://hermes-agent.nousresearch.com/docs/developer-guide/agent-catalog-submission#5-write-the-listing)
from `distribution.yaml` to this file.

### Bundled agents

`bundled: true` means Nous hosts this copy: the package is `bundled/<name>/` in this repository and ships with
Hermes. It replaces `repo`, `sha` and the copied fields, and a named approver has to approve it. It says nothing
about who wrote the agent. The tier does, and only `official` and `community` agents can be bundled:

| | Who wrote it | Its MCP servers | Its routines after an update |
| --- | --- | --- | --- |
| `official`, bundled | Nous Research | start on | keep running |
| `community`, bundled | the `maintainer` | start off | pause when the update changes them |

A bundled `community` agent has the Community badge and warning, like any other. We use it for a good agent whose
own repository is gone.

### Crediting an adapted agent

An agent built from somebody else's work is theirs, however much was rewritten.

- `maintainer` is the original author's GitHub handle, spelled as on their profile. `tier` is `community`.
- `author` in `distribution.yaml` and in each skill names them first: `Their Name, adapted by You`.
- End `description` with `Adapted by <name>.`, so the card and the page show it. Not in `title` or `maintainer`.
  Keep the whole text under about 90 characters; a card cuts off longer ones.
- Keep the credit lines the original had, and say what the skill was adapted from.
- Follow the original's license. MIT asks for its notice in every copy: put the full text in a `LICENSE` file at
  the top of the package, with the original copyright line first and a line for your changes. Adding the agent
  copies that file into the user's agent.

Copy the [listing template](../apps/docs/agent-marketplace-example/palette-notes.yaml.in) to start.

## Format version

`manifest_version` is an optional whole number at the top of `distribution.yaml` and of the listing. Leaving it
out means `1`, the current format. **Authors: leave it out for now.** The checks fail on a number they do not
support and on any field they do not know.

**For maintainers.** An older Hermes that meets a higher number keeps the card in the catalog and asks the user
to update Hermes. It reads only `name`, `title`, `description`, `maintainer`, `tier`, `category`, `version`,
`repo`, `sha`, `subdir`, `bundled`, `tags` and `image`, so keep those fields as they are. An agent that is
already installed keeps working there, with its plugins shown as unavailable. For that, also keep `source`,
`distribution_owned`, `catalog_id`, `revision` and `installed_at` in `distribution.yaml` as they are.

- Raise `manifest_version` for any change that affects what is installed, run, sent or permitted. Raise
  `SUPPORTED_MANIFEST_VERSION` in `hermes_cli/distribution_manifest.py`, `scripts/agent_catalog_manifest.py`
  and Desktop's `gateway-support.ts` with it.
- A field directly under `marketplace`, or at the top of the listing, may be added without raising it only when
  it affects display. An older Hermes ignores that field and keeps it on disk.
- A new field in a plugin entry makes an older Hermes skip that plugin when the entry says `required: false`.
  Otherwise it asks for an update. A new field in `mcp_servers`, `connectors`, `env_requires` or a routine, and
  a new toolset, also make it ask for an update. The listing then stays in the catalog with the same basic card.

## Check it

```sh
# The package, the listing and the pinned commit. This is what CI runs.
hermes profile validate path/to/package --catalog-entry agent-catalog/<name>.yaml

# The whole catalog
python3 scripts/validate_agent_catalog.py agent-catalog/
```

`.github/workflows/agent-catalog-ci.yml` runs both. It clones your repository at the pinned commit and reads
it. Nothing from your repository is run. The log lists every file and web address, links every script at the pinned commit and,
for a new pin, links the difference from the old one. A PR that touches this folder cannot merge while it is red.

If your repository is down, that check fails with `clone failed for <repo>`, after three tries ten seconds apart,
and the PR cannot merge. Once the repository is back, ask a maintainer to re-run the failed jobs, or push again.
Nothing is wrong with your listing. If the repository has moved, change `repo` and `sha` in the PR instead.

## Updating an entry

Open a PR that changes `sha`, `version` and any copied field that changed. Say what changed between the two
commits. Keep skill names and routine IDs, so people keep their edits and choices.

People see the old and new text of each routine you change, and which files it uses changed. If the agent moves to another repository or folder,
they are shown both and asked to accept the new one, and its routines are paused.

When a plugin gets a new pin in `plugin-catalog/`, the agents that use it need no PR. New installs get the
catalog's current version, and a plugin someone already installed from the catalog keeps counting as set up.

## removed.yaml: the blocklist

An agent pulled for a security or policy reason is deleted and recorded in `removed.yaml` with a reason and a
date. Hermes refuses to add, install (including directly via `hermes profile install <url>`), or update anything
that matches its name or repository. People who already added it keep their copy, chats, memories, and their own
skills. Hermes shows them the reason, disables the agent's shipped skills, and pauses its routines once per recall;
a routine they turn back on stays on. Shipped skills that were copied into a clone of the agent are disabled too.

Delisting is different. An agent that is unmaintained, replaced or no longer meets a rule is only deleted from
the catalog. It is welcome back once the problem is fixed. When a new rule affects listed agents, their authors
get an issue on their repository and time to update first.

Entries whose repository was deleted, or whose pinned commit is gone, are delisted automatically:
`.github/workflows/catalog-dead-repos.yml` checks every entry each week and opens one PR for a maintainer to
review. When one of them is `official` or `verified`, that PR needs the named approval described under
[Tiers](#tiers).

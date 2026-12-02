// Offline English fallback follows COMMAND_REGISTRY, including usage hints.
// Translated command copy is reused from the core catalog by i18n.catalog.
export const commandsEn = {
  slashCategory: {
    session: 'Session',
    configuration: 'Configuration',
    tools: 'Tools & Skills',
    info: 'Info',
    exit: 'Exit',
    tui: 'TUI',
    userCommands: 'User commands'
  },
  slash: {
    start: 'Acknowledge platform start pings without a reply',
    new: 'Start a new session (fresh session ID + history) (usage: /new [name])',
    topic: 'Enable or inspect Telegram DM topic sessions (usage: /topic [off|help|session-id])',
    clear: 'Clear screen and start a new session',
    redraw: 'Force a full UI repaint (recovers from terminal drift)',
    history: 'Show conversation history',
    save:
      'Export the current conversation (bare /save shows usage) (usage: /save <json|md|html> [filename] [redact])',
    retry: 'Retry the last message (resend to agent)',
    prompt: 'Compose your next prompt in $EDITOR (markdown), then send it (usage: /prompt [initial text])',
    undo: 'Back up N user turns and re-prompt (default 1) (usage: /undo [N])',
    rewind:
      'Rewind to an earlier prompt to edit & resend it, or fork from there (Esc Esc) (usage: /rewind [N | fork N])',
    title: 'Set a title for the current session (usage: /title [name])',
    handoff: 'Hand off this session to a messaging platform (Telegram, Discord, etc.) (usage: /handoff <platform>)',
    branch:
      'Branch the current session (new thread on Discord/Telegram/Slack/Matrix; --here stays here) (usage: /branch [--here] [name])',
    worktree:
      'Show, list, create, or prune isolated git worktrees (usage: /worktree [new [name]|list|prune [--dry-run]])',
    compress:
      "Compress conversation context (add 'here [N]' to keep recent N turns; --preview shows what would happen) (usage: /compress [here [N] | focus topic | --preview|--dry-run])",
    rollback:
      'List or restore filesystem checkpoints (restores keep your hand-edits; --all overrides) (usage: /rollback [number] [--all])',
    backup:
      'State snapshots and shareable profile archives (snapshot, export, import) (usage: /backup [snapshot [list|create [label]|restore <id>|prune [N]] | export [profile] [-o out.tar.gz] | import <archive.tar.gz> [--name <name>]])',
    stop: "Interrupt the running turn and stop this session's background subagents and processes",
    discard: "Drop a turn lost when Hermes restarted so this chat's queue runs again",
    pause: "Pause new work globally (emergency stop); '/pause off' resumes (usage: /pause [reason | off])",
    approve: 'Approve a pending dangerous command (usage: /approve [session|always])',
    deny: 'Deny a pending dangerous command (optionally with a reason) (usage: /deny [all] [reason])',
    bg: 'Run a prompt in a separate background session (usage: /bg <prompt>)',
    btw: 'Ask a side question about the current conversation without interrupting it (usage: /btw <question>)',
    agents: 'Show active agents and running tasks',
    journey: 'Open the learning journey timeline (usage: /journey [list|delete <id>|edit <id>])',
    queue:
      'Queue a prompt for the next turn, or list/edit/rm/move/clear queued prompts (usage: /queue [<prompt>|list|edit N <prompt>|rm N|move A B|clear])',
    steer: 'Inject a message after the next tool call without interrupting (usage: /steer <prompt>)',
    goal:
      'Set a standing goal Hermes works on across turns until achieved (usage: /goal [text | -- <text> | draft <text> | show | add <criterion> | remove <N|all> | subgoals | gate add <cmd> | pause | resume | clear | status | wait <pid> | unwait])',
    refine: 'Review this conversation now and save lessons to memory/skills (usage: /refine [focus instructions])',
    review:
      'Spawn an independent subagent to review the work just discussed (PR, code, docs) (usage: /review [review instructions])',
    loop:
      'Re-run a prompt on a recurring interval in this session (usage: /loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>] | status | pause | resume | stop)',
    plan: 'Write a markdown implementation plan to .hermes/plans/ without executing anything (usage: /plan [task])',
    moa:
      'Run one prompt through the default Mixture of Agents preset, then restore your model (usage: /moa <prompt>)',
    status: 'Show session, model, token, and context info',
    context:
      'Show detailed context window view with usage gauge, category breakdown, compression stats, and throughput (usage: /context [all])',
    whoami: 'Show your slash command access (admin / user)',
    profile: 'Show active profile name and home directory',
    sethome: 'Set this chat as the home channel',
    resume: 'Resume a previously-named session (usage: /resume [name|id|number | all | full | search <query>])',
    config: 'Show current configuration',
    model:
      'Switch model (session-scoped; --global to persist) (usage: /model [model|reset] [--provider name] [--reasoning level] [--global|--session] [--refresh] | --runtime [auto|codex_app_server])',
    personality: 'Set a predefined personality (usage: /personality [name])',
    statusbar:
      'Toggle the context/model status bar (usage: /statusbar [battery [on|off|status] | indicator [ascii|emoji|kaomoji|unicode]])',
    timestamps: 'Toggle [HH:MM] timestamps on messages and /history (usage: /timestamps [on|off|status])',
    diff: 'Show git changes in the working directory (usage: /diff [staged|all|session] [--stat] [path...])',
    verbose: 'Cycle tool progress display: off -> new -> all -> verbose (usage: /verbose [off|new|all|verbose])',
    footer: 'Toggle gateway runtime-metadata footer on final replies (usage: /footer [on|off|status])',
    mute: 'Silence this chat (no replies) until you send /mute again (usage: /mute [duration])',
    yolo: 'Toggle YOLO mode (skip all dangerous command approvals)',
    approvals: 'Show or set the persistent dangerous-command approval mode (usage: /approvals [manual|smart|off])',
    reasoning: 'Manage reasoning effort and display (usage: /reasoning [level|show|hide|full|clamp] [--global])',
    fast:
      'Fast mode — OpenAI Priority Processing / Anthropic Fast Mode (normal/fast/auto/cold/ultrafast) (usage: /fast [normal|fast|auto|cold|ultrafast|status] [--global])',
    skin: 'Show or change the display skin/theme (usage: /skin [name])',
    voice: 'Toggle voice mode (usage: /voice [on|off|tts|status])',
    wake: "Toggle the 'Hey Hermes' wake word listener (usage: /wake [on|off|status])",
    busy: 'Control how messages behave while Hermes is working (usage: /busy [queue|steer|interrupt|status])',
    autoprune: 'Turn automatic pruning of old sessions on or off (usage: /autoprune [on|off|later|status])',
    tools: 'Manage tools: /tools [list|disable|enable] [name...] (usage: /tools [list|disable|enable] [name...])',
    toolsets: 'List available toolsets',
    skills: 'Search, install, inspect, or manage skills',
    memory:
      'Review pending memory writes / toggle the approval gate (usage: /memory [pending|approve|reject|approval] [id|on|off])',
    bundles: 'List skill bundles (aliases /<name> for multiple skills)',
    pet:
      'Toggle or adopt a petdex mascot (/pet, /pet list, /pet <slug>) (usage: /pet [toggle|list|scale <n>|hatch <description>|<slug>])',
    learn:
      'Learn a reusable skill from anything you describe (dirs, URLs, this chat, notes) (usage: /learn <what to learn from>)',
    init: 'Generate or update AGENTS.md project instructions from a repo scan (usage: /init [notes])',
    cron: 'Manage scheduled tasks (usage: /cron [subcommand])',
    suggestions: 'Review suggested automations (accept/dismiss) (usage: /suggestions [accept|dismiss N | catalog])',
    blueprint: 'Set up an automation from a blueprint template (usage: /blueprint [name] [slot=value ...])',
    curator: 'Background skill maintenance (status, run, pin, archive, list-archived) (usage: /curator [subcommand])',
    kanban: 'Multi-profile collaboration board (tasks, links, comments) (usage: /kanban [subcommand])',
    reload: 'Reload .env, MCP servers (mcp) or skills (skills) (usage: /reload [mcp|skills])',
    browser:
      'Connect browser tools to your live Chromium-family browser via CDP (usage: /browser [connect|disconnect|status])',
    plugins: 'List installed plugins and their status (usage: /plugins [update|auto-update [on|off]])',
    help:
      'Show available commands (/help skills lists skill commands, /help <text> filters) (usage: /help [<page>|skills|<filter>])',
    palette: 'Open the fuzzy command palette (also Ctrl+P)',
    restart: 'Gracefully restart the gateway after draining active runs',
    usage:
      'Show token usage and rate limits; `reset` redeems a banked Codex limit reset (usage: /usage [reset [--force]])',
    login: 'Sign in with a Nous account (keeps your connectors)',
    billing:
      'Your Nous balance and plan; `topup` adds credits, `upgrade` changes your plan (usage: /billing [topup|upgrade])',
    insights: 'Show usage insights and analytics (usage: /insights [days])',
    platforms:
      "Show messaging platform status; pause or resume a failing platform's reconnects (usage: /platforms [list|pause <name>|resume <name>])",
    copy: 'Copy the last assistant response to clipboard (usage: /copy [number])',
    paste: 'Attach clipboard image from your clipboard',
    image: 'Attach a local image file for your next prompt (usage: /image <path>)',
    update: 'Update Hermes Agent to the latest version',
    version: 'Show Hermes Agent version',
    debug:
      'Debug report (versions, config keys, error counts; no log text): shows the privacy notice; /debug upload shares links (usage: /debug [upload|nous upload|local])',
    quit: 'Exit the CLI (use --delete to also remove session history) (usage: /quit [--delete])',
    logs: 'Show recent gateway log lines',
    mouse: 'Set mouse tracking preset [on|off|toggle|wheel|buttons|all]',
    // {0} is the old command name, {1} is its new form (both without the leading slash).
    retired: (old: string, next: string) => `\`/${old}\` is now \`/${next}\`.`
  }
}

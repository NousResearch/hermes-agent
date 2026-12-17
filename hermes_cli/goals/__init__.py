"""/goal: a standing objective the agent keeps working toward, judged after every turn.

- ``manager``: goal state and its persistence, the judge, completion gates and contracts, and
  ``GoalManager`` (the one object every surface drives, through ``hermes_cli.goal_command``).
- ``kanban_loop``: the kanban worker goal loop (a goal-mode worker driven turn by turn until it
  finishes its card), judged by ``manager``'s judge.
- ``portfolio``: tracked goals and ideas kept per profile without running anything
  (``hermes goals``); links chats but never drives their loops. Imported by module path.
- ``dossier``: a tracked goal's links to chats, reports, cards and jobs (owned vs linked, read
  live), progress kept apart from loop activity, briefings, and what retiring does to linked work.
  Imported by module path.
"""
from hermes_cli.goals.kanban_loop import (
    KANBAN_GOAL_CONTINUATION_TEMPLATE,
    KANBAN_GOAL_FINALIZE_TEMPLATE,
    run_kanban_goal_loop,
)
from hermes_cli.goals.manager import (
    BLOCKED_VERDICTS,
    CONTINUATION_PROMPT_TEMPLATE,
    CONTINUATION_PROMPT_WITH_CONTRACT_TEMPLATE,
    CONTINUATION_PROMPT_WITH_SUBGOALS_TEMPLATE,
    DEFAULT_JUDGE_TIMEOUT,
    DEFAULT_MAX_TURNS,
    DRAFT_CONTRACT_SYSTEM_PROMPT,
    GOAL_ALREADY_SEEN_KICK,
    GoalContract,
    GoalGate,
    GoalManager,
    GoalState,
    JUDGE_USER_PROMPT_TEMPLATE,
    JUDGE_USER_PROMPT_WITH_CONTRACT_TEMPLATE,
    JUDGE_USER_PROMPT_WITH_SUBGOALS_TEMPLATE,
    clear_goal,
    count_active_delegations,
    draft_contract,
    gather_background_processes,
    goal_kick_prompt,
    judge_goal,
    last_user_message_content,
    last_user_message_from_db,
    load_goal,
    migrate_goal_to_session,
    parse_contract,
    run_gate,
    save_goal,
)

__all__ = [
    "BLOCKED_VERDICTS",
    "CONTINUATION_PROMPT_TEMPLATE",
    "CONTINUATION_PROMPT_WITH_CONTRACT_TEMPLATE",
    "CONTINUATION_PROMPT_WITH_SUBGOALS_TEMPLATE",
    "DEFAULT_JUDGE_TIMEOUT",
    "DEFAULT_MAX_TURNS",
    "DRAFT_CONTRACT_SYSTEM_PROMPT",
    "GOAL_ALREADY_SEEN_KICK",
    "JUDGE_USER_PROMPT_TEMPLATE",
    "JUDGE_USER_PROMPT_WITH_CONTRACT_TEMPLATE",
    "JUDGE_USER_PROMPT_WITH_SUBGOALS_TEMPLATE",
    "KANBAN_GOAL_CONTINUATION_TEMPLATE",
    "KANBAN_GOAL_FINALIZE_TEMPLATE",
    "GoalContract",
    "GoalGate",
    "GoalManager",
    "GoalState",
    "clear_goal",
    "count_active_delegations",
    "draft_contract",
    "gather_background_processes",
    "goal_kick_prompt",
    "judge_goal",
    "last_user_message_content",
    "last_user_message_from_db",
    "load_goal",
    "migrate_goal_to_session",
    "parse_contract",
    "run_gate",
    "run_kanban_goal_loop",
    "save_goal",
]

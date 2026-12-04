"""Guard process-wide environment isolation for bundled platform plugins."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
# Comprehensions get their own scope, so their targets never shadow names in the enclosing function.
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
MUTATORS = {"update", "setdefault", "pop", "clear", "popitem", "__setitem__", "__delitem__", "__ior__"}


def environment_writes(source):
    writes = []

    def inspect_scope(scope, inherited):
        os_names, env_names, putenv_names, mutator_names = (set(names) for names in inherited)
        nodes = []

        def collect(node):
            if node is not scope and isinstance(node, SCOPES):
                return
            nodes.append(node)
            for child in ast.iter_child_nodes(node):
                collect(child)

        collect(scope)
        # Local bindings shadow inherited aliases, including arguments in nested functions.
        bound = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = scope.args
            bound.update(arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs))
            bound.update(arg.arg for arg in (args.vararg, args.kwarg) if arg)
        os_names.difference_update(bound)
        env_names.difference_update(bound)
        putenv_names.difference_update(bound)
        mutator_names.difference_update(bound)
        for node in nodes:
            if isinstance(node, ast.Import):
                os_names.update(alias.asname or alias.name for alias in node.names if alias.name == "os")
            elif isinstance(node, ast.ImportFrom) and node.module == "os":
                env_names.update(alias.asname or alias.name for alias in node.names if alias.name in {"environ", "environb"})
                putenv_names.update(alias.asname or alias.name for alias in node.names if alias.name in {"putenv", "unsetenv"})

        def is_env(node):
            return (isinstance(node, ast.Name) and node.id in env_names) or (
                isinstance(node, ast.Attribute) and node.attr in {"environ", "environb"}
                and isinstance(node.value, ast.Name) and node.value.id in os_names
            )

        def is_putenv(node):
            return (isinstance(node, ast.Name) and node.id in putenv_names) or (
                isinstance(node, ast.Attribute) and node.attr in {"putenv", "unsetenv"}
                and isinstance(node.value, ast.Name) and node.value.id in os_names
            )

        def is_mutator(node):
            return (isinstance(node, ast.Name) and node.id in mutator_names) or (
                isinstance(node, ast.Attribute) and node.attr in MUTATORS and is_env(node.value)
            )

        # Follow simple local aliases without propagating bindings between scopes.
        for _ in nodes:
            before = (len(env_names), len(putenv_names), len(mutator_names))
            for node in nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names = {target.id for target in targets if isinstance(target, ast.Name)}
                    if is_env(node.value):
                        env_names.update(names)
                    if is_putenv(node.value):
                        putenv_names.update(names)
                    if is_mutator(node.value):
                        mutator_names.update(names)
            if before == (len(env_names), len(putenv_names), len(mutator_names)):
                break

        def is_env_target(node):
            if isinstance(node, ast.Subscript):
                return is_env(node.value)
            if isinstance(node, (ast.Tuple, ast.List)):
                return any(is_env_target(item) for item in node.elts)
            return isinstance(node, ast.Attribute) and is_env(node)

        for node in nodes:
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            elif isinstance(node, ast.Delete):
                targets = node.targets
            if any(is_env_target(target) for target in targets) or (
                isinstance(node, ast.AugAssign) and is_env(node.target)
            ):
                writes.append(node)
            if isinstance(node, ast.Call) and (
                is_putenv(node.func) or is_mutator(node.func)
            ):
                writes.append(node)

        bindings = (os_names, env_names, putenv_names, mutator_names)
        for node in ast.iter_child_nodes(scope):
            inspect_children(node, bindings)

    def inspect_children(node, bindings):
        if isinstance(node, SCOPES):
            inspect_scope(node, bindings)
        else:
            for child in ast.iter_child_nodes(node):
                inspect_children(child, bindings)

    inspect_scope(ast.parse(source), (set(), set(), set(), set()))
    return writes


def test_platform_plugins_do_not_mutate_process_environment():
    """Platform plugins must not mutate process-wide environment state."""
    assert not environment_writes('import os as system\nfrom os import environ as env\nx = system.environ.get("X")\ny = env["Y"]')
    for statement in (
        'env["X"] = "1"', 'del env["X"]', 'env |= {"X": "1"}',
        'env.update({"X": "1"})', 'env.setdefault("X", "1")', 'env.pop("X")',
        'env.clear()', 'env.popitem()', 'env.__setitem__("X", "1")',
        'env.__delitem__("X")', 'env.__ior__({"X": "1"})',
        'system.putenv("X", "1")', 'unset("X")',
    ):
        assert environment_writes('import os as system\nfrom os import unsetenv as unset\nenv = system.environ\n' + statement), statement

    assert environment_writes('import os\nenv = os.environb\nenv[b"X"] = b"1"')
    assert environment_writes('from os import environb as env\ndel env[b"X"]')
    assert environment_writes('import os\nset_env = os.putenv\nset_env("X", "1")')
    assert environment_writes('import os\nupdate = os.environb.update\nupdate({b"X": b"1"})')
    assert not environment_writes(
        'import os\ndef first():\n    env = os.environ\ndef second(env):\n    env["X"] = "1"'
    )
    assert environment_writes(
        'from os import environ as env\ndef configure():\n    [env for env in []]\n    env["X"] = "1"'
    )
    assert not environment_writes(
        'import os\nenv = os.environ\ndef configure(env):\n    env["X"] = "1"'
    )

    # Existing OAuthlib compatibility switch: allow this assignment once, not its whole function.
    baseline = ast.dump(ast.parse('os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"').body[0], include_attributes=False)
    violations = []
    baseline_count = 0
    paths = sorted((ROOT / "plugins/platforms").rglob("*.py"))
    assert paths, "No platform plugin modules found"
    for path in paths:
        for node in environment_writes(path.read_text(encoding="utf-8")):
            if path.relative_to(ROOT).as_posix() == "plugins/platforms/google_chat/oauth.py" and ast.dump(node, include_attributes=False) == baseline:
                baseline_count += 1
                if baseline_count == 1:
                    continue
            violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "Platform plugins mutate process environment: " + ", ".join(violations)

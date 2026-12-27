"""Run with python -m evals.runtime_request_benchmark on each revision."""

from statistics import median
from timeit import repeat

from agent.prompt_caching import apply_anthropic_cache_control
from tools.schema_sanitizer import sanitize_tool_schemas


def main():
    parts = [{"type": "image", "source": {"data": "x" * 100}} for _ in range(50)]
    messages = [{"role": "user", "content": parts + [{"type": "text", "text": "describe"}]}]
    tools = [
        {"type": "function", "function": {"name": f"tool_{i}", "parameters": {
            "type": "object",
            "properties": {
                "some key": {"type": "string"},
                "nested": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["some key"],
        }}}
        for i in range(50)
    ]
    for name, run in (
        ("markers", lambda: apply_anthropic_cache_control(messages, cache_ttl="5m")),
        ("schemas", lambda: sanitize_tool_schemas(tools)),
    ):
        run()
        samples = repeat(run, repeat=7, number=100)
        print(f"{name} median {median(samples) * 10_000:.2f} us/call")


if __name__ == "__main__":
    main()

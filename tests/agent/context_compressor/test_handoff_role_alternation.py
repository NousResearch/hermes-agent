"""The compaction handoff row must never create a provider-visible duplicate turn.

Compaction picks the handoff's role to alternate against the rows it sits between; these tests
pin the boundary shapes where a standalone row would land next to a same-role row instead.
"""

from unittest.mock import patch, MagicMock

from agent.context_compressor import ContextCompressor, COMPRESSED_SUMMARY_METADATA_KEY
from agent.context_compressor_window import _template_visible_role


class TestHandoffRoleAgainstHeadCollision:
    """The forced-user layout (#58753) pins the handoff row to role=user. If the
    protected head already ends on a user row, a standalone user handoff row makes
    two consecutive user turns for the provider — so the handoff has to fold into
    the adjacent user row instead of standing on its own."""

    IMAGE_USER = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}

    @staticmethod
    def _compress(msgs, protect_first_n, protect_last_n, summary="summary text"):
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = summary
        with patch("agent.context_compressor.get_model_context_length", return_value=100000), \
                patch("agent.context_compressor.call_llm", return_value=resp):
            c = ContextCompressor(model="test", quiet_mode=True,
                                  protect_first_n=protect_first_n,
                                  protect_last_n=protect_last_n)
            return c.compress([dict(m) for m in msgs])

    @classmethod
    def _visible_roles(cls, msgs):
        return [r for r in (_template_visible_role(m) for m in msgs) if r is not None]

    def test_forced_user_handoff_after_textless_user_head_row_does_not_duplicate_user(self):
        """Head ends on an image-only user row; the tail opens on an assistant row.

        No user row with text survives the head+tail, so the zero-user-turn guard
        pins the handoff to role=user — directly behind the head's user row.
        """
        msgs = [
            {"role": "system", "content": "system prompt"},
            dict(self.IMAGE_USER),                                   # head (ends on user)
            {"role": "assistant", "content": "a1 word word word"},    # compressed
            {"role": "user", "content": "u2 word word word"},         # compressed
            {"role": "assistant", "content": "a3 word word word"},    # compressed
            {"role": "user", "content": "u4 word word word"},         # compressed
            {"role": "assistant", "content": "a5 word word word"},    # tail start
            {"role": "user", "content": [                            # tail (image only)
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]},
            {"role": "assistant", "content": "a7 word word word"},   # tail
        ]
        out = self._compress(msgs, protect_first_n=1, protect_last_n=1)

        assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out), "handoff missing"
        roles = self._visible_roles(out)
        dupes = [i for i in range(1, len(roles)) if roles[i] == roles[i - 1]]
        assert not dupes, f"consecutive visible {roles} — provider rejects non-alternating roles"
        # The zero-user-turn guard still holds: a user row with text must exist.
        assert any(
            m.get("role") == "user" and str(m.get("content") or "").strip()
            or (m.get("role") == "user" and isinstance(m.get("content"), list)
                and any(str(p.get("text", "")).strip() for p in m["content"]
                        if isinstance(p, dict)))
            for m in out
        ), "a text-bearing user row must survive for OpenAI-compatible backends (#58753)"

    def test_handoff_never_breaks_visible_alternation_across_boundary_shapes(self):
        """Every head-end x tail-start combination keeps provider-visible alternation."""
        head_shapes = {
            "user_text": [{"role": "user", "content": "head text"}],
            "user_image": [dict(self.IMAGE_USER)],
            "assistant": [{"role": "assistant", "content": "head answer"}],
            "assistant_tool_calls": [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "h1", "type": "function",
                     "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "h1", "content": "head tool out"}],
        }
        tail_shapes = {
            "user": [{"role": "user", "content": "tail ask"}],
            "user_image": [dict(self.IMAGE_USER)],
            "assistant": [{"role": "assistant", "content": "tail answer"}],
            "assistant_tool_calls": [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "t1", "type": "function",
                     "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "tail tool out"}],
        }

        def visible_last(rows):
            for row in reversed(rows):
                role = _template_visible_role(row)
                if role and role != "system":
                    return role
            return None

        def visible_first(rows):
            for row in rows:
                role = _template_visible_role(row)
                if role:
                    return role
            return None

        def build(head_rows, tail_rows, user_mode, n):
            """Alternating filler between head and tail, so the INPUT is valid: any
            duplicate in the output was introduced by compaction."""
            rows = [{"role": "system", "content": "system prompt"}] + [dict(r) for r in head_rows]
            first_tail = visible_first(tail_rows)
            guard = 0
            while len(rows) < 10 or (first_tail is not None and visible_last(rows) == first_tail):
                want = "user" if visible_last(rows) in ("assistant", None, "system") else "assistant"
                if want == "user":
                    rows.append(dict(self.IMAGE_USER) if user_mode == "image"
                                else {"role": "user", "content": f"middle ask {n}"})
                else:
                    rows.append({"role": "assistant", "content": f"middle answer {n}"})
                n += 1
                guard += 1
                assert guard < 20, "filler loop failed to alternate"
            return rows + [dict(r) for r in tail_rows]

        failures, produced, structural = [], [], []
        for head_name, head_rows in head_shapes.items():
            for tail_name, tail_rows in tail_shapes.items():
                for user_mode in ("text", "image"):
                    msgs = build(head_rows, tail_rows, user_mode, len(produced))
                    base = [i for i in range(1, len(msgs))
                            if (_template_visible_role(msgs[i - 1]) is not None
                                and _template_visible_role(msgs[i - 1])
                                == _template_visible_role(msgs[i]))]
                    assert not base, f"test bug: input itself is non-alternating: {msgs}"
                    out = self._compress(msgs, protect_first_n=len(head_rows),
                                         protect_last_n=len(tail_rows))
                    if not any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out):
                        continue  # nothing assembled a handoff for this shape
                    produced.append((head_name, tail_name, user_mode))
                    roles = self._visible_roles(out)
                    for i in range(1, len(out)):
                        prev_role, role = (_template_visible_role(out[i - 1]),
                                           _template_visible_role(out[i]))
                        if prev_role is None or prev_role != role:
                            continue
                        shape = (head_name, tail_name, user_mode)
                        same_role_boundary = (visible_last(head_rows) is not None
                                              and visible_last(head_rows) == visible_first(tail_rows))
                        if same_role_boundary:
                            # The carried head and carried tail carry the same role, so dropping the
                            # window makes them adjacent whatever role the handoff takes. Separating
                            # them needs the two carried rows merged, not a role choice.
                            structural.append(shape)
                        elif (out[i - 1].get(COMPRESSED_SUMMARY_METADATA_KEY)
                                or out[i].get(COMPRESSED_SUMMARY_METADATA_KEY)):
                            failures.append((shape, "handoff row", roles))
                        else:
                            failures.append((shape, "carried rows", roles))
        assert len(produced) >= 8, (
            f"sweep became vacuous: only {len(produced)} shapes assembled a handoff {produced[:3]}")
        assert not failures, f"handoff broke visible alternation: {failures[:4]}"

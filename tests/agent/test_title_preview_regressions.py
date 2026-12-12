from unittest.mock import MagicMock, patch

import pytest

from agent import title_generator as tg
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.mark.parametrize("preview", [None, "   "])
def test_quoted_manual_attachment_is_not_titled(preview):
    opener = '@file:"my ' + 'a' * 1100 + '.txt"'
    assert not tg.is_titleable_user_message(opener)
    assert tg.derive_title(opener, preview) is None
    with patch.object(tg, '_auto_title_enabled', return_value=True), patch.object(tg, 'call_llm') as call:
        assert tg.generate_title(opener, title_preview=preview) is None
    call.assert_not_called()


@pytest.mark.parametrize("preview", ["@file:/tmp/report.pdf", '@folder:"my files":3',
                                      '@file:`one file.txt`\n@file:other.txt',
                                      '@file:report.pdf\n\n--- Attached Context ---\nfile content'])
def test_reference_only_preview_is_not_titled(tmp_path, preview):
    opener = '@file:/tmp/pasted-text.txt'
    assert not tg.is_titleable_user_message(opener, preview)
    db = storage_handle(tmp_path)
    seed_session(db, 'reference-preview', 'cli')
    with patch.object(tg, '_auto_title_enabled', return_value=True), \
         patch('agent.memory_provider.spawn_context_thread', return_value=MagicMock()) as spawn, \
         patch.object(tg, 'call_llm') as call:
        tg.maybe_auto_title(db, 'reference-preview', opener, [], title_preview=preview, persistence=db)
        assert tg.derive_title(opener, preview) is None
        assert tg.generate_title(opener, title_preview=preview) is None
    assert not db.sessions.get_title('reference-preview')
    spawn.assert_not_called()
    call.assert_not_called()
    assert not tg._is_real_user_turn({'role': 'user', 'content': opener,
                                      'display_metadata': {'title_preview': preview}})


def test_quoted_paste_preview_supplies_topic():
    opener = '@file:"my pasted text.txt"'
    preview = 'Quarterly incident analysis for the database migration'
    assert tg.build_title_input(opener, preview) == preview
    assert (tg.derive_title(opener, preview) or '').startswith('Quarterly incident analysis')
    assert tg._is_real_user_turn({'role': 'user', 'content': opener,
                                  'display_metadata': {'title_preview': preview}})
    response = MagicMock()
    response.choices[0].message.content = '{"title": "Database Incident Analysis"}'
    with patch.object(tg, '_auto_title_enabled', return_value=True), \
         patch.object(tg, 'call_llm', return_value=response) as call:
        assert tg.generate_title(opener, title_preview=preview) == 'Database Incident Analysis'
    assert preview in str(call.call_args)
    assert opener not in str(call.call_args)

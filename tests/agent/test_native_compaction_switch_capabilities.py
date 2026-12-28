from agent.compaction.native_compaction import resolve_native_compaction_capabilities


def test_trusted_destination_capabilities_are_explicitly_enabled():
    capabilities = resolve_native_compaction_capabilities(
        model="gpt-5.6",
        base_url="https://api.openai.com/v1",
    )

    assert capabilities == {"native_compaction": True}


def test_untrusted_destination_capabilities_are_explicitly_denied():
    capabilities = resolve_native_compaction_capabilities(
        model="gpt-5.6",
        base_url="https://openrouter.ai/api/v1",
    )

    assert capabilities == {"native_compaction": False}


def test_default_openai_destination_is_enabled_without_explicit_base_url():
    capabilities = resolve_native_compaction_capabilities(
        model="gpt-5.6",
        base_url="",
        provider="openai",
    )

    assert capabilities == {"native_compaction": True}

"""Azure Foundry setup should reuse saved credentials without displaying them."""

from unittest.mock import Mock

from hermes_cli import model_setup_flows_azure as azure


def test_saved_key_stays_out_of_summary_and_prompt(monkeypatch, capsys):
    saved = "Zq7marker-example"
    endpoint = "https://example.openai.azure.com/openai/v1"
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", saved)
    monkeypatch.setattr("hermes_cli.model_setup_flows_common.line_input", lambda _: endpoint)
    monkeypatch.setattr("builtins.input", lambda _: "1")
    prompt = Mock(return_value="")
    monkeypatch.setattr("hermes_cli.secret_prompt.masked_secret_prompt", prompt)
    detect = Mock(return_value=None)
    monkeypatch.setattr(azure, "_azure_detect_transport", detect)

    azure._model_flow_azure_foundry({})

    detect.assert_called_once_with(endpoint, saved, None, "")
    prompt.assert_called_once()
    captured = capsys.readouterr()
    assert "Current auth mode: API key" in captured.out
    prompt_text = prompt.call_args.args[0]
    assert "Enter to keep" in prompt_text
    assert saved[:8] not in captured.out + captured.err + prompt_text

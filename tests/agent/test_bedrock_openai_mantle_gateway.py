"""Bedrock Mantle's OpenAI route must honor a key_cmd bearer's own gateway endpoint, never
Amazon's real Mantle host (#149486). A plain AWS_BEARER_TOKEN_BEDROCK (AWS IAM Identity Center)
stays on the real regional Mantle host, as does unscoped SDK auth."""
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from agent import bedrock_adapter as b
from agent.secret_scope import set_secret_scope, reset_secret_scope, set_multiplex_context, reset_multiplex_context
from hermes_constants import set_hermes_home_override, reset_hermes_home_override, hermes_home_key


@contextmanager
def profile(home, values=None):
    h = set_hermes_home_override(home)
    s = set_secret_scope(values or {}, profile_home=home)
    m = set_multiplex_context(True)
    try:
        yield
    finally:
        reset_multiplex_context(m)
        reset_secret_scope(s)
        reset_hermes_home_override(h)


class BedrockOpenAIMantleGatewayTests(unittest.TestCase):
    def setUp(self):
        b.reset_client_cache()
        self.addCleanup(b.reset_client_cache)
        self.commands = {}
        self.enterContext(patch("hermes_cli.config.load_config_readonly", side_effect=self.load_config))

    def load_config(self):
        return {"providers": {"bedrock": {"key_cmd": self.commands.get(hermes_home_key(), "")}}}

    def test_unscoped_no_bearer_uses_real_mantle_host(self):
        self.assertEqual(b.bedrock_openai_runtime_base_url("us-east-1"), b.bedrock_openai_base_url("us-east-1"))

    def test_static_bearer_uses_real_mantle_host(self):
        with patch.dict("os.environ", {"AWS_BEARER_TOKEN_BEDROCK": "static-token"}):
            self.assertEqual(b.bedrock_openai_runtime_base_url("us-east-1"), b.bedrock_openai_base_url("us-east-1"))

    def test_key_cmd_bearer_without_gateway_endpoint_is_refused(self):
        with profile("/tmp/hermes-mantle-a", {}):
            self.commands[hermes_home_key()] = "mint-gateway-token"
            with self.assertRaises(RuntimeError):
                b.bedrock_openai_runtime_base_url("us-east-1")

    def test_key_cmd_bearer_uses_own_gateway_endpoint(self):
        with profile("/tmp/hermes-mantle-a", {"AWS_ENDPOINT_URL_BEDROCK_RUNTIME": "https://own-gateway.invalid/bedrock"}):
            self.commands[hermes_home_key()] = "mint-gateway-token"
            url = b.bedrock_openai_runtime_base_url("us-east-1")
        self.assertEqual(url, "https://own-gateway.invalid/bedrock")
        self.assertNotIn("bedrock-mantle", url)


if __name__ == "__main__":
    unittest.main()

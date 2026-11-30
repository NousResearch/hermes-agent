import importlib.util
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "plugin_api.py"
spec = importlib.util.spec_from_file_location("plugin_api", MODULE_PATH)
plugin_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin_api)


class AchievementEngineTests(unittest.TestCase):
    def test_tool_call_stats_detect_tool_names_and_errors(self):
        messages = [
            {"role": "assistant", "tool_calls": [{"function": {"name": "terminal"}}]},
            {"role": "tool", "tool_name": "terminal", "content": "Error: port 3000 already in use"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "web_search"}}]},
        ]

        stats = plugin_api.analyze_messages("s1", "Fix dev server", messages)

        self.assertEqual(stats["tool_call_count"], 2)
        self.assertEqual(stats["tool_names"], {"terminal", "web_search"})
        self.assertEqual(stats["error_count"], 1)
        self.assertIs(stats["port_conflict"], True)

    def test_tiered_achievement_reaches_highest_matching_tier(self):
        definition = {
            "id": "let_him_cook",
            "threshold_metric": "max_tool_calls_in_session",
            "tiers": [
                {"name": "Copper", "threshold": 10},
                {"name": "Silver", "threshold": 25},
                {"name": "Gold", "threshold": 50},
            ],
        }
        aggregate = {"max_tool_calls_in_session": 28}

        result = plugin_api.evaluate_tiered(definition, aggregate)

        self.assertIs(result["unlocked"], True)
        self.assertEqual(result["tier"], "Silver")
        self.assertEqual(result["progress"], 28)
        self.assertEqual(result["next_tier"], "Gold")

    def test_tiered_achievement_can_be_discovered_without_unlocking(self):
        definition = {
            "id": "terminal_goblin",
            "threshold_metric": "total_terminal_calls",
            "tiers": [{"name": "Copper", "threshold": 50}],
        }
        aggregate = {"total_terminal_calls": 12}

        result = plugin_api.evaluate_tiered(definition, aggregate)

        self.assertIs(result["unlocked"], False)
        self.assertIs(result["discovered"], True)
        self.assertEqual(result["state"], "discovered")
        self.assertEqual(result["progress"], 12)
        self.assertEqual(result["next_threshold"], 50)

    def test_finished_rescan_keeps_persisted_unlock_when_live_metric_shrinks(self):
        definition = {
            "id": "durable_unlock",
            "name": "Durable Unlock",
            "threshold_metric": "total_terminal_calls",
            "tiers": [{"name": "Copper", "threshold": 40}],
        }
        with TemporaryDirectory() as data_dir, patch.object(plugin_api, "ACHIEVEMENTS", [definition]), patch.object(plugin_api, "_data_dir", return_value=Path(data_dir)), patch.object(plugin_api, "get_hermes_home", return_value=Path(data_dir)):
            unlocked = plugin_api._compute_from_scan({"aggregate": {"total_terminal_calls": 40}, "sessions": []})
            rescanned = plugin_api._compute_from_scan({"aggregate": {"total_terminal_calls": 39}, "sessions": []})
            partial = plugin_api._compute_from_scan({"aggregate": {"total_terminal_calls": 39}, "sessions": []}, is_partial=True)
            persisted = plugin_api.load_state()["unlocks"]

        self.assertTrue(unlocked["achievements"][0]["unlocked"])
        self.assertTrue(rescanned["achievements"][0]["unlocked"])
        self.assertEqual(rescanned["achievements"][0]["state"], "unlocked")
        # In-flight snapshots are published to the cache during rescans: the floor applies there too.
        self.assertTrue(partial["achievements"][0]["unlocked"])
        self.assertEqual(partial["unlocked_count"], 1)
        self.assertEqual(list(persisted), ["durable_unlock"])

    def test_secret_achievement_stays_hidden_without_progress(self):
        definition = {
            "id": "permission_denied_any_percent",
            "name": "Permission Denied Any%",
            "secret": True,
            "requirements": [{"metric": "permission_denied_events", "gte": 3}],
        }
        aggregate = {"permission_denied_events": 0}

        result = plugin_api.evaluate_requirements(definition, aggregate)
        display = plugin_api.display_achievement({**definition, **result})

        self.assertEqual(result["state"], "secret")
        self.assertEqual(display["name"], "???")
        self.assertNotIn("Permission", display["description"])

    def test_multi_condition_unlock_requires_all_requirements(self):
        definition = {
            "id": "full_send",
            "requirements": [
                {"metric": "max_terminal_calls_in_session", "gte": 10},
                {"metric": "max_file_tool_calls_in_session", "gte": 5},
                {"metric": "max_web_calls_in_session", "gte": 2},
            ],
        }

        partial = plugin_api.evaluate_requirements(definition, {
            "max_terminal_calls_in_session": 12,
            "max_file_tool_calls_in_session": 2,
            "max_web_calls_in_session": 0,
        })
        complete = plugin_api.evaluate_requirements(definition, {
            "max_terminal_calls_in_session": 12,
            "max_file_tool_calls_in_session": 6,
            "max_web_calls_in_session": 2,
        })

        self.assertEqual(partial["state"], "discovered")
        self.assertIs(partial["unlocked"], False)
        self.assertLess(partial["progress_pct"], 100)
        self.assertEqual(complete["state"], "unlocked")
        self.assertIs(complete["unlocked"], True)

    def test_catalog_has_60_plus_unique_achievements(self):
        ids = [achievement["id"] for achievement in plugin_api.ACHIEVEMENTS]
        self.assertGreaterEqual(len(ids), 60)
        self.assertEqual(len(ids), len(set(ids)))

    def test_model_provider_metrics_are_aggregated(self):
        sessions = [
            {"model_names": {"openai/gpt-5", "anthropic/claude-sonnet-4"}},
            {"model_names": {"google/gemini-pro", "mistral/large"}},
            {"model_names": {"qwen/qwen3"}},
        ]

        aggregate = plugin_api.aggregate_stats(sessions)

        self.assertEqual(aggregate["distinct_model_count"], 5)
        self.assertEqual(aggregate["distinct_provider_count"], 5)
        result = plugin_api.evaluate_definition(
            next(a for a in plugin_api.ACHIEVEMENTS if a["id"] == "five_model_flight"),
            aggregate,
        )
        self.assertEqual(result["state"], "unlocked")
        self.assertEqual(result["tier"], "Copper")

    def test_removed_noisy_achievements_are_not_in_catalog(self):
        ids = {achievement["id"] for achievement in plugin_api.ACHIEVEMENTS}
        self.assertNotIn("fallback_pilot", ids)
        self.assertNotIn("browser_sleuth", ids)
        self.assertNotIn("release_ritualist", ids)

    def test_open_weights_pilgrim_counts_only_local_model_metadata(self):
        aggregate_mentions_only = plugin_api.aggregate_stats([
            {"model_names": {"openai/gpt-5"}, "local_model_events": 999},
        ])
        aggregate_local_chat = plugin_api.aggregate_stats([
            {"model_names": {"openai/gpt-5"}},
            {"model_names": {"ollama/llama3"}},
        ])
        definition = next(a for a in plugin_api.ACHIEVEMENTS if a["id"] == "open_weights_pilgrim")

        self.assertEqual(aggregate_mentions_only["local_model_chat_sessions"], 0)
        self.assertEqual(plugin_api.evaluate_definition(definition, aggregate_mentions_only)["state"], "discovered")
        self.assertEqual(aggregate_local_chat["local_model_chat_sessions"], 1)
        self.assertEqual(plugin_api.evaluate_definition(definition, aggregate_local_chat)["state"], "unlocked")

    def test_config_surgeon_ignores_generic_config_mentions(self):
        stats = plugin_api.analyze_messages("s1", "Config talk", [{"content": "config config configuration not configured"}])
        self.assertEqual(stats["config_events"], 0)
        stats = plugin_api.analyze_messages("s2", "Real config", [{"content": "edited config.yaml, manifest.json, and .env.local"}])
        self.assertGreaterEqual(stats["config_events"], 3)

    def test_dashboard_card_hover_does_not_move_click_target(self):
        style_css = (
            Path(__file__).resolve().parents[1]
            / "dashboard"
            / "dist"
            / "style.css"
        ).read_text(encoding="utf-8-sig")

        hover_rule = next(
            line for line in style_css.splitlines() if line.startswith(".ha-card:hover")
        )
        self.assertNotIn("transform:", hover_rule)
        self.assertIn("border-color: var(--ha-tier)", hover_rule)
        self.assertIn("box-shadow:", hover_rule)


if __name__ == "__main__":
    unittest.main()


class CompactionScanTests(unittest.TestCase):
    def test_scan_stats_survive_compaction_and_v1_checkpoint_is_rescanned(self):
        """#112273: compaction archives the active rows (active=0, compacted=1); the scan must
        keep counting them, and a schema-1 (active-only) checkpoint must not be reused."""
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        with TemporaryDirectory() as tmp, patch.object(plugin_api, "_data_dir", return_value=Path(tmp) / "data"), patch.object(plugin_api, "get_hermes_home", return_value=Path(tmp)), patch.dict(os.environ, {"HERMES_HOME": tmp}):
            (Path(tmp) / "data").mkdir()  # the real _data_dir() creates it; _write_json no longer does
            with open_persistence(profile_scope(home=Path(tmp))) as store:
                store.sessions.create(NewSession(session_id="s1", source="cli", model="m"))
                for i in range(20):
                    store.messages.append("s1", NewMessage(role="assistant", content=None, tool_calls=({"function": {"name": f"tool_{i}", "arguments": "{}"}},)))
                    store.messages.append("s1", NewMessage(role="tool", content="ok", tool_name=f"tool_{i}"))
                store.messages.compact("s1", [NewMessage(role="user", content="[summary]")])
            # A schema-1 (active-only) checkpoint for this session must be ignored, not reused.
            stale = {"fingerprint": None, "stats": {"tool_call_count": 0}}
            plugin_api._write_json(plugin_api.CHECKPOINT_FILE, {"schema_version": 1, "generated_at": 1, "sessions": {"s1": stale}})
            scan = plugin_api.scan_sessions()

        self.assertEqual(scan["aggregate"]["max_distinct_tools_in_session"], 20)
        self.assertEqual(scan["scan_meta"]["sessions_reused"], 0)

    def test_profile_helpers_resolve_and_reject(self):
        # Root home: profiles live under <home>/profiles.
        with TemporaryDirectory() as tmp, patch.object(plugin_api, "get_hermes_home", return_value=Path(tmp)):
            (Path(tmp) / "profiles" / "god").mkdir(parents=True)
            self.assertEqual(plugin_api._profile_dir("god"), Path(tmp) / "profiles" / "god")
            self.assertEqual(plugin_api._profile_tag("god"), ".god")
            self.assertIsNone(plugin_api._profile_dir("ghost"))  # no such profile home
            self.assertIsNone(plugin_api._profile_dir("../escape"))  # unsafe name
            self.assertIsNone(plugin_api._profile_dir(None))  # None = current scope
            self.assertEqual(plugin_api._profile_tag(None), "")
        # A profile-scoped serving home resolves siblings beside itself.
        with TemporaryDirectory() as tmp, patch.object(plugin_api, "get_hermes_home", return_value=Path(tmp) / "profiles" / "god"):
            (Path(tmp) / "profiles" / "fckimi").mkdir(parents=True)
            self.assertEqual(plugin_api._profiles_root(), Path(tmp) / "profiles")
            self.assertEqual(plugin_api._profile_dir("fckimi"), Path(tmp) / "profiles" / "fckimi")

    def test_profile_scan_targets_named_profile_and_keeps_data_files_separate(self):
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        with TemporaryDirectory() as tmp, patch.object(plugin_api, "_data_dir", return_value=Path(tmp) / "data"), patch.object(plugin_api, "get_hermes_home", return_value=Path(tmp)), patch.dict(os.environ, {"HERMES_HOME": tmp}):
            (Path(tmp) / "data").mkdir()
            god_home = Path(tmp) / "profiles" / "god"
            god_home.mkdir(parents=True)
            # Seed a busy session ONLY in god's profile DB, a small one in the default scope.
            with open_persistence(profile_scope(home=god_home)) as store:
                store.sessions.create(NewSession(session_id="g1", source="cli", model="m"))
                for i in range(30):
                    store.messages.append("g1", NewMessage(role="assistant", content=None, tool_calls=({"function": {"name": f"tool_{i}", "arguments": "{}"}},)))
                    store.messages.append("g1", NewMessage(role="tool", content="ok", tool_name=f"tool_{i}"))
            with open_persistence(profile_scope(home=Path(tmp))) as store:
                store.sessions.create(NewSession(session_id="root1", source="cli", model="m"))
                store.messages.append("root1", NewMessage(role="assistant", content=None, tool_calls=({"function": {"name": "terminal", "arguments": "{}"}},)))
                store.messages.append("root1", NewMessage(role="tool", content="ok", tool_name="terminal"))
            scan = plugin_api.scan_sessions(profile="god")
            self.assertEqual(scan["aggregate"]["max_tool_calls_in_session"], 30)
            # The default scope's DB stays untouched and uses the unsuffixed files.
            plain = plugin_api.scan_sessions()
            self.assertEqual(plain["aggregate"]["max_tool_calls_in_session"], 1)
            self.assertTrue((Path(tmp) / "data" / "scan_checkpoint.god.json").exists())
            self.assertTrue((Path(tmp) / "data" / "scan_checkpoint.json").exists())
            computed = plugin_api._compute_from_scan(scan, is_partial=False, profile="god")
            cook = next(a for a in computed["achievements"] if a["id"] == "let_him_cook")
            self.assertEqual(cook["progress"], 30)  # god's aggregate drives the evaluation
            self.assertEqual(cook["state"], "discovered")  # 30 calls discover it; first tier needs 200
            self.assertTrue((Path(tmp) / "data" / "state.god.json").exists())
            self.assertFalse((Path(tmp) / "data" / "state.json").exists())
            self.assertEqual(plugin_api.load_state()["unlocks"], {})  # default unlocks untouched

    def test_evaluate_all_unknown_profile_returns_error_payload(self):
        with TemporaryDirectory() as tmp, patch.object(plugin_api, "_data_dir", return_value=Path(tmp) / "data"), patch.object(plugin_api, "get_hermes_home", return_value=Path(tmp)), patch.dict(os.environ, {"HERMES_HOME": tmp}):
            (Path(tmp) / "data").mkdir()
            data = plugin_api.evaluate_all(profile="ghost")
            self.assertIn("unknown profile", data.get("error") or "")
            self.assertGreater(len(data.get("achievements") or []), 0)  # structurally valid payload

    def test_memory_metrics_count_viking_family_and_split_writes(self):
        messages = [
            {"role": "assistant", "tool_calls": [{"function": {"name": "viking_remember"}}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "viking_search"}}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "viking_add_resource"}}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "memory"}}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "terminal"}}]},
        ]

        stats = plugin_api.analyze_messages("s1", "Memory work", messages)

        self.assertEqual(stats["memory_events"], 4)  # all Viking KB + memory tool events
        self.assertEqual(stats["memory_write_events"], 3)  # durable writes only: remember, add_resource, memory

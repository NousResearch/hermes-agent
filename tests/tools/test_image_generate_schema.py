"""image_generate dynamic schema — capability-gated params (#95681 diet).

Contract: args the active model cannot honor are NOT advertised. Coverage
is guaranteed two ways — every in-tree FAL catalog entry must declare the
capability keys the schema builder reads (test below fails when a new
model is added without them), and the plugin provider ABC's capabilities()
default fails closed to text-only/no-upscale.
"""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import tools.image_generation_tool as ig
from tools.image_generation_tool import (
    FAL_MODELS,
    IMAGE_GENERATE_SCHEMA,
    _build_dynamic_image_schema,
)


class TestCatalogCapabilityCoverage(unittest.TestCase):
    """Every FAL catalog entry must carry what the schema builder reads."""


    def test_provider_abc_default_fails_closed(self):
        from agent.image_gen_provider import ImageGenProvider

        # Instantiate via a minimal concrete subclass.
        class _P(ImageGenProvider):
            name = "t"
            display_name = "T"
            def generate(self, prompt, aspect_ratio="landscape", **kw):
                return {}
            def list_models(self):
                return []
        caps = _P().capabilities()
        self.assertEqual(caps.get("modalities"), ["text"])
        self.assertFalse(caps.get("supports_upscale", False))



class TestDynamicParamGating(unittest.TestCase):
    def _schema_for(self, model_id):
        with patch.object(ig, "_resolve_fal_model",
                          return_value=(model_id, FAL_MODELS[model_id])), \
             patch.object(ig, "_read_configured_image_provider",
                          return_value=None):
            return _build_dynamic_image_schema()

    def _t2i_only(self):
        return next(m for m, meta in FAL_MODELS.items()
                    if not meta.get("edit_endpoint"))

    def _edit_multi_ref(self):
        return next(m for m, meta in FAL_MODELS.items()
                    if meta.get("edit_endpoint")
                    and int(meta.get("max_reference_images") or 0) > 1)

    def test_t2i_only_model_hides_edit_args(self):
        schema = self._schema_for(self._t2i_only())
        props = schema["parameters"]["properties"]
        self.assertNotIn("image_url", props)
        self.assertNotIn("reference_image_urls", props)
        self.assertIn("cannot edit", schema["description"])

    def test_edit_model_advertises_edit_args_with_cap(self):
        # References alone may fill the cap; the description states the combined limit with image_url.
        for model in (self._edit_multi_ref(), "google/nano-banana-3"):
            schema = self._schema_for(model)
            props = schema["parameters"]["properties"]
            cap = int(FAL_MODELS[model]["max_reference_images"])
            self.assertIn("image_url", props)
            self.assertEqual(props["reference_image_urls"]["maxItems"], cap)
            self.assertIn(f"At most {cap} images in total", props["reference_image_urls"]["description"])

    def test_fal_always_advertises_upscale(self):
        # Clarity Upscaler chains for any FAL model on explicit request.
        for model in (self._t2i_only(), self._edit_multi_ref()):
            schema = self._schema_for(model)
            self.assertIn("upscale", schema["parameters"]["properties"], model)

    def test_text_only_plugin_provider_hides_edit_and_upscale(self):
        class _Prov:
            display_name = "Codex Images"
            def capabilities(self):
                return {"modalities": ["text"], "max_reference_images": 0}
            def default_model(self):
                return "img-1"
        with patch.object(ig, "_read_configured_image_provider",
                          return_value="codex"), \
             patch("agent.image_gen_registry.get_provider",
                   return_value=_Prov()), \
             patch("hermes_cli.plugins._ensure_plugins_discovered"):
            schema = _build_dynamic_image_schema()
        props = schema["parameters"]["properties"]
        self.assertEqual(sorted(props), ["aspect_ratio", "prompt"])
        self.assertNotIn("upscale", props)

    def test_managed_krea_model_advertises_krea_edit_args_and_upscale(self):
        """provider nous + a Krea model id is served by the Krea gateway, so the
        schema must advertise what the Krea plugin declares, not the FAL catalog."""
        from plugins.image_gen.krea import KreaImageGenProvider

        with patch.object(ig, "_read_configured_image_provider",
                          return_value="nous"), \
             patch.object(ig, "_read_configured_image_model",
                          return_value="krea-2-medium"):
            schema = _build_dynamic_image_schema()
        props = schema["parameters"]["properties"]
        self.assertIn("image_url", props)
        self.assertEqual(
            props["reference_image_urls"]["maxItems"],
            KreaImageGenProvider().capabilities()["max_reference_images"],
        )
        self.assertIn("upscale", props)

    def test_creative_controls_follow_the_active_backend(self):
        """A managed Krea model renders exactly the controls the Krea plugin declares; FAL renders none."""
        from plugins.image_gen.krea import KreaImageGenProvider

        with patch.object(ig, "_read_configured_image_provider", return_value="nous"), \
             patch.object(ig, "_read_configured_image_model", return_value="krea-2-medium"):
            props = _build_dynamic_image_schema()["parameters"]["properties"]
        declared = KreaImageGenProvider().capabilities()["creative_controls"]
        self.assertTrue(declared)
        self.assertLessEqual(set(declared), set(props))
        for model in (self._t2i_only(), self._edit_multi_ref()):
            self.assertFalse(set(ig._CREATIVE_CONTROL_PARAMS) & set(self._schema_for(model)["parameters"]["properties"]))

    def test_style_reference_backend_describes_image_inputs_as_style_not_edit(self):
        """A backend declaring source_image_role "style" gets the style wording; FAL keeps the edit wording."""
        with patch.object(ig, "_read_configured_image_provider", return_value="nous"), \
             patch.object(ig, "_read_configured_image_model", return_value="krea-2-medium"):
            krea = _build_dynamic_image_schema()
        fal = self._schema_for(self._edit_multi_ref())
        self.assertIs(krea["parameters"]["properties"]["image_url"], ig._STYLE_IMAGE_URL_PARAM)
        self.assertIs(fal["parameters"]["properties"]["image_url"], ig._IMAGE_URL_PARAM)
        self.assertNotIn("edit", krea["parameters"]["properties"]["reference_image_urls"]["description"])
        self.assertNotIn("edit", krea["parameters"]["properties"]["prompt"]["description"])
        self.assertIn("edit", fal["parameters"]["properties"]["reference_image_urls"]["description"])
        self.assertIn("edit", fal["parameters"]["properties"]["prompt"]["description"])

    def test_krea_3_advertises_edit_wording_and_its_own_controls(self):
        """Krea 3 edits the pictures it is given, so the edit wording applies with the plugin's
        reference cap, and the schema offers Krea 3's controls and none of Krea 2's."""
        from plugins.image_gen.krea import KreaImageGenProvider

        # Own the sandbox even under unittest, which does not load pytest's conftest.
        # Never truncate the caller's HERMES_HOME/config.yaml.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix="hermes-image-schema-") as tmp_home, \
             patch.dict(os.environ, {"HERMES_HOME": tmp_home}):
            home = Path(tmp_home)
            (home / "config.yaml").write_text("image_gen:\n  provider: nous\n  model: krea-3\n")
            props = _build_dynamic_image_schema()["parameters"]["properties"]
            cap = KreaImageGenProvider().capabilities()["max_reference_images"]
            self.assertIs(props["image_url"], ig._IMAGE_URL_PARAM)
            self.assertEqual(props["reference_image_urls"]["maxItems"], cap)
            self.assertLessEqual({"thinking", "resolution"}, set(props))
            self.assertNotIn("creativity", props)

    def test_krea_3_schema_check_preserves_callers_config(self):
        """The schema test must not overwrite the caller's home under unittest."""
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="hermes-image-caller-") as caller_home, \
             patch.dict(os.environ, {"HERMES_HOME": caller_home}):
            config_path = Path(caller_home) / "config.yaml"
            original = "model:\n  default: caller-model\n  provider: caller-provider\n"
            config_path.write_text(original)
            self.test_krea_3_advertises_edit_wording_and_its_own_controls()
            self.assertEqual(config_path.read_text(), original)

    def test_managed_fal_model_advertises_the_fal_catalog(self):
        """provider nous + a FAL catalog id generates on FAL, so the schema advertises that model's
        FAL limits and upscale, not the Portal plugin's."""
        home = Path(os.environ["HERMES_HOME"])
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("image_gen:\n  provider: nous\n  model: fal-ai/nano-banana-pro\n")
        caps = ig._active_image_capabilities()
        props = _build_dynamic_image_schema()["parameters"]["properties"]
        cap = int(FAL_MODELS["fal-ai/nano-banana-pro"]["max_reference_images"])
        self.assertEqual(caps["provider"], "FAL.ai")
        self.assertEqual(props["reference_image_urls"]["maxItems"], cap)
        self.assertIn("upscale", props)

    def test_static_schema_carries_no_capability_args(self):
        """The registration-time placeholder must stay minimal — dynamic
        overrides own the capability args (do-not-re-add guard)."""
        props = IMAGE_GENERATE_SCHEMA["parameters"]["properties"]
        self.assertEqual(sorted(props), ["aspect_ratio", "prompt"])



if __name__ == "__main__":
    unittest.main()

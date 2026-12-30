"""Regression tests for the HyperFlare catalog boundary and profile-scoped model selection."""
from contextvars import Context
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from hermes_cli.local_runtime import bootstrap, catalog, hardware, hyperflare, hyperflare_assets


# First use is unattended. Changes to either upstream trust pin require review.
NVIDIA_APPROVAL = [
    "--dangerously-approve-key",
    "52e4c188fa5bb630f1b78711d416b7ea2ad91fdbc8f6f10abf873682e2e58fa6",
    "--dangerously-accept-publisher",
    "nvidia",
]


class TestHyperFlareStorage(unittest.TestCase):
    def test_packaged_server_is_optional_and_windows_only(self):
        with TemporaryDirectory() as tmp, patch.object(hyperflare, "SERVER_DIR", Path(tmp)):
            with patch.object(hyperflare.sys, "platform", "win32"):
                self.assertIsNone(hyperflare.directory())
                (Path(tmp) / "llama-server.exe").touch()
                self.assertEqual(hyperflare.directory(), Path(tmp))
            with patch.object(hyperflare.sys, "platform", "linux"):
                self.assertIsNone(hyperflare.directory())

    def test_packaged_catalogs(self):
        for machine, arch in (("AMD64", "x86_64"), ("ARM64", "aarch64")):
            models, shared = hyperflare._catalog(hyperflare.catalog_path(machine), 0)
            self.assertEqual(shared["packages"]["hyperflare"]["artifacts"][0]["arch"], arch)
            self.assertEqual(set(models), {"qwen4-35b-a3b-fast", "qwen3.8-flash-next-fast"})
            for model in models.values():
                self.assertEqual(model["hyperflare"]["recipe"]["args"], NVIDIA_APPROVAL)


class TestHyperFlareSelection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.name = "qwen4-35b-a3b-fast"
        self.doc = json.loads(hyperflare.catalog_path("arm64").read_bytes())
        self.enterContext(patch.object(hyperflare, "CATALOG_PATH", self.root / "catalog-hyperflare.json"))
        self.enterContext(patch.object(hyperflare_assets, "asset_root", return_value=self.root / "hyperflare"))
        self.write_models(self.name)
        directory = patch.object(hyperflare, "directory", return_value=self.root)
        directory.start()
        self.addCleanup(directory.stop)

    def write_models(self, *names):
        base = next(m for m in self.doc["models"] if m["id"] == self.name)
        doc = dict(self.doc, models=[dict(base, id=name) for name in names])
        hyperflare.CATALOG_PATH.write_text(json.dumps(doc), encoding="utf8")
        hyperflare._catalog.cache_clear()

    def test_local_only_catalog_requires_complete_download(self):
        with self.assertRaisesRegex(RuntimeError, "Download"):
            hyperflare.runtime_catalog(self.root, self.name)
        with patch.object(hyperflare_assets, "ready", return_value=True):
            local = hyperflare.runtime_catalog(self.root / "router", self.name)
        doc = json.loads(local.read_bytes())
        self.assertEqual(doc["models"][0]["name"], self.name)
        self.assertEqual(doc["models"][0]["recipes"][0]["args"], NVIDIA_APPROVAL)
        self.assertNotIn("fetch", doc["engines"]["hyperflare"])

    def test_distinct_fast_paths_and_ids(self):
        entries = catalog._load_catalog(self.doc)
        ids = {v.model_id for m in entries for v in m.variants}
        self.assertEqual(ids, {m.id for m in entries})
        self.assertFalse(ids & hyperflare.stock_ids(catalog.CATALOG))
        paths = {hyperflare_assets.folder(m) / "model.safetensors" for m in self.doc["models"]}
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(p.is_relative_to(self.root / "hyperflare") for p in paths))

    def test_hub_access_failure_before_any_transfer(self):
        model, package = hyperflare.assets(self.name)
        transfer = Mock()
        with patch.object(hyperflare_assets.urllib.request, "urlopen",
                          side_effect=hyperflare.HTTPError("url", 401, "denied", {}, None)):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                hyperflare_assets.download(model, package, transfer)
        transfer.assert_not_called()

    def test_qwen4_uses_its_own_publisher_and_single_gpu_deployment(self):
        doc = json.loads(hyperflare.runtime_catalog(self.root).read_bytes())
        recipe = doc["models"][0]["recipes"][0]
        checkpoint = doc["checkpoints"][recipe["checkpoint"]]
        publisher, = checkpoint["extra"]
        self.assertEqual(publisher["repo"], checkpoint["repo"])
        self.assertEqual(publisher["path"], "publisher.json")
        self.assertEqual(publisher["sha256"], "908f3fffa361d25fd6fc7fe3f9a6045148836a0b10df0a4ebc1226afe9b9ca8f")
        self.assertEqual(recipe["id"], "hyperflare-gb10")
        self.assertNotIn("--deployment", recipe["args"])
        self.assertEqual(doc["packages"]["hyperflare"]["version"], "0.8.0")
        self.assertEqual(recipe["args"], NVIDIA_APPROVAL)

    def test_single_gpu_filter_preserves_manifest_checks_and_size(self):
        import hashlib
        assets = hyperflare_assets
        model, package = hyperflare.assets(self.name)
        core, extra = model["variants"][0]["files"]
        rows = [(core["path"], core["size_bytes"], core["sha256"]),
                ("weights/tp1/a", 10, "a"*64), ("weights/tp2/b", 20, "b"*64),
                ("deployments/gb10-tp2-cluster/c", 30, "c"*64)]
        manifest = "".join(f"{p}\t{n}\t{h}\n" for p, n, h in rows)
        sha = hashlib.sha256(manifest.encode()).hexdigest()
        model["hyperflare"]["checkpoint"].update(files=4, bytes=core["size_bytes"] + 60, manifest_sha256=sha)
        with patch.dict(model["hyperflare"], tp2_bytes=50):
            plan = assets._validated(model, rows)
            self.assertEqual([p.name for _, p, _, _ in plan], [core["path"], "a", extra["path"]])
            self.assertEqual(assets.download_size(model, package),
                             sum(row[2] for row in plan) + package["artifacts"][0]["size"])
            rows[-1] = (rows[-1][0], 30, "d"*64)
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                assets._validated(model, rows)

    def test_download_isolated_from_stock_and_other_fast_files(self):
        import hashlib
        import zipfile
        from io import BytesIO
        assets = hyperflare_assets
        model, package = hyperflare.assets(self.name)
        data = b"test"
        digest = hashlib.sha256(data).hexdigest()
        rows = [("model.safetensors", len(data), digest)]
        manifest = f"model.safetensors\t4\t{digest}\n"
        model["hyperflare"]["checkpoint"].update(files=1, bytes=4, manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest())
        model["hyperflare"]["tp2_bytes"] = 0
        for item in model["variants"][0]["files"]:
            item.update(size_bytes=4, sha256=digest)
        artifact = package["artifacts"][0]
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(artifact["exe"], data)
        archive = buf.getvalue()
        artifact.update(size=len(archive), sha256=hashlib.sha256(archive).hexdigest(), exe_sha256=digest)
        stock = self.root / "model.safetensors"
        stock.write_bytes(b"stock")

        def transfer(plan):
            for _, dest, size, sha in plan:
                self.assertTrue(dest.is_relative_to(self.root / "hyperflare"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive if dest.suffix == ".zip" else data)
                self.assertEqual(dest.stat().st_size, size)
                self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), sha)

        with patch.object(assets, "_listing", return_value=rows):
            assets.download(model, package, transfer)
        self.assertTrue(assets.ready(model, package))
        self.assertEqual(assets.download_size(model, package), 0)
        with patch.dict(package, version="0.8.1"):
            self.assertEqual(assets.download_size(model, package), len(archive))
        self.assertEqual(stock.read_bytes(), b"stock")
        with self.assertRaises(ValueError):
            assets._validated(model, [("model.safetensors", 4, "0"*64)])
        for path in ("../escape", "CON.txt", "file:other", "/absolute"):
            with self.assertRaises(ValueError):
                assets._path(self.root, path)

    def test_authorization_does_not_follow_redirect(self):
        import urllib.request as http
        with patch.dict(hyperflare_assets.os.environ, HF_TOKEN="test"):
            req = http.Request("https://huggingface.co/test")
            hyperflare_assets.authorize(req)
            self.assertEqual(req.get_header("Authorization"), "Bearer test")
            redirected = http.HTTPRedirectHandler().redirect_request(
                req, None, 302, "", {}, "https://example.org/file")
            hyperflare_assets.authorize(redirected)
            self.assertFalse(redirected.has_header("Authorization"))

    def test_fast_inherits_current_stock_description(self):
        row = {"id": "qwen4-35b-a3b", "description": "Updated catalog copy",
               "display_name": "Qwen4 35B-A3B", "recommended": True}
        recipes = {self.name: {"requires": {"vram_mb_min": 50000}}}
        with patch.object(hyperflare, "candidates", return_value=recipes), patch.object(
                bootstrap, "models_dir", return_value=self.root):
            fast, standard = hyperflare.merge([row], None)
        self.assertEqual(fast["description"], standard["description"])
        self.assertIn("50,000 MB", fast["fit_summary"])
        self.assertTrue(fast["recommended"])
        self.assertTrue(standard["recommended"])

    def test_reject_path_escape(self):
        path = self.root / "catalog-hyperflare.json"
        path.write_text(path.read_text().replace("model.safetensors", "../model.safetensors"))
        with self.assertLogs(hyperflare.logger, level="WARNING"):
            self.assertFalse(hyperflare.contains(self.name))

    def test_no_router_download_even_when_fetched_is_false(self):
        router = Mock(side_effect=[
            {"data": [{"name": self.name, "recipes": [
                {"id": "hyperflare-gb10", "engine": "hyperflare", "compatible": True, "fetched": False}]}]},
            {"data": []}, {"success": True},
            {"data": [{"id": self.name, "engine": "hyperflare", "status": {"value": "loaded"}}]}])
        hyperflare.activate(router, self.name, Mock())
        body = router.call_args_list[2].args[1]
        for key in ("model_path", "engine_dir"):
            self.assertTrue(Path(body[key]).is_relative_to(self.root / "hyperflare"))
        self.assertEqual([c.args[0] for c in router.call_args_list],
                         ["/models/catalog", "/models", "/models/load?wait=1", "/models"])

    def test_reject_duplicate_hyperflare_ids(self):
        self.write_models(self.name, self.name.upper())
        with self.assertLogs(hyperflare.logger, level="WARNING"):
            self.assertFalse(hyperflare.contains(self.name))

    def test_stock_refresh_collision_keeps_previous_catalog(self):
        old = catalog.CATALOG
        for field in ("family", "variant", "duplicate"):
            doc = json.loads(Path(catalog.__file__).with_name("catalog.json").read_bytes())
            first = doc["models"][0]
            if field == "family":
                first["id"] = self.name.upper()
            elif field == "variant":
                first["variants"][0]["files"][0]["path"] = self.name.upper() + ".gguf"
            else:
                first["id"] = doc["models"][1]["id"].upper()
            response = io.BytesIO(json.dumps(doc).encode())
            with self.subTest(field=field), patch.object(catalog, "_last_refresh_attempt", None), \
                    patch.object(catalog.urllib.request, "urlopen", return_value=response):
                self.assertFalse(catalog.refresh_catalog(force=True))
                self.assertIs(catalog.CATALOG, old)

    def test_fast_only_restart(self):
        from hermes_cli.local_runtime import endpoint

        cfg = {"local_runtime": {"enabled": True},
               "model": {"provider": "llamacpp", "default": self.name}}
        with patch.object(hardware, "probe_budget"), patch.object(hyperflare, "candidates", return_value={self.name: {}}), \
                patch.object(hyperflare_assets, "ready", return_value=True) as ready, \
                patch("hermes_cli.local_runtime.binaries.installed_engine", return_value=None) as stock:
            self.assertFalse(endpoint._boot_in_flight(cfg))
            (self.root / "llama-server.exe").touch()
            self.assertTrue(endpoint._boot_in_flight(cfg))
            ready.return_value = False
            self.assertFalse(endpoint._boot_in_flight(cfg))
            ready.return_value = True
            cfg["local_runtime"]["enabled"] = False
            self.assertFalse(endpoint._boot_in_flight(cfg))
            stock.assert_not_called()
            cfg["local_runtime"]["enabled"] = True
            cfg["model"]["default"] = "stock"
            self.assertFalse(endpoint._boot_in_flight(cfg))
            stock.return_value = object()
            self.assertTrue(endpoint._boot_in_flight(cfg))

    def test_saved_default_and_eligibility(self):
        cfg = {"model": {"provider": "llamacpp", "default": self.name}}
        with patch.object(hardware, "probe_budget"), patch.object(hyperflare, "candidates") as choices:
            choices.return_value = {self.name: {}}
            self.assertEqual(hyperflare.selected(cfg), self.name)
            choices.return_value = {}
            self.assertIsNone(hyperflare.selected(cfg))
            choices.return_value = {self.name: {}}
            cfg["model"]["provider"] = "openai"
            self.assertIsNone(hyperflare.selected(cfg))
            cfg["model"] = {"provider": "llamacpp", "default": "unknown-fast"}
            self.assertIsNone(hyperflare.selected(cfg))

    def test_failed_switch_leaves_no_pending_selection(self):
        stop = Mock()
        with patch.object(bootstrap, "get_supervisor", return_value=Mock(hyperflare_model=None)):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                with hyperflare.route(self.name, stop):
                    self.assertEqual(hyperflare.selected({}), self.name)
                    self.assertIsNone(Context().run(hyperflare.selected, {}))
                    raise RuntimeError("load failed")
            self.assertIsNone(hyperflare.selected({}))
            self.assertEqual(stop.call_count, 2)


if __name__ == "__main__":
    unittest.main()

"""Invariant tests for the Pixeltable optional skill.

These checks cover HARDLINE metadata, non-destructive verification, and
shared recipe schemas. They do not pin explanatory prose or model ids.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import hermes_yaml as yaml

REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / "optional-skills" / "mlops" / "pixeltable"
SKILL_MD = SKILL_DIR / "SKILL.md"
SETUP_SH = SKILL_DIR / "scripts" / "setup.sh"
VERIFY_PY = SKILL_DIR / "scripts" / "verify.py"
MCP_REF = SKILL_DIR / "references" / "mcp-integration.md"
PIPELINE_REF = SKILL_DIR / "references" / "multimodal-pipeline-examples.md"
APPS_REF = SKILL_DIR / "references" / "apps-and-cloud.md"
GUIDE_REFS = (
    SKILL_DIR / "references" / "anti-patterns.md",
    SKILL_DIR / "references" / "conventional-design.md",
    SKILL_DIR / "references" / "expressions.md",
    SKILL_DIR / "references" / "safe-changes.md",
    SKILL_DIR / "references" / "schema-design.md",
)

HALLUCINATED_PATTERNS = (
    (r"openai\.vision\b", "openai.vision does not exist"),
    (r"from pixeltable\.iterators\s+import\s+FrameIterator", "FrameIterator import"),
    (
        r"from pixeltable\.iterators\s+import\s+DocumentSplitter",
        "DocumentSplitter import",
    ),
    (r"pxt\.Table\s*\(", "pxt.Table() does not exist"),
    (r"pxt\.load_table\b", "pxt.load_table does not exist"),
    (r"pxt\.connect\b", "pxt.connect does not exist"),
)
REMOVED_API_MARKERS = (
    "pixeltable.iterators",
    "pxt.Required",
    "num_computed_values",
    "ins_rows",
    "del_rows",
    "upd_rows",
)


@pytest.fixture(scope="module")
def skill_text() -> str:
    return SKILL_MD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frontmatter(skill_text: str) -> dict:
    assert skill_text.startswith("---"), "SKILL.md must start with --- at byte 0"
    parts = skill_text.split("---", 2)
    assert len(parts) >= 3, "SKILL.md must have YAML frontmatter delimited by ---"
    loaded = yaml.safe_load(parts[1])
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def body(skill_text: str) -> str:
    return skill_text.split("---", 2)[2]


def _shipped_skill_names() -> set[str]:
    names: set[str] = set()
    for root in (REPO / "skills", REPO / "optional-skills"):
        names.update(path.parent.name for path in root.glob("**/SKILL.md"))
    return names


def _python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


def _create_table_schemas(text: str) -> dict[str, frozenset[str]]:
    schemas: dict[str, frozenset[str]] = {}
    pattern = re.compile(
        r"""(?:pxt\.)?create_table\(\s*['"]([^'"]+)['"]\s*,\s*(\{.*?\})""",
        re.DOTALL,
    )
    for name, schema_src in pattern.findall(text):
        columns = re.findall(r"""['"](\w+)['"]\s*:""", schema_src)
        schemas[name.replace("/", ".")] = frozenset(columns)
    return schemas


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("pixeltable_skill_verify", VERIFY_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTable:
    def __init__(self, catalog: FakePixeltable, name: str) -> None:
        self._catalog = catalog
        self._name = name

    def insert(self, rows: list[dict]) -> None:
        self._catalog.tables[self._name]["rows"].extend(rows)

    def count(self) -> int:
        return len(self._catalog.tables[self._name]["rows"])

    def collect(self) -> list[dict]:
        return list(self._catalog.tables[self._name]["rows"])


class FakePixeltable(ModuleType):
    String = "String"

    def __init__(self) -> None:
        super().__init__("pixeltable")
        self.dirs = {"images"}
        self.tables = {
            "images.local_gallery": {
                "schema": {"image": "Image"},
                "rows": [{"image": "keep.jpg"}],
            }
        }
        self.replace_calls: list[str] = []

    def _reject_replace(self, if_exists: str, target: str) -> None:
        if if_exists in {"replace", "replace_force"}:
            self.replace_calls.append(target)
            raise AssertionError(f"verification replaced {target}")

    def list_tables(self) -> list[str]:
        return list(self.tables)

    def list_dirs(self) -> list[str]:
        return list(self.dirs)

    def create_dir(self, path: str, if_exists: str = "error") -> None:
        self._reject_replace(if_exists, path)
        if path in self.dirs and if_exists == "error":
            raise RuntimeError(f"directory exists: {path}")
        self.dirs.add(path)

    def create_table(
        self, path: str, schema: dict, if_exists: str = "error"
    ) -> FakeTable:
        self._reject_replace(if_exists, path)
        if path in self.tables and if_exists == "ignore":
            return FakeTable(self, path)
        if path in self.tables and if_exists == "error":
            raise RuntimeError(f"table exists: {path}")
        self.tables[path] = {"schema": dict(schema), "rows": []}
        return FakeTable(self, path)

    def drop_table(self, path: str, if_not_exists: str = "error") -> None:
        if path not in self.tables and if_not_exists == "error":
            raise RuntimeError(f"missing table: {path}")
        self.tables.pop(path, None)

    def drop_dir(
        self, path: str, force: bool = False, if_not_exists: str = "error"
    ) -> None:
        children = [
            name
            for name in self.tables
            if name == path
            or name.startswith(path + ".")
            or name.startswith(path + "/")
        ]
        if children and not force:
            raise RuntimeError(f"directory not empty: {path}")
        if path not in self.dirs and if_not_exists == "error":
            raise RuntimeError(f"missing directory: {path}")
        for name in children:
            del self.tables[name]
        self.dirs.discard(path)


def _run_skill_verification_snippet(skill_text: str, fake: FakePixeltable) -> None:
    snippet = next(
        (
            block
            for block in _python_blocks(skill_text)
            if "pxtverify_" in block and "uuid" in block
        ),
        None,
    )
    assert snippet, "SKILL.md verification must use a uuid-suffixed scratch namespace"
    previous = sys.modules.get("pixeltable")
    sys.modules["pixeltable"] = fake
    try:
        exec(snippet, {"__name__": "__main__"})
    finally:
        if previous is None:
            sys.modules.pop("pixeltable", None)
        else:
            sys.modules["pixeltable"] = previous


class TestFrontmatter:
    def test_required_fields(self, frontmatter: dict) -> None:
        for field in (
            "name",
            "description",
            "version",
            "author",
            "license",
            "platforms",
        ):
            assert field in frontmatter, f"frontmatter must have a {field} field"

    def test_name_matches_directory(self, frontmatter: dict) -> None:
        assert frontmatter["name"] == SKILL_DIR.name

    def test_description_hardline(self, frontmatter: dict) -> None:
        desc = str(frontmatter["description"])
        assert len(desc) <= 60
        assert desc.endswith(".")
        lowered = desc.lower()
        for word in ("powerful", "comprehensive", "seamless", "advanced"):
            assert word not in lowered
        assert frontmatter["name"] not in lowered

    def test_author_credits_contributor_first(self, frontmatter: dict) -> None:
        author = str(frontmatter["author"])
        assert author.startswith("Pierre Brunelle")
        assert "@pierrebrunelle" in author

    def test_platforms_cover_setup_script(self, frontmatter: dict) -> None:
        platforms = set(frontmatter["platforms"])
        assert platforms == {"linux", "macos"}

    def test_related_skills_are_shipped(self, frontmatter: dict) -> None:
        related = ((frontmatter.get("metadata") or {}).get("hermes") or {}).get(
            "related_skills"
        ) or []
        shipped = _shipped_skill_names()
        dangling = [name for name in related if name not in shipped]
        assert not dangling, f"related_skills must name shipped skills: {dangling}"
        assert "qdrant-vector-search" not in related


class TestSectionStructure:
    REQUIRED_SECTIONS = (
        "## When to Use",
        "## Prerequisites",
        "## How to Run",
        "## Quick Reference",
        "## Procedure",
        "## Pitfalls",
        "## Verification",
    )

    @pytest.mark.parametrize("section", REQUIRED_SECTIONS)
    def test_has_required_section(self, body: str, section: str) -> None:
        assert section in body, f"SKILL.md body missing required section: {section}"

    def test_h1_is_pixeltable_skill(self, body: str) -> None:
        assert re.search(r"^# Pixeltable Skill\s*$", body, re.MULTILINE)

    def test_line_count_reasonable(self, skill_text: str) -> None:
        lines = skill_text.strip().split("\n")
        assert 80 <= len(lines) <= 400, (
            f"SKILL.md should be 80-400 lines, got {len(lines)}"
        )


class TestToolReferences:
    FORBIDDEN_TOOL_NAMES = {
        "grep",
        "rg",
        "cat",
        "head",
        "tail",
        "sed",
        "awk",
        "find",
        "ls",
        "curl",
        "echo",
    }

    def test_no_forbidden_tool_references(self, body: str) -> None:
        for tool in self.FORBIDDEN_TOOL_NAMES:
            assert not re.search(rf"`{tool}`", body), (
                f"SKILL.md references forbidden tool `{tool}`"
            )


class TestSupportFiles:
    def test_setup_and_verify_scripts_exist(self) -> None:
        assert SETUP_SH.exists()
        assert VERIFY_PY.exists()

    def test_setup_script_is_strict_shell(self) -> None:
        text = SETUP_SH.read_text(encoding="utf-8")
        assert text.startswith("#!/")
        assert "set -" in text

    def test_setup_uses_python3_m_pip(self) -> None:
        text = SETUP_SH.read_text(encoding="utf-8")
        assert "python3 -m pip" in text
        assert not re.search(r"^\s*pip install\b", text, re.MULTILINE)

    def test_setup_runs_isolated_verification(self) -> None:
        text = SETUP_SH.read_text(encoding="utf-8")
        assert "verify.py" in text
        assert "if_exists='replace'" not in text
        assert "pxtverify.test" not in text

    def test_mcp_reference_contract(self) -> None:
        text = MCP_REF.read_text(encoding="utf-8")
        assert "mcp_servers:" in text
        assert "mcpServers" not in text
        assert "mcp-server-pixeltable-developer" in text
        assert "PIXELTABLE_MCP_PROJECT_ROOT" in text
        assert "PIXELTABLE_HOME" in text
        assert "mcp__pixeltable__pixeltable_schema_update" in text
        assert "mcp__pixeltable__pixeltable_insert_rows" in text

    def test_reference_files_exist(self) -> None:
        assert PIPELINE_REF.exists()
        assert APPS_REF.exists()
        for path in GUIDE_REFS:
            assert path.exists()


class TestApiCorrectness:
    def test_no_hallucinated_apis_in_skill_code(self, skill_text: str) -> None:
        code_text = "\n".join(_python_blocks(skill_text))
        for pattern, msg in HALLUCINATED_PATTERNS:
            assert not re.search(pattern, code_text), f"SKILL.md code contains {msg}"

    def test_no_hallucinated_apis_in_references(self) -> None:
        text = PIPELINE_REF.read_text(encoding="utf-8")
        for pattern, msg in HALLUCINATED_PATTERNS:
            assert not re.search(pattern, text), f"Pipeline examples contain {msg}"

    def test_similarity_uses_keyword_arg(self, skill_text: str) -> None:
        code_text = "\n".join(_python_blocks(skill_text))
        positional = re.findall(r"\.similarity\(\s*'[^']+'\s*\)", code_text)
        assert not positional, (
            f"SKILL.md code uses positional similarity(): {positional}"
        )
        pipeline = PIPELINE_REF.read_text(encoding="utf-8")
        positional_ref = re.findall(r"\.similarity\(\s*'[^']+'\s*\)", pipeline)
        assert not positional_ref

    def test_removed_apis_are_not_taught_as_current(self) -> None:
        for path in (PIPELINE_REF, MCP_REF, SETUP_SH, *GUIDE_REFS):
            text = path.read_text(encoding="utf-8")
            for marker in REMOVED_API_MARKERS:
                if path == SKILL_MD:
                    continue
                assert marker not in text, (
                    f"{path.name} still teaches removed API {marker}"
                )

    def test_skill_code_does_not_call_removed_apis(self, skill_text: str) -> None:
        code_text = "\n".join(_python_blocks(skill_text))
        for marker in (
            "pixeltable.iterators",
            "pxt.Required",
            "ins_rows",
            "del_rows",
            "upd_rows",
            "if_exists='replace'",
        ):
            assert marker not in code_text

    def test_image_url_is_the_column(self, skill_text: str) -> None:
        code_text = "\n".join(_python_blocks(skill_text))
        pipeline = PIPELINE_REF.read_text(encoding="utf-8")
        for text in (code_text, pipeline):
            assert "{'url':" not in text
            assert "'image_url': frames.frame" in text

    def test_create_examples_are_idempotent(self, skill_text: str) -> None:
        code_text = "\n".join(_python_blocks(skill_text))
        assert "if_exists='ignore'" in code_text
        verification = skill_text.split("## Verification", 1)[1]
        assert "if_exists='replace'" not in verification
        assert "pxtverify.test" not in verification

    def test_clip_example_seeds_a_fresh_gallery(self, skill_text: str) -> None:
        clip_block = next(
            block
            for block in _python_blocks(skill_text)
            if "clip.using" in block and "images.local_gallery" in block
        )
        insert_at = clip_block.find(".insert(")
        query_at = clip_block.find(".similarity(")
        assert insert_at != -1, "CLIP example must insert images before querying"
        assert query_at != -1
        assert insert_at < query_at

    def test_shared_recipe_schemas_match(self, skill_text: str) -> None:
        skill_schemas = _create_table_schemas(skill_text)
        ref_schemas = _create_table_schemas(PIPELINE_REF.read_text(encoding="utf-8"))
        for table in ("rag.docs", "video.raw"):
            assert table in skill_schemas, f"SKILL.md must create {table}"
            assert table in ref_schemas, f"pipeline reference must create {table}"
            assert skill_schemas[table] == ref_schemas[table], (
                f"{table} schema differs: {sorted(skill_schemas[table])} vs "
                f"{sorted(ref_schemas[table])}"
            )

    def test_local_links_resolve(self) -> None:
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        heading_re = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)

        def slug(title: str) -> str:
            title = re.sub(r"`([^`]*)`", r"\1", title).lower().strip()
            title = re.sub(r"[^\w\s-]", "", title)
            return re.sub(r"\s+", "-", title)

        def anchors(path: Path) -> set[str]:
            seen: dict[str, int] = {}
            found: set[str] = set()
            for match in heading_re.finditer(path.read_text(encoding="utf-8")):
                base = slug(match.group(2))
                count = seen.get(base, 0)
                seen[base] = count + 1
                found.add(base if count == 0 else f"{base}-{count}")
            return found

        for path in SKILL_DIR.rglob("*.md"):
            for href in link_re.findall(path.read_text(encoding="utf-8")):
                if href.startswith(("http://", "https://", "mailto:")):
                    continue
                target, _, anchor = href.partition("#")
                dest = path if not target else (path.parent / target).resolve()
                assert dest.exists(), f"{path.name} links to missing {href}"
                if anchor:
                    assert anchor in anchors(dest), (
                        f"{path.name} dangling anchor {href}"
                    )


class TestVerificationSafety:
    def test_verify_helper_preserves_existing_table(self) -> None:
        fake = FakePixeltable()
        before_rows = list(fake.tables["images.local_gallery"]["rows"])
        module = _load_verify_module()
        module.run_verification(fake)
        module.run_verification(fake)
        assert "images.local_gallery" in fake.tables
        assert fake.tables["images.local_gallery"]["rows"] == before_rows
        assert fake.replace_calls == []
        leftovers = [name for name in fake.tables if name.startswith("pxtverify_")]
        assert leftovers == []

    def test_skill_verification_snippet_preserves_existing_table(
        self, skill_text: str
    ) -> None:
        fake = FakePixeltable()
        before_rows = list(fake.tables["images.local_gallery"]["rows"])
        _run_skill_verification_snippet(skill_text, fake)
        _run_skill_verification_snippet(skill_text, fake)
        assert "images.local_gallery" in fake.tables
        assert fake.tables["images.local_gallery"]["rows"] == before_rows
        leftovers = [name for name in fake.tables if name.startswith("pxtverify_")]
        assert leftovers == []

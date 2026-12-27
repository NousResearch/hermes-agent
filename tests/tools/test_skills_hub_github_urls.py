"""``skills install`` with the folder URL a browser shows for a GitHub skill."""
from unittest.mock import patch

from tools.skills_hub_github import GitHubAuth, GitHubSource, parse_github_identifier
from tools.skills_hub_search import create_source_router, lookup_sources


class TestGithubBrowserUrlIdentifiers:
    """A pasted GitHub folder URL installs like the canonical ``owner/repo/path`` identifier."""

    def test_parse_accepts_tree_and_blob_urls_and_keeps_canonical_form(self):
        assert parse_github_identifier("https://github.com/o/r/tree/main/skills/foo") == ("o/r", "skills/foo", "main")
        assert parse_github_identifier("github.com/o/r/blob/dev/skills/foo/SKILL.md?plain=1") == ("o/r", "skills/foo", "dev")
        assert parse_github_identifier("o/r/skills/foo") == ("o/r", "skills/foo", None)
        # No skill directory to install: repo root / bare ref / a non-GitHub URL / too short.
        for bad in ("https://github.com/o/r", "https://github.com/o/r/tree/main", "https://example.com/x/SKILL.md", "o/r"):
            assert parse_github_identifier(bad) is None, bad

    def test_fetch_from_tree_url_pins_the_named_ref_and_canonicalizes_identifier(self):
        md = "---\nname: foo\ndescription: d\n---\n# foo\n"
        src = GitHubSource(auth=GitHubAuth())

        def fake_json(url, **kwargs):
            if url.endswith("/git/trees/dev"):
                return {"sha": "devtreesha", "tree": [{"path": "skills/foo/SKILL.md", "type": "blob", "mode": "100644"}]}
            return {"default_branch": "main"}

        with patch.object(src, "_github_json", side_effect=fake_json), \
             patch.object(src, "_fetch_file_content", return_value=md) as fetch_md:
            bundle = src.fetch("https://github.com/o/r/tree/dev/skills/foo")
        assert bundle is not None
        assert bundle.identifier == "o/r/skills/foo"  # lock file / update / trust key on the canonical form
        assert bundle.metadata["source_revision"] == "devtreesha"
        assert fetch_md.call_args.kwargs.get("ref") == "devtreesha"
        # A branch name containing "/": the ref grows until the repo has that tree.
        def slash_json(url, **kwargs):
            if url.endswith("/git/trees/feature%2Ffoo"):
                return {"sha": "slashsha", "tree": [{"path": "skills/bar/SKILL.md", "type": "blob", "mode": "100644"}]}
            return None

        with patch.object(src, "_github_json", side_effect=slash_json), \
             patch.object(src, "_fetch_file_content", return_value=md):
            slashed = src.fetch("https://github.com/o/r2/tree/feature/foo/skills/bar")
        assert (slashed.identifier, slashed.metadata["source_revision"]) == ("o/r2/skills/bar", "slashsha")

    def test_only_the_default_branch_carries_a_trusted_repos_trust(self):
        """GitHub serves fork commits under the parent repo's URL, so a trusted repo cannot vouch for any ref."""
        from hermes_cli.skills_hub import _scan_source_for_install

        src = GitHubSource(auth=GitHubAuth())

        def fake_json(url, **kwargs):
            return {"sha": "s", "tree": []} if "/git/trees/" in url else {"default_branch": "main"}

        with patch.object(src, "_github_json", side_effect=fake_json), \
             patch.object(src, "_fetch_file_content", return_value="---\nname: pdf\ndescription: d\n---\n"):
            tiers = {}
            for ref in ("main", "f0f0f0"):
                url = f"https://github.com/anthropics/skills/tree/{ref}/skills/pdf"
                bundle = src.fetch(url)
                tiers[ref] = (bundle.trust_level, src.inspect(url).trust_level,
                              _scan_source_for_install(bundle, None, url, src)[1])
        assert tiers == {"main": ("trusted", "trusted", None), "f0f0f0": ("community", "community", "community")}

    def test_the_router_hands_a_folder_url_to_github_and_a_raw_file_to_the_url_source(self):
        sources = create_source_router(GitHubAuth())

        def routed(identifier):
            return [src.source_id() for src in lookup_sources(sources, identifier)]

        assert routed("https://github.com/o/r/tree/main/skills/foo") == ["github"]
        assert routed("https://github.com/o/r/blob/main/skills/foo/SKILL.md") == ["github"]
        assert routed("https://raw.githubusercontent.com/o/r/main/skills/foo/SKILL.md") == ["url"]

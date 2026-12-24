# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Release hygiene, configuration, and ecosystem metadata verification tests."""
from __future__ import annotations

import importlib
import json
import os
import py_compile
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_AUTHOR = "TrevSpacer"
EXPECTED_REPO_URL = "https://github.com/TrevSpacer/tt-flux3-1p150"
EXPECTED_LICENSE_URL = f"{EXPECTED_REPO_URL}/blob/main/LICENSE"
LICENSE_SPDX_ID = "Apache-2.0"
OLD_LICENSE_ID = "NoAnthropic"
SOURCE_HEADER_SUFFIXES = frozenset({".py", ".cpp", ".hpp", ".h", ".sh"})
FORBIDDEN_LICENSE_TYPOS = (
    "determining the weights, appropriateness",
    "accept support, acceptance, or indemnity",
)
ALLOWED_AFFILIATIONS = frozenset({"community", "affiliated", "official"})
FORBIDDEN_PATTERNS = {
    "private_home_path": re.compile(r"/home/(?:tt0[12]|trevspacer)\b"),
    "private_mount": re.compile(r"/mnt/tt0[12]"),
    "private_lan_ip": re.compile(r"\b192\.168\.\d+\.\d+\b"),
    "token_like": re.compile(r"\b(?:hf|ghp)_[A-Za-z0-9]{12,}\b"),
}
TEXT_SUFFIXES = frozenset({".py", ".md", ".json", ".yaml", ".yml", ".toml", ".cff"})


class ReleaseHygieneTests(unittest.TestCase):
    def test_config_env_overrides(self) -> None:
        old_env = {
            k: os.environ.get(k)
            for k in ("FLUX3_MODEL_DIR", "FLUX3_PUP_DIR", "FLUX3_PUP_CACHE", "FLUX3_PORT")
        }
        try:
            os.environ["FLUX3_MODEL_DIR"] = "/tmp/custom-f3"
            os.environ["FLUX3_PUP_DIR"] = "/tmp/custom-pup"
            os.environ["FLUX3_PUP_CACHE"] = "/tmp/custom-cache"
            os.environ["FLUX3_PORT"] = "9123"
            sys.path.insert(0, str(REPO_ROOT))
            import tt_flux3.config as cfg

            cfg = importlib.reload(cfg)
            self.assertEqual(cfg.DEFAULT_MODEL_DIR, "/tmp/custom-f3")
            self.assertEqual(cfg.DEFAULT_PUP_DIR, "/tmp/custom-pup")
            self.assertEqual(cfg.DEFAULT_PUP_CACHE, "/tmp/custom-cache")
            self.assertEqual(cfg.DEFAULT_SERVER_PORT, 9123)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_all_python_files_compile(self) -> None:
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 25)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_zero_private_paths_ips_or_secrets(self) -> None:
        findings = []
        for p in sorted(REPO_ROOT.rglob("*")):
            if not p.is_file() or p.suffix not in TEXT_SUFFIXES:
                continue
            if p.name == Path(__file__).name or ".git" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for label, pat in FORBIDDEN_PATTERNS.items():
                for m in pat.findall(text):
                    findings.append(f"{p.relative_to(REPO_ROOT)} [{label}]: {m}")
        self.assertEqual(findings, [], "Leaked local/private data:\n" + "\n".join(findings))

    def test_tt_awesome_entry_schema(self) -> None:
        entry_path = REPO_ROOT / "community" / "tt-awesome" / "tt-flux3-1p150.json"
        data = json.loads(entry_path.read_text(encoding="utf-8"))
        self.assertEqual(data["id"], entry_path.stem)
        self.assertIn(data["affiliation"], ALLOWED_AFFILIATIONS)
        self.assertEqual(data["affiliation"], "community")
        self.assertEqual(data["author"], EXPECTED_AUTHOR)
        self.assertEqual(data["categories"][0], "ai-models")
        self.assertIn("blackhole", data["hardware"])
        urls = [link["url"] for link in data["links"]]
        self.assertIn(EXPECTED_REPO_URL, urls)

    def test_attribution_files_present(self) -> None:
        for rel in ("LICENSE", "NOTICE", "CITATION.cff", "README.md", "pyproject.toml"):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            self.assertIn(EXPECTED_AUTHOR, p.read_text(encoding="utf-8"))

    def test_license_is_apache_and_metadata_consistent(self) -> None:
        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        normalized_license = " ".join(license_text.split())
        self.assertIn("Apache License Version 2.0, January 2004", normalized_license)
        self.assertIn("END OF TERMS AND CONDITIONS", normalized_license)
        self.assertNotIn("Anthropic", license_text)
        for typo in FORBIDDEN_LICENSE_TYPOS:
            self.assertNotIn(typo, normalized_license)

        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('license = { file = "LICENSE" }', pyproject_text)
        self.assertIn('"License :: OSI Approved :: Apache Software License"', pyproject_text)

        citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("license: Apache-2.0", citation_text)

        notice_text = " ".join((REPO_ROOT / "NOTICE").read_text(encoding="utf-8").split())
        self.assertIn("licensed under the Apache License, Version 2.0", notice_text)

        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("[Apache-2.0](LICENSE)", readme_text)

        hf_bundle = REPO_ROOT / "community" / "hf-bundle"
        hf_readme = (hf_bundle / "README.md").read_text(encoding="utf-8")
        self.assertIn("license: apache-2.0", hf_readme)
        hf_yaml = (hf_bundle / "tt-model.yaml").read_text(encoding="utf-8")
        self.assertIn(f"license: {LICENSE_SPDX_ID}", hf_yaml)
        self.assertIn(f"license_url: {EXPECTED_LICENSE_URL}", hf_yaml)

        for text in (notice_text, readme_text, pyproject_text, citation_text, hf_readme, hf_yaml):
            self.assertNotIn(OLD_LICENSE_ID, text)

        for src_path in sorted(REPO_ROOT.rglob("*")):
            if ".git" in src_path.parts or not src_path.is_file():
                continue
            if src_path.suffix not in SOURCE_HEADER_SUFFIXES:
                continue
            head = "\n".join(src_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:6])
            self.assertIn(
                f"SPDX-License-Identifier: {LICENSE_SPDX_ID}",
                head,
                f"Missing SPDX header in {src_path.relative_to(REPO_ROOT)}",
            )


if __name__ == "__main__":
    unittest.main()

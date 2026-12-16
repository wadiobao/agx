#!/usr/bin/env python3
"""Unit and integration tests for Auto-Role Pipeline (`pipeline_roles.py` & `mcp_relay_agent.py`)."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mcp_relay_agent as mra  # noqa: E402
import pipeline_roles  # noqa: E402


def _load_hook_module(script_path: Path):
    """Load generated pre_invocation.py as a module for direct helper testing."""
    spec = importlib.util.spec_from_file_location("agx_pre_invocation_test", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAutoRolePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.agx_home = self.tmp_dir / "agx_home"
        self.agx_home.mkdir(parents=True, exist_ok=True)
        self._old_agx_home = os.environ.get("AGX_HOME")
        os.environ["AGX_HOME"] = str(self.agx_home)

        self.plugin_dir = self.tmp_dir / "plugin_out"
        mra.materialize_antigravity_plugin(self.plugin_dir, state={})
        self.hook_script = self.plugin_dir / "scripts" / "pre_invocation.py"
        self.entry_script = self.plugin_dir / "scripts" / "mcp_entry.py"
        self.hook_mod = _load_hook_module(self.hook_script)

    def tearDown(self) -> None:
        if self._old_agx_home is None:
            os.environ.pop("AGX_HOME", None)
        else:
            os.environ["AGX_HOME"] = self._old_agx_home
        self._tmp.cleanup()

    def _run_hook(self, payload: dict) -> dict:
        env = os.environ.copy()
        env["AGX_HOME"] = str(self.agx_home)
        proc = subprocess.run(
            [sys.executable, "-B", str(self.hook_script)],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=10,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    def test_generated_scripts_parse_cleanly(self) -> None:
        ast.parse(self.hook_script.read_text(encoding="utf-8"), filename="pre_invocation.py")
        ast.parse(self.entry_script.read_text(encoding="utf-8"), filename="mcp_entry.py")

    def test_plugin_structure_and_agx_role_agent(self) -> None:
        role_md = self.plugin_dir / "agents" / "agx-role.md"
        self.assertTrue(role_md.is_file())
        content = role_md.read_text(encoding="utf-8")
        self.assertIn("name: agx-role", content)
        self.assertIn("mainAgent: false", content)
        self.assertIn("subagent: true", content)
        self.assertIn("inheritMcp: true", content)
        self.assertIn("NEED_CONTEXT:", content)
        self.assertIn("persist_model", content)
        self.assertIn("agx_task_reply(user_confirmed=True)", content)

        hooks_cfg = json.loads((self.plugin_dir / "hooks.json").read_text(encoding="utf-8"))
        mcp_cfg = json.loads((self.plugin_dir / "mcp_config.json").read_text(encoding="utf-8"))
        expected_py = "python" if os.name == "nt" else "python3"
        self.assertEqual(mcp_cfg["mcpServers"]["gemini"]["command"], expected_py)
        self.assertTrue(
            hooks_cfg["gemini-web-subagent-relay"]["PreInvocation"][0]["command"].startswith(f"{expected_py} -B ")
        )

        global_pipeline = self.agx_home / "pipeline.json"
        self.assertTrue(global_pipeline.is_file())
        loaded = json.loads(global_pipeline.read_text(encoding="utf-8"))
        self.assertTrue(loaded["auto_route"])
        for role_name in ("scout", "architect", "debugger", "reviewer", "docs"):
            self.assertIn(role_name, loaded["roles"])

    def test_claude_code_install_creates_agx_role(self) -> None:
        claude_home = self.tmp_dir / ".claude"
        claude_json = self.tmp_dir / ".claude.json"
        mra.install_claude_code_agents(
            claude_home=claude_home,
            claude_json_path=claude_json,
            merge_mcp=False,
            state={},
        )
        role_md = claude_home / "agents" / "agx-role.md"
        self.assertTrue(role_md.is_file())
        text = role_md.read_text(encoding="utf-8")
        self.assertIn("name: agx-role", text)
        self.assertIn("model: haiku", text)
        self.assertIn("NEED_CONTEXT:", text)

    def test_merge_roles_override_disable_and_add_custom(self) -> None:
        global_roles = pipeline_roles.DEFAULT_PIPELINE_CONFIG["roles"]
        project_roles = {
            "scout": {"model": "neon", "effort": "medium"},
            "docs": {"enabled": False},
            "sql-auditor": {
                "enabled": True,
                "model": "carbon",
                "effort": "high",
                "when": "Kiểm tra migration SQL và query hiệu năng cao",
                "instruction": "Kiểm tra index, lock và SQL injection.",
            },
            "invalid-no-when": {"enabled": True, "model": "neon", "when": "   "},
        }
        merged = self.hook_mod._merge_roles(global_roles, project_roles)
        self.assertEqual(merged["scout"]["model"], "neon")
        self.assertEqual(merged["scout"]["effort"], "medium")
        self.assertIn("when", merged["scout"])
        self.assertNotIn("docs", merged)
        self.assertIn("sql-auditor", merged)
        self.assertEqual(merged["sql-auditor"]["model"], "carbon")
        self.assertNotIn("invalid-no-when", merged)

    def test_find_workspace_root_guards_non_repo_and_creates_in_repo(self) -> None:
        non_repo = self.tmp_dir / "plain_dir"
        non_repo.mkdir()
        self.assertIsNone(self.hook_mod._find_workspace_root({"workspaceRoot": str(non_repo)}))
        self.hook_mod._load_effective_pipeline(
            {"workspaceRoot": str(non_repo)},
            self.agx_home / "pipeline.json",
        )
        self.assertFalse((non_repo / ".agent").exists())

        repo = self.tmp_dir / "my_repo"
        (repo / ".git").mkdir(parents=True)
        nested = repo / "src" / "pkg"
        nested.mkdir(parents=True)
        found = self.hook_mod._find_workspace_root({"workspaceRoot": str(nested)})
        self.assertEqual(found, repo.resolve())

        self.hook_mod._load_effective_pipeline(
            {"workspaceRoot": str(nested)},
            self.agx_home / "pipeline.json",
        )
        proj_cfg_file = repo / ".agent" / "agx-model.json"
        self.assertTrue(proj_cfg_file.is_file())
        proj_cfg = json.loads(proj_cfg_file.read_text(encoding="utf-8"))
        self.assertTrue(proj_cfg["auto_route"])
        self.assertIn("architect", proj_cfg["roles"])

    def test_hook_auto_route_true_merges_project_config(self) -> None:
        repo = self.tmp_dir / "repo_active"
        (repo / ".agent").mkdir(parents=True)
        (repo / ".agent" / "agx-model.json").write_text(
            json.dumps(
                {
                    "auto_route": True,
                    "roles": {
                        "docs": {"enabled": False},
                        "scout": {"model": "neon", "effort": "high"},
                        "sql-auditor": {
                            "enabled": True,
                            "model": "carbon",
                            "effort": "max",
                            "when": "Review SQL schema and migrations",
                            "instruction": "Check lock safety and indexes.",
                        },
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        out = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "conv-auto-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Hãy thiết kế lại kiến trúc module thanh toán",
            }
        )
        msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("host_session_key=conv-auto-1", msg)
        self.assertIn("role_name=sql-auditor", msg)
        self.assertIn("role_name=scout | target_model=neon | target_effort=high", msg)
        self.assertNotIn("role_name=docs", msg)
        self.assertIn('invoke_subagent(TypeName="agx-role", Model="flash_lite"', msg)
        self.assertIn("c_xxx", msg)

        # Also verify Claude Code UserPromptSubmit output shape
        claude_out = self._run_hook(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "claude-sess-1",
                "cwd": str(repo),
                "prompt": "Review SQL migration",
            }
        )
        c_msg = claude_out["hookSpecificOutput"]["additionalContext"]
        self.assertIn("role_name=sql-auditor", c_msg)
        self.assertIn("host_session_key=claude-sess-1", c_msg)

    def test_hook_auto_route_false_returns_empty(self) -> None:
        repo = self.tmp_dir / "repo_off"
        (repo / ".agent").mkdir(parents=True)
        (repo / ".agent" / "agx-model.json").write_text(
            json.dumps({"auto_route": False}),
            encoding="utf-8",
        )
        out = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "conv-off-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Hello world",
            }
        )
        self.assertEqual(out, {})

    def test_hook_preserves_slash_and_active_relay(self) -> None:
        repo = self.tmp_dir / "repo_compat"
        (repo / ".git").mkdir(parents=True)

        # Case 1: /gemini-web-carbon slash command
        slash_out = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "conv-slash-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "/gemini-web-carbon phân tích giúp tôi",
            }
        )
        slash_msg = slash_out["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("[Gemini Web Selector Context]", slash_msg)
        self.assertNotIn("[AGX Auto-Role Pipeline ACTIVE", slash_msg)

        # Case 2: relay_enabled=True in mcp_relays/<key>.json
        relays_dir = self.agx_home / "mcp_relays"
        relays_dir.mkdir(parents=True, exist_ok=True)
        (relays_dir / "conv-relay-1.json").write_text(
            json.dumps({"relay_enabled": True, "model": "carbon", "effort": "max"}),
            encoding="utf-8",
        )
        relay_out = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "conv-relay-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Tiếp tục phân tích nhé",
            }
        )
        relay_msg = relay_out["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("[Gemini Web Subagent Relay ACTIVE", relay_msg)
        self.assertNotIn("[AGX Auto-Role Pipeline ACTIVE", relay_msg)

    def test_hook_malformed_project_json_falls_back_to_global(self) -> None:
        repo = self.tmp_dir / "repo_broken_json"
        (repo / ".agent").mkdir(parents=True)
        (repo / ".agent" / "agx-model.json").write_text("{ broken json !!!", encoding="utf-8")

        out = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "conv-fallback-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Kiểm tra bug concurrency",
            }
        )
        msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("[AGX Auto-Role Pipeline ACTIVE", msg)
        self.assertIn("role_name=debugger", msg)
        self.assertIn("role_name=architect", msg)

    def test_hook_skips_subagent_and_nonzero_invocation(self) -> None:
        repo = self.tmp_dir / "repo_sub"
        (repo / ".git").mkdir(parents=True)
        out_sub = self._run_hook(
            {
                "invocationNum": 0,
                "conversationId": "sub-1",
                "parentConversationId": "parent-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Do work",
            }
        )
        self.assertEqual(out_sub, {})

        out_inv = self._run_hook(
            {
                "invocationNum": 2,
                "conversationId": "main-1",
                "workspaceRoot": str(repo),
                "lastUserInput": "Do work",
            }
        )
        self.assertEqual(out_inv, {})


if __name__ == "__main__":
    unittest.main()

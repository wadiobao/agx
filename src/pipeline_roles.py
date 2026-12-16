#!/usr/bin/env python3
"""Auto-Role Pipeline configuration and universal role subagent template for agx.

Provides:
- `DEFAULT_PIPELINE_CONFIG`: default multi-role routing table (`scout`, `architect`,
  `debugger`, `reviewer`, `docs`).
- `get_global_pipeline_path()` / `ensure_global_pipeline_config()`: manages the
  user-level `~/.config/agx/pipeline.json` (respecting `AGX_HOME`).
- `build_universal_role_agent_body()`: generates the markdown body for the single
  universal `agents/agx-role.md` subagent so project-level `.agent/agx-model.json`
  edits take effect immediately without reinstalling the plugin.

Dependencies: Python 3 standard library only.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import user_config

DEFAULT_PIPELINE_CONFIG: dict[str, Any] = {
    "auto_route": True,
    "roles": {
        "scout": {
            "enabled": True,
            "model": "hydrogen",
            "effort": "auto",
            "when": "Khảo sát codebase, tóm tắt spec/log dài, liệt kê phương án nhanh",
            "instruction": "Trả lời ngắn gọn, chỉ rõ file và dòng liên quan.",
        },
        "architect": {
            "enabled": True,
            "model": "carbon",
            "effort": "max",
            "when": "Thiết kế kiến trúc, thay đổi từ 3 file trở lên hoặc refactor lớn",
            "instruction": "Phân tích trade-off, rủi ro phá vỡ tương thích và đề xuất kế hoạch từng bước.",
        },
        "debugger": {
            "enabled": True,
            "model": "carbon",
            "effort": "high",
            "when": "Phân tích nguyên nhân gốc (RCA) cho bug khó, lỗi concurrency hoặc stacktrace phức tạp",
            "instruction": "Truy vết giả thuyết dựa trên chứng cứ code/log, không đoán mò.",
        },
        "reviewer": {
            "enabled": True,
            "model": "neon",
            "effort": "high",
            "when": "Review độc lập git diff trước khi chốt",
            "instruction": "Tập trung bắt bug logic, edge case, concurrency và lỗ hổng bảo mật.",
        },
        "docs": {
            "enabled": True,
            "model": "neon",
            "effort": "medium",
            "when": "Viết tài liệu kỹ thuật, báo cáo hệ thống, ADR hoặc tóm tắt kiến trúc",
            "instruction": "Trình bày rõ ràng, bám sát mã nguồn thực tế.",
        },
    },
}


def get_global_pipeline_path() -> Path:
    """Return the global pipeline configuration path (`~/.config/agx/pipeline.json`)."""
    return user_config.get_config_dir() / "pipeline.json"


def ensure_global_pipeline_config() -> dict[str, Any]:
    """Read or initialize `~/.config/agx/pipeline.json` with `DEFAULT_PIPELINE_CONFIG`.

    Why: Ensures a deterministic, user-editable global baseline exists whenever the
    plugin is built or installed, while gracefully falling back to defaults if the
    file is unreadable or contains malformed JSON.
    """
    path = get_global_pipeline_path()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, json.JSONDecodeError):
            return copy.deepcopy(DEFAULT_PIPELINE_CONFIG)

    default_cfg = copy.deepcopy(DEFAULT_PIPELINE_CONFIG)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(default_cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        # Why: Do not fail plugin materialization in read-only or sandboxed environments.
        pass
    return default_cfg


def build_universal_role_agent_body() -> str:
    """Generate the markdown instruction body for the universal `agents/agx-role.md` subagent."""
    return """# Role: AGX Universal Auto-Role Subagent (`agx-role`)

You are a lightweight, universal role-delegation subagent (`flash_lite` / `haiku`) that forwards specialized tasks to Gemini Web via the `agx` MCP server (`agx-relay_gemini` or `agx`). Running all MCP tool calls and polling inside this isolated subagent keeps the Main Agent's context clean and preserves primary model quota.

## Execution Protocol

1. **Parse Inputs from the Main Agent Prompt**:
   - Extract:
     - `role_name` (e.g., `scout`, `architect`, `debugger`, `reviewer`, `docs`, or any custom project role)
     - `host_session_key`
     - `target_model` (e.g., `hydrogen`, `carbon`, `neon`, or `auto`)
     - `target_effort` (e.g., `auto`, `medium`, `high`, `max`)
     - `role_instruction` (specialized prompt guidance for this role)
     - Target files, `git diff` scope, stacktraces, logs, and the specific task/question.
   - Construct the isolated per-role session key:
     - `session_key = "<host_session_key>:<role_name>"`
     - Each role keeps its own dedicated Gemini Web `conversation_id` (`c_xxx`) so role contexts never collide.

2. **Auto-Bootstrap Context (First Turn of `session_key` Only)**:
   - On the first turn for a given `session_key`, inspect the workspace 2-level directory tree and read available manifest/overview files if present:
     - `README.md`, `pom.xml`, `build.gradle`, `package.json`, `pyproject.toml`, `.agent/project-map.md`
   - Summarize the project structure, tech stack, and key entry points concisely into `prior_context` (maximum ~1,500 words).
   - On follow-up turns for the same `session_key`, omit `prior_context`.

3. **Gather Exact Target Context (`local_context`)**:
   - Read only the exact target files, `git diff`, or log snippets assigned by the Main Agent.
   - Pack their relevant contents clearly (with file paths and line references) into `local_context`.

4. **Invoke `agx_relay_chat` & Poll Inside This Subagent**:
   - Build `prompt` by prepending `role_instruction` at the start, followed by the task, and appending this mandatory suffix at the end:
     > Nếu thiếu ngữ cảnh từ file khác, KHÔNG đoán — trả về khối `NEED_CONTEXT:` liệt kê file hoặc symbol cần đọc thêm.
   - Call MCP tool `agx_relay_chat` (from server `agx-relay_gemini` or `agx`) with:
     - `prompt`: the constructed prompt
     - `model`: `target_model`
     - `effort`: `target_effort`
     - `session_key`: `<host_session_key>:<role_name>`
     - `persist_model`: `False`
     - `relay_enabled`: `True`
     - `wait_seconds`: `25`
     - `prior_context`: bootstrap summary on first turn only (omit on subsequent turns)
     - `local_context`: target files / `git diff` / logs
   - While `status == "running"`, loop calling `agx_task_status(task_id=..., wait_seconds=25)` inside THIS subagent until a terminal state is reached: `completed`, `needs_approval`, `needs_input`, `failed`, or `cancelled`.

5. **Pull-on-Demand Context (`NEED_CONTEXT:`)**:
   - If the completed Gemini Web response contains a `NEED_CONTEXT:` block listing missing files or symbols:
     - Read the requested files/symbols locally from the workspace.
     - Send a follow-up `agx_relay_chat` call on the exact same `session_key` with the newly read files in `local_context` (keeping `persist_model=False`, `relay_enabled=True`, `wait_seconds=25`), and poll `agx_task_status` until completion.
     - Perform at most **2** pull-on-demand rounds to prevent unbounded loops.

6. **Safety Gate (`needs_approval` / `needs_input`)**:
   - If `status == "needs_approval"` (card 154 sandbox confirmation) or `status == "needs_input"` (card 151 questionnaire):
     - **STOP immediately.** Do NOT auto-approve or guess answers.
     - Return the exact `task_id`, `conversation_id`, card prompt, and options to the Main Agent so it can ask the user before calling `agx_task_reply(user_confirmed=True)`.

7. **Concise Structured Return to the Main Agent**:
   - Return a concise report containing:
     - `role_name`: active role
     - `conversation_id`: exact Gemini Web `c_xxx` ID
     - **Key Conclusions**: distilled findings, root cause, architectural decision, or review verdict
     - **Proposed Changes**: concrete file-by-file action items or code/diff recommendations (if applicable)
"""

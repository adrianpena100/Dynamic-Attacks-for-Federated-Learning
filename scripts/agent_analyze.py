#!/usr/bin/env python3
"""Ask a model to analyse stored results by calling read-only tools (scripts/agent_tools.py).

Nothing paid happens by default. Without `--live` the script only prints the tools the agent would get.

  python scripts/agent_analyze.py --db db/dynamic_fl.sqlite --question "How did multikrum do under fixed-alie?"          # dry run
  python scripts/agent_analyze.py --db db/dynamic_fl.sqlite --question "..." --live                                      # real model call

`--live` needs the `anthropic` package and ANTHROPIC_API_KEY (or a .env file next to the project). The model name comes from
--model or ANTHROPIC_MODEL. The agent loop itself (`run_agent`) takes any provider object with a `create(system, messages, tools)`
method that returns {"stop_reason", "content": [...]} so tests use a scripted fake instead of the network.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_tools import TOOL_SPECS, AgentTools  # noqa: E402

SYSTEM_PROMPT = (
    "You analyse federated-learning attack and defense experiment results by calling the provided tools. "
    "Report only what the tools return. Use cautious wording: 'candidate weakness', 'observed in N seed(s)', 'needs replication'. "
    "Never call a result novel or a confirmed vulnerability, and never invent citations; an empty knowledge-base result is not evidence of novelty. "
    "State the number of seeds, whether a matched clean baseline exists, and any caveats the tools report."
)


def run_agent(provider: Any, tools: AgentTools, question: str, max_steps: int = 8) -> Dict[str, Any]:
    """Tool-use loop. Returns {"answer", "steps", "tool_calls"}. Stops with an explicit message if max_steps is reached."""
    messages: List[dict] = [{"role": "user", "content": question}]
    calls: List[dict] = []
    for step in range(1, max_steps + 1):
        resp = provider.create(SYSTEM_PROMPT, messages, TOOL_SPECS)
        content = resp["content"]
        messages.append({"role": "assistant", "content": content})
        uses = [b for b in content if b.get("type") == "tool_use"]
        if not uses:
            text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
            return {"answer": text, "steps": step, "tool_calls": calls}
        results = []
        for u in uses:
            out = tools.call(u["name"], u.get("input") or {})
            calls.append({"tool": u["name"], "input": u.get("input"), "result_chars": len(out)})
            results.append({"type": "tool_result", "tool_use_id": u["id"], "content": out})
        messages.append({"role": "user", "content": results})
    return {"answer": f"[stopped after {max_steps} steps without a final answer]", "steps": max_steps, "tool_calls": calls}


class AnthropicProvider:
    """Thin wrapper over the Anthropic SDK. Imported lazily so the rest of the repo never needs the package or a key."""

    def __init__(self, model: str):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise SystemExit("--live needs the 'anthropic' package: pip install anthropic") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("--live needs ANTHROPIC_API_KEY in the environment")
        self.client, self.model = Anthropic(), model

    def create(self, system: str, messages: List[dict], tools: List[dict]) -> dict:
        r = self.client.messages.create(model=self.model, max_tokens=2000, system=system, messages=messages, tools=tools)
        return {"stop_reason": r.stop_reason, "content": [b.model_dump() for b in r.content]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(ROOT / "db" / "dynamic_fl.sqlite"))
    ap.add_argument("--question", required=True)
    ap.add_argument("--live", action="store_true", help="really call the model (costs money); default is a dry run")
    ap.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", ""))
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()
    if not args.live:
        print("DRY RUN (no model call). Tools the agent would get:")
        for s in TOOL_SPECS:
            print(f"  {s['name']}: {s['description']}")
        print("Add --live to run it.")
        return 0
    if not args.model:
        raise SystemExit("--live needs --model or ANTHROPIC_MODEL")
    result = run_agent(AnthropicProvider(args.model), AgentTools(Path(args.db)), args.question, args.max_steps)
    print(result["answer"])
    print(f"\n[{result['steps']} step(s), {len(result['tool_calls'])} tool call(s): {[c['tool'] for c in result['tool_calls']]}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

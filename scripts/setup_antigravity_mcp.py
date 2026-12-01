"""Write .agents/mcp_config.json so Antigravity CLI (`agy`) can launch the PipeLang MCP server.

    python scripts/setup_antigravity_mcp.py --project YOUR_PROJECT_ID [--location global] [--model gemini-3.5-flash]

Run it with the venv's Python (the one that has requirements.txt installed): that exact
interpreter is written into the config, so `agy` doesn't depend on which venv is active.
Only non-secret values are written. Vertex AI credentials come from gcloud's Application
Default Credentials file, which the server finds through HOME.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so the import check works from any folder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
                    help="Google Cloud project ID (default: $GOOGLE_CLOUD_PROJECT)")
    ap.add_argument("--location", default=os.environ.get("GOOGLE_CLOUD_LOCATION") or "global")
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash")
    args = ap.parse_args()
    if not args.project:
        sys.exit("Pass --project YOUR_PROJECT_ID (or export GOOGLE_CLOUD_PROJECT).")
    try:
        import mcp  # noqa: F401
        import pipelang.mcp_server  # noqa: F401
    except ImportError as e:
        sys.exit(f"{e}. Activate the venv and run `pip install -r requirements.txt` first.")

    cfg = {"mcpServers": {"pipelang": {
        "command": sys.executable,
        "args": ["-m", "pipelang.mcp_server"],
        "cwd": str(ROOT),
        "env": {
            "HOME": str(Path.home()),
            "PYTHONPATH": str(ROOT),
            "GOOGLE_CLOUD_PROJECT": args.project,
            "GOOGLE_CLOUD_LOCATION": args.location,
            "GEMINI_MODEL": args.model,
        },
    }}}
    out = ROOT / ".agents" / "mcp_config.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        existing = json.loads(out.read_text() or "{}")
        existing.setdefault("mcpServers", {}).update(cfg["mcpServers"])
        cfg = existing
    out.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {out}\n  python  : {sys.executable}\n  project : {args.project}\n"
          f"  location: {args.location}\n  model   : {args.model}")


if __name__ == "__main__":
    main()

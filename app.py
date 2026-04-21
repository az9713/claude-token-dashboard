import os
import json
import time
import threading
import webbrowser
from datetime import datetime, timedelta, timezone
from flask import Flask, render_template, jsonify, request

CLAUDE_DIR = os.path.expanduser("~/.claude")
SESSION_META_DIR = os.path.join(CLAUDE_DIR, "usage-data", "session-meta")
HISTORY_PATH = os.path.join(CLAUDE_DIR, "history.jsonl")
STATS_PATH = os.path.join(CLAUDE_DIR, "stats-cache.json")

app = Flask(__name__)

# ── Pricing (per million tokens) ────────────────────────────────────────────
PRICING = {
    "opus":   {"input": 15.00, "output": 75.00, "cache_read": 1.50,  "cache_create": 18.75},
    "sonnet": {"input": 3.00,  "output": 15.00, "cache_read": 0.30,  "cache_create": 3.75},
    "haiku":  {"input": 0.25,  "output": 1.25,  "cache_read": 0.025, "cache_create": 0.3125},
}

def model_tier(model_id: str) -> str:
    m = model_id.lower()
    if "opus" in m:
        return "opus"
    if "haiku" in m:
        return "haiku"
    return "sonnet"

def compute_cost(model_id, input_tok, output_tok, cache_read, cache_create):
    p = PRICING[model_tier(model_id)]
    return (
        input_tok    * p["input"]        / 1_000_000
        + output_tok * p["output"]       / 1_000_000
        + cache_read * p["cache_read"]   / 1_000_000
        + cache_create * p["cache_create"] / 1_000_000
    )

# ── Data cache ───────────────────────────────────────────────────────────────
_cache = {
    "stats": None,
    "sessions": None,
    "sessions_mtime": None,
    "history": None,
}

def get_stats():
    if _cache["stats"] is None:
        with open(STATS_PATH, encoding="utf-8") as f:
            _cache["stats"] = json.load(f)
    return _cache["stats"]

def get_sessions():
    try:
        mtime = os.path.getmtime(SESSION_META_DIR)
    except OSError:
        return []
    if _cache["sessions"] is not None and _cache["sessions_mtime"] == mtime:
        return _cache["sessions"]
    sessions = []
    for fname in os.listdir(SESSION_META_DIR):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(SESSION_META_DIR, fname)
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
        except Exception:
            continue
        # skip empty shells
        if not data.get("input_tokens") and not data.get("tool_counts"):
            continue
        sessions.append(data)
    _cache["sessions"] = sessions
    _cache["sessions_mtime"] = mtime
    return sessions

def get_history():
    if _cache["history"] is not None:
        return _cache["history"]
    entries = []
    try:
        with open(HISTORY_PATH, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
    except OSError:
        pass
    _cache["history"] = entries
    return entries

# ── Helpers ──────────────────────────────────────────────────────────────────
def cutoff_date_str(days_str):
    if days_str == "all":
        return None
    return (datetime.utcnow() - timedelta(days=int(days_str))).strftime("%Y-%m-%d")

def cutoff_dt(days_str):
    if days_str == "all":
        return None
    return (datetime.utcnow() - timedelta(days=int(days_str))).replace(tzinfo=timezone.utc)

def fmt_project(path):
    parts = path.replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else path

def fmt_tokens(n):
    return n  # return raw int; JS formats it

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/overview")
def api_overview():
    stats = get_stats()
    mu = stats.get("modelUsage", {})
    total_input  = sum(v.get("inputTokens", 0) for v in mu.values())
    total_output = sum(v.get("outputTokens", 0) for v in mu.values())
    total_cr     = sum(v.get("cacheReadInputTokens", 0) for v in mu.values())
    total_cc     = sum(v.get("cacheCreationInputTokens", 0) for v in mu.values())
    total_cost   = sum(
        compute_cost(m, v.get("inputTokens", 0), v.get("outputTokens", 0),
                     v.get("cacheReadInputTokens", 0), v.get("cacheCreationInputTokens", 0))
        for m, v in mu.items()
    )

    # turns from session-meta (live)
    sessions = get_sessions()
    total_turns = sum(s.get("user_message_count", 0) for s in sessions)

    return jsonify({
        "total_sessions": stats.get("totalSessions", 0),
        "total_messages": stats.get("totalMessages", 0),
        "total_turns": total_turns,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cache_read_tokens": total_cr,
        "total_cache_create_tokens": total_cc,
        "estimated_cost_usd": round(total_cost, 2),
        "first_session_date": stats.get("firstSessionDate", ""),
        "cache_last_updated": stats.get("lastComputedDate", ""),
        "longest_session": stats.get("longestSession", {}),
    })

@app.route("/api/daily")
def api_daily():
    days = request.args.get("days", "30")
    stats = get_stats()
    cutoff = cutoff_date_str(days)

    activity = stats.get("dailyActivity", [])
    token_by_date = {e["date"]: e.get("tokensByModel", {})
                     for e in stats.get("dailyModelTokens", [])}

    result = []
    for e in activity:
        if cutoff and e["date"] < cutoff:
            continue
        mt = token_by_date.get(e["date"], {})
        result.append({
            "date": e["date"],
            "message_count": e.get("messageCount", 0),
            "session_count": e.get("sessionCount", 0),
            "tool_call_count": e.get("toolCallCount", 0),
            "total_tokens": sum(mt.values()),
        })
    return jsonify(result)

@app.route("/api/models")
def api_models():
    stats = get_stats()
    mu = stats.get("modelUsage", {})
    result = []
    for model_id, v in mu.items():
        inp  = v.get("inputTokens", 0)
        out  = v.get("outputTokens", 0)
        cr   = v.get("cacheReadInputTokens", 0)
        cc   = v.get("cacheCreationInputTokens", 0)
        cost = compute_cost(model_id, inp, out, cr, cc)
        result.append({
            "model": model_id,
            "tier": model_tier(model_id),
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cr,
            "cache_create_tokens": cc,
            "estimated_cost_usd": round(cost, 2),
        })
    result.sort(key=lambda x: -(x["cache_read_tokens"] + x["input_tokens"]))
    return jsonify(result)

@app.route("/api/projects")
def api_projects():
    days = request.args.get("days", "all")
    cutoff = cutoff_dt(days)
    sessions = get_sessions()

    projects = {}
    for s in sessions:
        if cutoff:
            try:
                st = datetime.fromisoformat(s["start_time"].replace("Z", "+00:00"))
                if st < cutoff:
                    continue
            except Exception:
                pass

        path = s.get("project_path", "Unknown")
        if path not in projects:
            projects[path] = {
                "display_name": fmt_project(path),
                "full_path": path,
                "session_count": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_messages": 0,
                "total_tool_calls": 0,
            }
        p = projects[path]
        p["session_count"] += 1
        p["total_input_tokens"]  += s.get("input_tokens", 0)
        p["total_output_tokens"] += s.get("output_tokens", 0)
        p["total_messages"]      += s.get("user_message_count", 0) + s.get("assistant_message_count", 0)
        p["total_tool_calls"]    += sum(s.get("tool_counts", {}).values())

    result = sorted(projects.values(), key=lambda x: -x["session_count"])
    return jsonify(result[:50])

@app.route("/api/sessions")
def api_sessions():
    days = request.args.get("days", "all")
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(100, max(10, int(request.args.get("per_page", 50))))
    cutoff = cutoff_dt(days)

    sessions = get_sessions()
    if cutoff:
        filtered = []
        for s in sessions:
            try:
                st = datetime.fromisoformat(s["start_time"].replace("Z", "+00:00"))
                if st >= cutoff:
                    filtered.append(s)
            except Exception:
                pass
        sessions = filtered

    sessions_sorted = sorted(sessions, key=lambda x: x.get("start_time", ""), reverse=True)
    total = len(sessions_sorted)
    page_data = sessions_sorted[(page - 1) * per_page: page * per_page]

    rows = []
    for s in page_data:
        rows.append({
            "session_id": s.get("session_id", ""),
            "date": s.get("start_time", "")[:10],
            "project": fmt_project(s.get("project_path", "")),
            "duration_minutes": s.get("duration_minutes", 0),
            "user_messages": s.get("user_message_count", 0),
            "assistant_messages": s.get("assistant_message_count", 0),
            "input_tokens": s.get("input_tokens", 0),
            "output_tokens": s.get("output_tokens", 0),
            "tool_calls": sum(s.get("tool_counts", {}).values()),
            "first_prompt": (s.get("first_prompt") or "")[:120],
            "uses_agent": s.get("uses_task_agent", False),
            "uses_mcp": s.get("uses_mcp", False),
            "lines_added": s.get("lines_added", 0),
            "files_modified": s.get("files_modified", 0),
        })

    return jsonify({"total": total, "page": page, "per_page": per_page, "sessions": rows})

@app.route("/api/tools")
def api_tools():
    sessions = get_sessions()
    aggregate = {}
    for s in sessions:
        for tool, count in s.get("tool_counts", {}).items():
            aggregate[tool] = aggregate.get(tool, 0) + count
    result = sorted(
        [{"tool": k, "count": v} for k, v in aggregate.items()],
        key=lambda x: -x["count"]
    )
    return jsonify(result)

@app.route("/api/tips")
def api_tips():
    history = get_history()
    slash_counts = {}
    project_counts = {}

    for entry in history:
        display = (entry.get("display") or "").strip()
        project = entry.get("project") or "Unknown"
        proj_display = fmt_project(project)
        project_counts[proj_display] = project_counts.get(proj_display, 0) + 1

        if display.startswith("/"):
            cmd = display.split()[0].lower()
            slash_counts[cmd] = slash_counts.get(cmd, 0) + 1

    top_commands = sorted(slash_counts.items(), key=lambda x: -x[1])[:20]
    top_projects = sorted(project_counts.items(), key=lambda x: -x[1])[:15]

    return jsonify({
        "top_slash_commands": [{"command": k, "count": v} for k, v in top_commands],
        "top_projects_by_history": [{"project": k, "count": v} for k, v in top_projects],
        "total_history_entries": len(history),
        "slash_command_entries": sum(1 for e in history if (e.get("display") or "").startswith("/")),
    })

@app.route("/api/activity-heatmap")
def api_heatmap():
    stats = get_stats()
    hours = stats.get("hourCounts", {})
    result = [{"hour": int(h), "count": c} for h, c in hours.items()]
    result.sort(key=lambda x: x["hour"])
    return jsonify(result)

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    def _open():
        time.sleep(0.9)
        webbrowser.open("http://127.0.0.1:5000")

    threading.Thread(target=_open, daemon=True).start()
    app.run(debug=False, port=5000)

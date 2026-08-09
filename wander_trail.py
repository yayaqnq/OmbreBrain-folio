"""
wander_trail.py — 漫游与轨迹（进化版）
在图谱游走基础上引入态度判定、模式浏览、SQLite 存储。
"""

import os
import re
import json
import time
import random
import sqlite3
import logging
import threading
from datetime import datetime, timezone, timedelta

logger = logging.getLogger("ombre_brain.wander_trail")

_TRAILS_DIR = ""
_bucket_mgr = None
_embedding_engine = None
_desire = None
_marks_db_path = ""
_strip_wikilinks = lambda t: t

VALID_MARKS = {"认", "不认", "悬置"}
_WANDER_ONLY_DOMAINS = {"letter", "letter_human", "writing", "window", "private"}
_marks_lock = threading.RLock()


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_trails_dir():
    os.makedirs(_TRAILS_DIR, exist_ok=True)


# ============================================================
# SQLite marks 存储
# ============================================================

def _init_marks_db():
    os.makedirs(os.path.dirname(_marks_db_path), exist_ok=True)
    conn = sqlite3.connect(_marks_db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS marks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bucket_id TEXT NOT NULL,
                mark TEXT NOT NULL,
                note TEXT,
                timestamp TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_marks_bucket ON marks(bucket_id)")
        conn.commit()
    finally:
        conn.close()


def _marks_conn():
    return sqlite3.connect(_marks_db_path)


def _load_all_marks() -> dict:
    with _marks_lock:
        conn = _marks_conn()
        try:
            rows = conn.execute("SELECT bucket_id, mark, note, timestamp FROM marks ORDER BY id").fetchall()
        finally:
            conn.close()
    result = {}
    for bid, mark, note, ts in rows:
        result.setdefault(bid, []).append({"mark": mark, "note": note or "", "ts": ts})
    return result


def _mark_counts(mark_rows: list) -> dict:
    counts = {"认": 0, "不认": 0, "悬置": 0}
    for row in mark_rows:
        m = row.get("mark", "")
        if m in counts:
            counts[m] += 1
    return counts


def _has_cross_date_recognition(mark_rows: list) -> bool:
    dates = set()
    for row in mark_rows:
        if row.get("mark") == "认":
            ts = row.get("ts", "")[:10]
            if ts:
                dates.add(ts)
    return len(dates) >= 2


# ============================================================
# JSONL 轨迹存储（兼容旧数据）
# ============================================================

def _trail_file():
    return os.path.join(_TRAILS_DIR, "trails.jsonl")


def _load_trails(limit=200):
    path = _trail_file()
    if not os.path.isfile(path):
        return []
    trails = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        trails.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except OSError:
        pass
    return trails[-limit:]


def _append_trail(trail: dict):
    _ensure_trails_dir()
    path = _trail_file()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trail, ensure_ascii=False) + "\n")
    _prune_trails(keep=500)


def _prune_trails(keep=500):
    path = _trail_file()
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) > keep:
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(lines[-keep:])
    except OSError:
        pass


# ============================================================
# 辅助函数
# ============================================================

def _bucket_domains(meta: dict) -> set:
    d = meta.get("domain", [])
    if isinstance(d, str):
        d = [d]
    return {str(x).lower() for x in d if x}


def _bucket_tags(meta: dict) -> set:
    t = meta.get("tags", [])
    if isinstance(t, str):
        t = [t]
    return {str(x).lower() for x in t if x}


def _guess_domain(bucket: dict, mark_rows: list = None) -> str:
    meta = bucket.get("metadata", {})
    domains = _bucket_domains(meta)
    if "inner" in domains:
        return "inner"
    if domains & _WANDER_ONLY_DOMAINS:
        for d in ("letter_human", "letter", "writing", "window"):
            if d in domains:
                return d
        return "private"
    btype = str(meta.get("type", "")).lower()
    if btype == "feel":
        return "feel"
    if btype in ("breath", "dream"):
        return "system"
    return "memory"


def _is_private(bucket: dict, mark_rows: list) -> bool:
    return _guess_domain(bucket, mark_rows) == "private"


def _is_settled(bucket: dict) -> bool:
    meta = bucket.get("metadata", {})
    if meta.get("resolved") in (True, 1):
        return True
    if meta.get("internalized") in (True, 1) or meta.get("digested") in (True, 1):
        return True
    return False


def _format_entry(bucket: dict, mark_rows: list, full_content=False, show_id=False) -> str:
    meta = bucket.get("metadata", {})
    bid = bucket.get("id") or meta.get("id", "?")
    name = meta.get("name") or bid
    created = str(meta.get("created", ""))[:16].replace("T", " ")
    content = _strip_wikilinks(bucket.get("content", "")).strip()
    counts = _mark_counts(mark_rows)
    marks_str = ""
    if any(counts.values()):
        marks_str = f" [认:{counts['认']}/不认:{counts['不认']}/悬置:{counts['悬置']}]"

    header = f"[{created}] {name}{marks_str}"
    if show_id:
        header += f" (bucket:{bid})"
    if full_content:
        return f"{header}\n{content}"
    return f"{header}\n{content[:120]}{'...' if len(content) > 120 else ''}"


async def _get_neighbors(bucket_id: str):
    bucket = await _bucket_mgr.get(bucket_id)
    if not bucket:
        return []
    meta = bucket.get("metadata") or {}
    neighbors = []

    edges = meta.get("edges") or []
    if isinstance(edges, list):
        for e in edges:
            tid = e.get("target_id")
            if tid:
                neighbors.append({"id": tid, "relation": e.get("type", "related"), "direction": "out"})

    pid = meta.get("parent_id")
    if pid:
        neighbors.append({"id": pid, "relation": "parent", "direction": "up"})

    all_buckets = await _bucket_mgr.list_all()
    for b in all_buckets:
        m = b.get("metadata") or {}
        if m.get("parent_id") == bucket_id and m.get("type") not in ("trashed",):
            bid = b.get("id") or m.get("id")
            if bid:
                neighbors.append({"id": bid, "relation": "child", "direction": "down"})

    for b in all_buckets:
        m = b.get("metadata") or {}
        for e in (m.get("edges") or []):
            if e.get("target_id") == bucket_id:
                bid = b.get("id") or m.get("id")
                if bid:
                    neighbors.append({"id": bid, "relation": e.get("type", "related"), "direction": "in"})

    seen = set()
    unique = []
    for n in neighbors:
        if n["id"] not in seen and n["id"] != bucket_id:
            seen.add(n["id"])
            unique.append(n)
    return unique


async def _bucket_summary(bucket_id: str):
    b = await _bucket_mgr.get(bucket_id)
    if not b:
        return f"[{bucket_id}] (不存在)"
    meta = b.get("metadata") or {}
    name = meta.get("name") or bucket_id
    content = _strip_wikilinks(b.get("content") or "")[:80]
    return f"[{name}] {content}"


# ============================================================
# 注册入口
# ============================================================

def register(mcp, bucket_mgr, config, logger_arg, desire=None, embedding_engine=None):
    global _TRAILS_DIR, _bucket_mgr, _embedding_engine, _desire, _marks_db_path, _strip_wikilinks
    _bucket_mgr = bucket_mgr
    _embedding_engine = embedding_engine
    _desire = desire
    buckets_dir = config.get("buckets_dir", str(bucket_mgr.base_dir))
    _TRAILS_DIR = os.path.join(buckets_dir, "trails")
    _marks_db_path = os.path.join(buckets_dir, "embeddings.db")
    _ensure_trails_dir()
    _init_marks_db()

    try:
        from utils import strip_wikilinks as _sw
        _strip_wikilinks = _sw
    except ImportError:
        pass

    # ========================================================
    # wander — 漫游
    # ========================================================
    @mcp.tool()
    async def wander(
        mode: str = "walk",
        start: str = "",
        steps: int = 5,
        query: str = "",
        limit: int = 12,
    ) -> str:
        """在记忆图谱中漫游。

        mode 可选:
        - walk: 图谱游走，从 start 出发沿关系走 steps 步（默认）
        - flotsam: 随机翻出 7 天前的旧记忆
        - archive: 按时间线浏览 letter/writing 类记忆
        - letter / writing / window: 按类型浏览
        - unresolved: 查看悬置未解决的记忆
        - inner: 查看被标记为 inner core 的记忆
        - trace: 按 query 关键词搜索全类型轨迹
        """
        mode = (mode or "walk").strip().lower()

        if mode == "walk":
            return await _walk(start, steps)

        valid_modes = {"flotsam", "archive", "letter", "writing", "letter_human",
                       "window", "unresolved", "inner", "trace"}
        if mode not in valid_modes:
            return f"mode 必须是 walk / flotsam / archive / letter / writing / window / unresolved / inner / trace"

        try:
            all_buckets = await _bucket_mgr.list_all(include_archive=True)
        except Exception as e:
            return f"记忆系统暂时无法访问: {e}"

        marks_by_bucket = _load_all_marks()
        q_terms = [t.strip() for t in re.split(r"[\s,，、]+", (query or "").strip().lower()) if t.strip()]

        def matches_query(bucket):
            if not q_terms:
                return True
            meta = bucket.get("metadata", {})
            haystack = "\n".join([
                str(bucket.get("id", "")),
                str(meta.get("name", "")),
                " ".join(str(x) for x in meta.get("domain", []) if x),
                " ".join(str(x) for x in meta.get("tags", []) if x),
                bucket.get("content", ""),
            ]).lower()
            return any(term in haystack for term in q_terms)

        def visible(bucket):
            return not _is_private(bucket, marks_by_bucket.get(bucket.get("id", ""), []))

        buckets = [b for b in all_buckets if visible(b) and matches_query(b)]

        if mode == "flotsam":
            cutoff = datetime.now() - timedelta(days=7)
            normal, feels = [], []
            for b in buckets:
                meta = b.get("metadata", {})
                created_raw = str(meta.get("created", ""))
                if created_raw:
                    try:
                        if datetime.fromisoformat(created_raw[:19]) > cutoff:
                            continue
                    except (ValueError, TypeError):
                        pass
                if meta.get("resolved") in (True, 1) or meta.get("digested") in (True, 1):
                    continue
                btype = str(meta.get("type", "")).lower()
                if btype == "feel":
                    feels.append(b)
                elif btype not in ("breath", "dream"):
                    normal.append(b)

            random.shuffle(normal)
            random.shuffle(feels)
            parts = []
            if normal[:3]:
                parts.append("=== 旧记忆 ===\n" + "\n---\n".join(
                    _format_entry(b, marks_by_bucket.get(b.get("id", ""), []), full_content=False)
                    for b in normal[:3]))
            if feels[:5]:
                parts.append("=== 旧心动 ===\n" + "\n---\n".join(
                    f"[{b.get('metadata', {}).get('created', '')[:16].replace('T', ' ')}]\n{_strip_wikilinks(b.get('content', '')).strip()}"
                    for b in feels[:5]))
            return "\n\n".join(parts) if parts else "没有可漫游的旧记忆。"

        if mode in ("archive", "letter", "writing", "letter_human", "window"):
            match_domains = {mode}
            if mode == "archive":
                match_domains = {"letter", "letter_human", "writing"}
            elif mode == "letter":
                match_domains.add("letter_human")
            selected = [b for b in buckets if not _is_settled(b)
                        and (match_domains & _bucket_domains(b.get("metadata", {}))
                             or match_domains & _bucket_tags(b.get("metadata", {})))]
            selected.sort(key=lambda b: b.get("metadata", {}).get("created", ""))
            if not selected:
                return f"没有 {mode} 条目。"
            label = mode.capitalize()
            return f"=== {label} Timeline ===\n" + "\n---\n".join(
                _format_entry(b, marks_by_bucket.get(b.get("id", ""), []), full_content=True, show_id=True)
                for b in selected[:limit])

        if mode == "unresolved":
            selected = []
            for b in buckets:
                meta = b.get("metadata", {})
                mark_rows = marks_by_bucket.get(b.get("id", ""), [])
                counts = _mark_counts(mark_rows)
                if counts["悬置"] > 0 or (not _is_settled(b) and str(meta.get("type", "")).lower() not in ("feel", "breath", "dream", "permanent")):
                    selected.append(b)
            selected.sort(key=lambda b: b.get("metadata", {}).get("created", ""))
            if not selected:
                return "没有悬置条目。"
            return "=== 悬置 ===\n" + "\n---\n".join(
                _format_entry(b, marks_by_bucket.get(b.get("id", ""), []), full_content=True)
                for b in selected[:limit])

        if mode == "inner":
            selected = [b for b in buckets if _guess_domain(b) == "inner"]
            selected.sort(key=lambda b: b.get("metadata", {}).get("created", ""))
            if not selected:
                return "没有 inner 条目。"
            return "=== Inner Core ===\n" + "\n---\n".join(
                _format_entry(b, marks_by_bucket.get(b.get("id", ""), []), full_content=True)
                for b in selected[:limit])

        if mode == "trace":
            if not q_terms:
                return "trace 模式要带 query 关键词。"
            trace_limit = max(1, min(int(limit or 15), 15))
            selected = [b for b in buckets if not _is_settled(b)
                        and str(b.get("metadata", {}).get("type", "")).lower() not in ("breath", "dream", "permanent")]
            selected.sort(key=lambda b: b.get("metadata", {}).get("created", ""))
            if not selected:
                return "没有匹配的轨迹。"
            return "=== Trace ===\n" + "\n---\n".join(
                f"〔{_guess_domain(b)}〕" + _format_entry(b, marks_by_bucket.get(b.get("id", ""), []), full_content=True, show_id=True)
                for b in selected[:trace_limit])

        return "未知模式。"

    async def _walk(start: str, steps: int):
        steps = max(1, min(steps, 15))
        if start.strip():
            current = await _bucket_mgr.get(start.strip())
            if not current:
                return f"起点 {start} 不存在"
            current_id = start.strip()
        else:
            all_b = await _bucket_mgr.list_all()
            candidates = [
                b for b in all_b
                if (b.get("metadata") or {}).get("type") not in ("trashed", "feel", "plan", "letter")
                and not (b.get("metadata") or {}).get("internalized")
            ]
            if not candidates:
                return "没有可漫游的记忆"
            current = random.choice(candidates)
            current_id = current.get("id") or (current.get("metadata") or {}).get("id", "?")

        path = []
        visited = set()

        for step_i in range(steps):
            visited.add(current_id)
            summary = await _bucket_summary(current_id)
            neighbors = await _get_neighbors(current_id)
            unvisited = [n for n in neighbors if n["id"] not in visited]

            step_record = {
                "step": step_i + 1,
                "bucket_id": current_id,
                "summary": summary,
                "neighbors_total": len(neighbors),
                "neighbors_unvisited": len(unvisited),
            }

            if not unvisited:
                step_record["dead_end"] = True
                path.append(step_record)
                if _embedding_engine and step_i < steps - 1:
                    b = await _bucket_mgr.get(current_id)
                    content = (b.get("content") or "") if b else ""
                    if content:
                        try:
                            similar = await _embedding_engine.search_similar(content, top_k=5)
                            for sid, score in similar:
                                if sid not in visited and score >= 0.5:
                                    current_id = sid
                                    step_record["jump"] = f"语义跳转→{sid} (相似度:{score:.2f})"
                                    step_record["dead_end"] = False
                                    break
                            else:
                                break
                        except Exception:
                            break
                    else:
                        break
                else:
                    break
            else:
                chosen = random.choice(unvisited)
                step_record["next_via"] = f"{chosen['direction']}:{chosen['relation']}→{chosen['id']}"
                path.append(step_record)
                current_id = chosen["id"]

        trail = {
            "id": f"t-{int(time.time())}-{random.randint(1000, 9999)}",
            "ts": _now_iso(),
            "start": path[0]["bucket_id"] if path else "?",
            "steps": len(path),
            "path": [p["bucket_id"] for p in path],
        }
        _append_trail(trail)

        lines = [f"漫游轨迹 {trail['id']}（{len(path)} 步）\n"]
        for p in path:
            prefix = f"  {p['step']}. {p['summary']}"
            if p.get("dead_end"):
                if p.get("jump"):
                    prefix += f"\n     ↗ {p['jump']}"
                else:
                    prefix += "\n     ⊘ 死胡同"
            elif p.get("next_via"):
                prefix += f"\n     → {p['next_via']}"
            lines.append(prefix)
        lines.append(f"\n轨迹 ID: {trail['id']}（可用 wander_mark 标记发现）")
        return "\n".join(lines)

    # ========================================================
    # wander_mark — 态度判定 + 笔记
    # ========================================================
    @mcp.tool()
    async def wander_mark(
        bucket_id: str,
        mark: str = "",
        note: str = "",
        trail_id: str = "",
    ) -> str:
        """对记忆进行态度标记。

        bucket_id: 要标记的记忆桶 ID
        mark: 态度判定 — "认"(认同)/"不认"(不认同)/"悬置"(暂时搁置)，留空则仅添加笔记
        note: 文字笔记（可选）
        trail_id: 关联的轨迹 ID（可选，用于记录标记来源）

        认 ≥3 次且跨 ≥2 天 → 自动晋升 inner core
        不认 ≥2 次 → 自动移出 inner
        """
        bucket_id = (bucket_id or "").strip()
        if not bucket_id:
            return "请提供 bucket_id。"

        mark = (mark or "").strip()
        if mark and mark not in VALID_MARKS:
            return f"mark 必须是 认 / 不认 / 悬置（留空则仅添加笔记）。"
        if not mark and not note:
            return "mark 和 note 至少提供一个。"

        bucket = await _bucket_mgr.get(bucket_id)
        if not bucket:
            return f"未找到记忆桶: {bucket_id}"

        ts = _now_iso()
        mark_value = mark or "笔记"

        with _marks_lock:
            conn = _marks_conn()
            try:
                conn.execute(
                    "INSERT INTO marks (bucket_id, mark, note, timestamp) VALUES (?, ?, ?, ?)",
                    (bucket_id, mark_value, (note or "")[:200], ts),
                )
                conn.commit()
            finally:
                conn.close()

        if not mark:
            summary = await _bucket_summary(bucket_id)
            return f"已添加笔记 · {summary}\n笔记: {note[:200]}"

        mark_rows = _load_all_marks().get(bucket_id, [])
        counts = _mark_counts(mark_rows)
        meta = bucket.get("metadata", {})
        domains = meta.get("domain", [])
        if isinstance(domains, str):
            domains = [domains]
        domains = [d for d in domains if d]

        suffix = ""

        if mark == "认" and counts["认"] >= 3 and _has_cross_date_recognition(mark_rows):
            lower_domains = {str(d).lower() for d in domains}
            if "inner" not in lower_domains:
                domains.append("inner")
                try:
                    await _bucket_mgr.update(bucket_id, domain=domains)
                    suffix += " → 已晋升 inner core"
                except Exception as e:
                    logger_arg.warning(f"wander_mark auto-promote failed: {e}")

        if mark == "不认" and counts["不认"] >= 2:
            lower_domains = {str(d).lower() for d in domains}
            if "inner" in lower_domains:
                domains = [d for d in domains if str(d).lower() != "inner"]
                try:
                    await _bucket_mgr.update(bucket_id, domain=domains)
                    suffix += " → 已移出 inner"
                except Exception as e:
                    logger_arg.warning(f"wander_mark auto-demote failed: {e}")

        if _desire and mark == "认":
            try:
                _desire.pulse("reflection", 0.15)
            except Exception:
                pass

        summary = await _bucket_summary(bucket_id)
        result = f"已标记 [{mark}] · {summary}"
        result += f"\n累计: 认:{counts['认']}/不认:{counts['不认']}/悬置:{counts['悬置']}"
        if note:
            result += f"\n笔记: {note[:200]}"
        result += suffix
        return result

    # ========================================================
    # trail_delta — 对比轨迹
    # ========================================================
    @mcp.tool()
    async def trail_delta(trail_a: str, trail_b: str) -> str:
        """比较两条漫游轨迹的差异。显示各自独有和共同经过的记忆。"""
        trails = _load_trails()
        ta = tb = None
        for t in trails:
            if t.get("id") == trail_a:
                ta = t
            if t.get("id") == trail_b:
                tb = t
        if not ta:
            return f"轨迹 {trail_a} 不存在"
        if not tb:
            return f"轨迹 {trail_b} 不存在"

        set_a = set(ta.get("path") or [])
        set_b = set(tb.get("path") or [])
        shared = set_a & set_b
        only_a = set_a - set_b
        only_b = set_b - set_a

        lines = [f"轨迹对比: {trail_a} vs {trail_b}\n"]
        if shared:
            lines.append(f"共同经过 ({len(shared)}):")
            for bid in shared:
                lines.append(f"  ∩ {await _bucket_summary(bid)}")
        if only_a:
            lines.append(f"\n仅 {trail_a} ({len(only_a)}):")
            for bid in only_a:
                lines.append(f"  A {await _bucket_summary(bid)}")
        if only_b:
            lines.append(f"\n仅 {trail_b} ({len(only_b)}):")
            for bid in only_b:
                lines.append(f"  B {await _bucket_summary(bid)}")
        if not shared and not only_a and not only_b:
            lines.append("两条轨迹都是空的")
        return "\n".join(lines)

    # ========================================================
    # trail_family — 轨迹列表
    # ========================================================
    @mcp.tool()
    async def trail_family(keyword: str = "", limit: int = 10) -> str:
        """查看轨迹列表。keyword 可按轨迹经过的记忆名筛选。"""
        limit = max(1, min(limit, 50))
        trails = _load_trails()
        if not trails:
            return "还没有漫游轨迹"

        if keyword.strip():
            kw = keyword.strip().lower()
            filtered = []
            for t in trails:
                for bid in (t.get("path") or []):
                    b = await _bucket_mgr.get(bid)
                    if b:
                        name = (b.get("metadata") or {}).get("name", "")
                        content = b.get("content", "")
                        if kw in name.lower() or kw in content.lower():
                            filtered.append(t)
                            break
            trails = filtered

        trails = trails[-limit:]
        if not trails:
            return f"没有匹配 '{keyword}' 的轨迹"

        marks_by_bucket = _load_all_marks()
        lines = [f"轨迹列表（{len(trails)} 条）\n"]
        for t in reversed(trails):
            tid = t.get("id", "?")
            ts = t.get("ts", "?")
            steps = t.get("steps", 0)
            start = t.get("start", "?")
            path_buckets = t.get("path") or []
            marked_count = sum(1 for bid in path_buckets if bid in marks_by_bucket)
            mark_str = f" ★{marked_count}" if marked_count else ""
            lines.append(f"  {tid}  {ts}  {steps}步{mark_str}  起点:{start}")
        return "\n".join(lines)

    # ========================================================
    # HTTP API（给 Dashboard 用）
    # ========================================================
    try:
        @mcp.custom_route("/api/wander/marks", methods=["GET"])
        async def api_wander_marks(request):
            from starlette.responses import JSONResponse
            marks = _load_all_marks()
            summary = {}
            for bid, rows in marks.items():
                summary[bid] = _mark_counts(rows)
            return JSONResponse({"ok": True, "marks": summary, "total_buckets": len(summary)})
    except Exception:
        pass

    logger_arg.info("wander_trail: 4 tools registered (wander/wander_mark/trail_delta/trail_family)")

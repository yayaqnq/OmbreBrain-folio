"""
========================================
tools/rewind/__init__.py — rewind 工具入口
========================================

rewind 是「看某条记忆的历史版本，或把它退回之前某一版」。
改错了能撤回。退回只还原内容/标题/标签等，不动置顶与存放位置；
退回动作本身也会存一版，可以再撤回。

对外暴露：dispatch(bucket_id, to) → str
========================================
"""

from .. import _runtime as rt
from .._common import resolve_bucket


async def dispatch(bucket_id: str, to: str = "") -> str:
    """看某条记忆的历史版本，或把它退回之前某一版（改错了能撤回）。

    to 留空 = 只列出有哪些版本；
    to="previous" 或 "1" = 退回上一版；"2" = 再往前一版，以此类推；
    to 也可以直接填列表里显示的版本号(时间戳)。
    退回只还原内容/标题/标签等，不动置顶与存放位置；退回动作本身也会存一版，可以再撤回。
    """
    node, err = await resolve_bucket(bucket_id)
    if err:
        return err
    bid = node["id"]
    label = (node.get("metadata") or {}).get("name") or bid
    snaps = await rt.bucket_mgr.list_snapshots(bid)
    if not snaps:
        return f"「{label}」还没有历史版本（只有实质性修改才会存版本）。"

    choice = str(to or "").strip()
    if not choice:
        lines = [f"「{label}」共 {len(snaps)} 个历史版本（最新在前）："]
        for i, s in enumerate(snaps, 1):
            preview = s.get("preview") or "(空)"
            lines.append(f"  {i}. [{s['ts']}] {s['timestamp'][:16]}  {preview}")
        lines.append('回退：rewind("%s", to="1") 退到上一版。' % bid)
        return "\n".join(lines)

    if choice == "previous":
        choice = "1"
    target = None
    if choice.isdigit():
        n = int(choice)
        # 小数字当序号,大数字当时间戳
        if 1 <= n <= len(snaps):
            target = snaps[n - 1]
        else:
            target = next((s for s in snaps if s["ts"] == n), None)
    if not target:
        return f"找不到版本 {choice}。先用 rewind(\"{bid}\") 看看有哪些。"

    ok = await rt.bucket_mgr.restore_snapshot(bid, target["ts"])
    if not ok:
        return f"回退失败（版本 {target['ts']}）。"
    return (f"已把「{label}」退回 {target['timestamp'][:16]} 那一版。"
            f"回退前的样子也存下来了，后悔可以再 rewind 回来。")

"""
========================================
tools/tree/__init__.py — tree 工具入口
========================================

tree 是「看记忆之间的来龙去脉(记忆树)」。显示某条记忆的上游/下游，
或列出所有"线头"——没有来源、但下面挂着东西的记忆。

对外暴露：dispatch(bucket_id, depth) → str
========================================
"""

from .. import _runtime as rt
from .._common import resolve_bucket


async def dispatch(bucket_id: str = "", depth: int = 3) -> str:
    """看记忆之间的来龙去脉(记忆树)。

    传 bucket_id：显示这条记忆的上游(它是从哪来的)和下游(从它长出了什么)。
    不传：列出所有"线头"——那些自己没有来源、但底下挂着东西的记忆。
    用 trace(bucket_id, parent_id="另一条的ID") 来挂关系。
    """
    bid = str(bucket_id or "").strip()
    try:
        depth = max(1, min(6, int(depth)))
    except (TypeError, ValueError):
        depth = 3

    if not bid:
        roots = await rt.bucket_mgr.roots()
        if not roots:
            return ('还没有任何记忆被串起来。\n'
                    '用 trace("记忆ID", parent_id="来源记忆ID") 挂第一条。')
        lines = [f"共 {len(roots)} 条线："]
        for r in roots:
            meta = r.get("metadata") or {}
            kids = await rt.bucket_mgr.children(r["id"])
            lines.append(f"  ● {meta.get('name') or r['id']}  [{r['id']}]  下挂 {len(kids)} 条")
        lines.append('\n看某一条：tree("记忆ID")')
        return "\n".join(lines)

    node, err = await resolve_bucket(bid)
    if err:
        return err
    bid = node["id"]

    out = []
    ups = await rt.bucket_mgr.ancestors(bid)
    if ups:
        out.append("往上追溯：")
        for i, a in enumerate(reversed(ups)):
            am = a.get("metadata") or {}
            out.append("  " + "  " * i + f"└ {am.get('name') or a['id']}  [{a['id']}]")
        indent = "  " + "  " * len(ups)
    else:
        out.append("这条是起点(上面没有来源)。")
        indent = "  "

    meta = node.get("metadata") or {}
    out.append(f"{indent}◆ {meta.get('name') or bid}  [{bid}]  ← 当前")

    sub = await rt.bucket_mgr.subtree(bid, depth=depth)

    def render(item, level):
        for child in item.get("children", []):
            out.append(f"{indent}{'  ' * (level + 1)}└ {child['name']}  [{child['id']}]"
                       + (f"  {child['preview']}" if child.get("preview") else ""))
            render(child, level + 1)

    if sub.get("children"):
        out.append("往下展开：")
        render(sub, 0)
    else:
        out.append("(下面还没有挂东西)")
    return "\n".join(out)

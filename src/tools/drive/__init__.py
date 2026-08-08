"""
========================================
tools/drive/__init__.py — drive + undercurrent 工具入口
========================================

drive 是调九维冲动条（stir/settle/break/pass），undercurrent 是看
当前 weather 详细展开层。两个工具共用 core.py 中的 desire engine
封装与辅助逻辑。

使用前需要由 server.py 调用 core.init_desire(engine) 注入
DesireEngine 实例。

对外暴露：dispatch_undercurrent() → dict
         dispatch_drive(action, drive_key, ...) → dict
         init_desire(engine) — 注入 desire engine 实例
========================================
"""

from typing import Optional

from .core import (
    init_desire,  # noqa: F401 — re-export for server.py
    desire,
    undercurrent_state,
    stir,
    settle,
    break_drive,
    pass_drive,
)


def dispatch_undercurrent() -> dict:
    """weather当前状态与详细展开层。"""
    desire().tick(idle_seconds=0)
    return undercurrent_state(desire().state())


def dispatch_drive(
    action: str,
    drive_key: str,
    delta: float = 0.18,
    thought: str = "",
    chord: Optional[str] = None,
    discernment: str = "",
    territorial: str = "",
    clutch: str = "",
    strain: str = "",
    charge: str = "",
) -> dict:
    """调Drive。action=stir/settle/break/pass。
    drive_key：九维之一 attachment/libido/possessiveness/reflection/stewardship/curiosity/social/fatigue/stress。
    thought：念头主通道，有字自动进池。
    chord：可选和弦枚举（C6/Am7/Gsus4/Dmaj7/Amaj7/Fmaj7/Fmaj7#11/Gmaj7/Dm7/Em7/F#dim/Bm7b5）。
    discernment/territorial/clutch/strain/charge：可选手感 0-1。
    stir 还可带 delta。"""
    action = (action or "").strip().lower()
    signal_kwargs = dict(
        chord=chord, discernment=discernment, territorial=territorial,
        clutch=clutch, strain=strain, charge=charge,
    )
    if action == "stir":
        return stir(drive_key, delta=delta, thought=thought, **signal_kwargs)
    if action == "settle":
        return settle(drive_key, thought=thought, **signal_kwargs)
    if action == "break":
        return break_drive(drive_key, thought=thought, **signal_kwargs)
    if action == "pass":
        return pass_drive(drive_key, thought=thought, **signal_kwargs)
    return {"ok": False, "error": "action must be stir/settle/break/pass"}

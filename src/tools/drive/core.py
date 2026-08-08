"""
========================================
tools/drive/core.py — desire engine 辅助逻辑
========================================

这个文件收纳 drive / undercurrent 两个工具共用的全部辅助函数与
desire engine 封装层。desire engine 实例 (DesireEngine) 在 server.py
启动期创建并通过 init_desire() 注入本模块；工具模块通过
``from .core import ...`` 调用。

关键行为：
- 持有 desire engine 实例引用（_desire），由 init_desire() 写入
- 提供 _undercurrent_state / _stir / _settle / _break_drive / _pass_drive
  四个 action 路径和 weather/signal hint 全部辅助
- _num / _sorted_thoughts 是纯工具函数

不做什么（边界）：
- 不创建 DesireEngine 实例（server.py 负责）
- 不注册 MCP 工具（__init__.py 负责）
- 不访问 bucket_mgr / dehydrator（那些由 _runtime 提供，本模块不用）

对外暴露：init_desire / desire / undercurrent_state /
         stir / settle / break_drive / pass_drive
========================================
"""

from __future__ import annotations

import logging
from typing import Optional

from desire_engine import (
    CHORD_KEYS,
    DRIVE_BASELINES,
    DRIVE_KEYS,
    DRIVE_EVENT_SCHEMA,
    DesireEngine,
    normalize_drive_key,
    _normalize_chord,
)

logger = logging.getLogger(__name__)

# --- Desire engine 实例，由 server.py 通过 init_desire() 注入 ---
_desire: Optional[DesireEngine] = None


def init_desire(engine: DesireEngine) -> None:
    """server.py 在创建好 DesireEngine 后调用一次，把引用写到本模块。"""
    global _desire
    _desire = engine


def desire() -> DesireEngine:
    """返回 desire engine 实例（工具模块内部用）。"""
    if _desire is None:
        raise RuntimeError("desire engine not initialized — call init_desire() first")
    return _desire


# ==========================================================
# 纯工具函数
# ==========================================================

def _num(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sorted_thoughts(state: dict) -> list:
    thoughts = state.get("thoughts") if isinstance(state.get("thoughts"), list) else []
    return sorted(
        [t for t in thoughts if isinstance(t, dict)],
        key=lambda t: _num(t.get("born_at"), 0.0),
        reverse=True,
    )


# ==========================================================
# undertow / undercurrent 状态展开
# ==========================================================

def _undertow_snapshot(state: dict) -> tuple:
    drives = state.get("drives") if isinstance(state.get("drives"), dict) else {}
    if not drives:
        return "", 0.0, 0.0
    candidates = {
        key: _num(value) - _num(DRIVE_BASELINES.get(key))
        for key, value in drives.items()
        if key in DRIVE_BASELINES and key != "fatigue"
    }
    d = max(candidates, key=candidates.get, default="")
    if not d:
        return "", 0.0, 0.0
    return d, round(candidates[d], 3), round(_num(drives.get(d)), 3)


def undercurrent_state(state: dict) -> dict:
    state = state if isinstance(state, dict) else {}
    weather = state.get("pulse_weather") if isinstance(state.get("pulse_weather"), dict) else {}
    effective = state.get("effective_pa_na") if isinstance(state.get("effective_pa_na"), dict) else {}
    source_weather = weather or effective
    chemistry = source_weather.get("chord_chemistry") if isinstance(source_weather.get("chord_chemistry"), dict) else {}
    core = source_weather.get("chemistry_core") or chemistry.get("core") or {}
    route = source_weather.get("chemistry_route") or chemistry.get("route") or {}
    thoughts = _sorted_thoughts(state)
    drives = state.get("drives") if isinstance(state.get("drives"), dict) else {}
    drive_order = [k for k in DRIVE_KEYS if k in drives] + [k for k in drives if k not in DRIVE_KEYS]
    undertow_drive, undertow_pressure, undertow_raw = _undertow_snapshot(state)
    if not undertow_drive:
        undertow_drive = str(weather.get("undertow") or "").strip()
        undertow_pressure = _num(weather.get("undertow_value"))
        undertow_raw = _num(weather.get("undertow_raw_value"), _num(drives.get(undertow_drive)))
    return {
        "Drive": {k: round(_num(drives.get(k)), 3) for k in drive_order},
        "Activation": {
            k: round(_num((state.get("effective_activations") or {}).get(k)), 3)
            for k in drive_order
        },
        "Undertow": {
            "drive": undertow_drive,
            "pressure": round(undertow_pressure, 3),
            "raw": round(undertow_raw, 3),
        },
        "Affect": {
            "Warmth": round(_num(source_weather.get("warmth"), _num(effective.get("effective_PA"), 0.0)), 3),
            "Shadow": round(abs(_num(source_weather.get("shadow"), _num(effective.get("effective_NA"), 0.0))), 3),
            "Longing": round(_num(source_weather.get("longing"), _num(state.get("longing"), 0.0)), 3),
        },
        "Chemistry": {
            "Charge": round(_num(core.get("charge")), 3),
            "Clutch": round(_num(core.get("clutch")), 3),
            "Strain": round(_num(core.get("strain")), 3),
            "Vector": route.get("vector") or "hover",
        },
        "Thought Pool": [
            {
                "index": i + 2,
                "drive": t.get("drive"),
                "kind": t.get("kind"),
                "strength": t.get("strength"),
                "text": str(t.get("text") or "").strip().replace("\n", " "),
            }
            for i, t in enumerate(thoughts[1:8])
            if str(t.get("text") or "").strip()
        ],
    }


# ==========================================================
# Signal hints
# ==========================================================

SIGNAL_HINT_KEYS = {
    "discernment": ("discernment", "doubt", "uncertain"),
    "territorial": ("territorial", "boundary", "replacement alarm"),
    "clutch": ("clutch", "anchor", "grip"),
    "strain": ("strain", "tension", "pressure"),
    "charge": ("charge", "impulse", "activation"),
}
SIGNAL_LEVEL_VALUES = {"low": 0.35, "mid": 0.62, "high": 0.86}


def _normalize_signal_value(value, default: float = 0.0) -> float:
    text = str(value or "").strip().lower()
    if not text or text in {"none", "no", "false", "0"}:
        return 0.0
    if text in SIGNAL_LEVEL_VALUES:
        return SIGNAL_LEVEL_VALUES[text]
    try:
        number = float(text)
    except (TypeError, ValueError):
        return default
    if number <= 0:
        return 0.0
    return max(0.0, min(1.0, number))


def _explicit_signal_hints(**values) -> dict:
    hints = {}
    for key in SIGNAL_HINT_KEYS:
        value = _normalize_signal_value(values.get(key))
        if value > 0:
            hints[key] = round(value, 3)
    return hints


def _signal_hint_value(hints: dict, key: str) -> float:
    return _normalize_signal_value((hints or {}).get(key))


def _primary_drive_from_hints(hints: dict) -> str:
    candidates = {
        "discernment": "reflection",
        "territorial": "possessiveness",
        "clutch": "attachment",
        "strain": "stress",
        "charge": "curiosity",
    }
    best_key = ""
    best_value = 0.0
    for key in candidates:
        value = _signal_hint_value(hints, key)
        if value > best_value:
            best_key = key
            best_value = value
    return candidates.get(best_key, "reflection")


# ==========================================================
# Chord / thought pool / merge helpers
# ==========================================================

def _normalize_tool_chord(chord) -> str:
    if chord is None:
        return ""
    text = str(chord or "").strip()
    if not text:
        return ""
    if any(sep in text for sep in ("→", "->", " ", "，", ",")):
        return ""
    normalized = _normalize_chord(text)
    if normalized in CHORD_KEYS:
        return normalized
    return ""


def _pool_drive_thought(drive_key: str, thought: str, source: str) -> bool:
    text = (thought or "").strip()
    if not text:
        return False
    desire().add_thought(text, drive_key, strength=0.5, source=source)
    return True


def _apply_drive_action_weather(
    action: str,
    drive_key: str,
    thought: str = "",
    chord: str = "",
    signal_hints: dict | None = None,
) -> dict:
    meta: dict = {}
    chord = _normalize_tool_chord(chord)
    signal_hints = signal_hints or {}
    gesture = normalize_drive_key(drive_key) or str(drive_key or "").strip()

    if chord:
        try:
            echo = desire().apply_chord_echo(chord, source="thought")
            meta["chord_echo"] = True
            active = (echo or {}).get("active_chord") or chord
            if active:
                meta["active_chord"] = active
        except Exception as e:
            logger.warning(f"drive {action} chord echo failed: {e}")

    if not signal_hints:
        return meta

    discernment = _signal_hint_value(signal_hints, "discernment")
    territorial = _signal_hint_value(signal_hints, "territorial")
    clutch = _signal_hint_value(signal_hints, "clutch")
    strain = _signal_hint_value(signal_hints, "strain")
    charge = _signal_hint_value(signal_hints, "charge")
    peak = max(discernment, territorial, clutch, strain, charge)
    if peak <= 0:
        return meta

    brain = {
        "source": "manual",
        "target": "self",
        "grounding": "实",
        "anchor_target": "drive_thought",
        "drive_action": action,
        "gesture_drive": gesture,
    }
    if discernment:
        brain["discernment_alarm"] = discernment
    if territorial:
        brain["territorial_alarm"] = territorial
        brain["territorial_event"] = "drive_boundary"
        brain["anchor_target"] = "boundary"
    if clutch:
        brain["closeness_pull"] = clutch
    if strain:
        brain["tension_load"] = strain
        brain["inward_pull"] = max(float(brain.get("inward_pull", 0.0) or 0.0), strain * 0.65)
    if charge:
        brain["novelty_pull"] = max(float(brain.get("novelty_pull", 0.0) or 0.0), charge)
        brain["expression_pressure"] = max(
            float(brain.get("expression_pressure", 0.0) or 0.0), charge * 0.7
        )

    primary_drive = _primary_drive_from_hints(signal_hints)
    same_as_gesture = bool(primary_drive and primary_drive == gesture)
    if same_as_gesture:
        ranked = sorted(
            (
                ("discernment", discernment, "reflection"),
                ("territorial", territorial, "possessiveness"),
                ("clutch", clutch, "attachment"),
                ("strain", strain, "stress"),
                ("charge", charge, "curiosity"),
            ),
            key=lambda row: row[1],
            reverse=True,
        )
        for _name, value, mapped in ranked:
            if value > 0 and mapped != gesture:
                primary_drive = mapped
                same_as_gesture = False
                break

    intensity = peak
    if action == "stir":
        intensity *= 0.55
    elif action in {"settle", "break", "pass"}:
        intensity *= 0.45
    if same_as_gesture:
        intensity *= 0.30

    try:
        event = {
            "schema_version": DRIVE_EVENT_SCHEMA,
            "source": "manual",
            "primary_drive": primary_drive or None,
            "secondary_drives": {},
            "intensity": intensity,
            "confidence": 0.78,
            "agency": 0.80,
            "event_label": f"drive_{action}_signal",
            "brain": brain,
            "evidence": [str(thought or "").strip()[:180]] if str(thought or "").strip() else [f"{action}:{gesture}"],
        }
        applied = desire().apply_drive_event(event)
        meta["signal_weather"] = True
        if isinstance(applied, dict) and applied.get("primary_drive"):
            meta["signal_primary"] = applied.get("primary_drive")
    except Exception as e:
        logger.warning(f"drive {action} signal weather failed: {e}")
    return meta


def _merge_drive_result(result, *, pooled: bool = False, weather_meta: dict | None = None,
                        pulse_engaged: dict | None = None) -> dict:
    if not isinstance(result, dict):
        result = {"result": result}
    if pooled:
        result["thought_pooled"] = True
    if weather_meta:
        if weather_meta.get("chord_echo"):
            result["chord_echo"] = True
            if weather_meta.get("active_chord"):
                result["active_chord"] = weather_meta["active_chord"]
        if weather_meta.get("signal_weather"):
            result["signal_weather"] = True
            if weather_meta.get("signal_primary"):
                result["signal_primary"] = weather_meta["signal_primary"]
    if pulse_engaged:
        result["pulse_engaged"] = pulse_engaged
    return result


def _maybe_engage_pulse(via: str, drive_key: str = "") -> dict | None:
    try:
        return desire().engage_pulse_pending(via=via, drive_key=drive_key)
    except Exception as e:
        logger.warning(f"engage_pulse_pending failed: {e}")
        return None


# ==========================================================
# 四个 action 路径
# ==========================================================

def stir(drive_key, delta=0.18, thought="", chord=None,
         discernment="", territorial="", clutch="", strain="", charge=""):
    signal_hints = _explicit_signal_hints(
        discernment=discernment, territorial=territorial,
        clutch=clutch, strain=strain, charge=charge,
    )
    if str(drive_key or "").strip().lower() == "attachment" and thought.strip():
        delta *= 0.30
    result = desire().pulse(drive_key, delta, chord="")
    pooled = _pool_drive_thought(drive_key, thought, source="stir")
    weather_meta = _apply_drive_action_weather(
        "stir", drive_key, thought=thought, chord=chord, signal_hints=signal_hints
    )
    engaged = _maybe_engage_pulse("stir", drive_key)
    return _merge_drive_result(result, pooled=pooled, weather_meta=weather_meta, pulse_engaged=engaged)


def settle(drive_key, thought="", chord=None,
           discernment="", territorial="", clutch="", strain="", charge=""):
    signal_hints = _explicit_signal_hints(
        discernment=discernment, territorial=territorial,
        clutch=clutch, strain=strain, charge=charge,
    )
    result = desire().satisfy(drive_key)
    pooled = _pool_drive_thought(drive_key, thought, source="settle")
    weather_meta = _apply_drive_action_weather(
        "settle", drive_key, thought=thought, chord=chord, signal_hints=signal_hints
    )
    engaged = _maybe_engage_pulse("settle", drive_key)
    return _merge_drive_result(result, pooled=pooled, weather_meta=weather_meta, pulse_engaged=engaged)


def break_drive(drive_key, thought="", chord=None,
                discernment="", territorial="", clutch="", strain="", charge=""):
    text = (thought or "").strip()
    signal_hints = _explicit_signal_hints(
        discernment=discernment, territorial=territorial,
        clutch=clutch, strain=strain, charge=charge,
    )
    result = desire().refuse(drive_key, reason=text or None)
    pooled = _pool_drive_thought(drive_key, text, source="break")
    weather_meta = _apply_drive_action_weather(
        "break", drive_key, thought=text, chord=chord, signal_hints=signal_hints
    )
    engaged = _maybe_engage_pulse("break", drive_key)
    return _merge_drive_result(result, pooled=pooled, weather_meta=weather_meta, pulse_engaged=engaged)


def pass_drive(drive_key, thought="", chord=None,
               discernment="", territorial="", clutch="", strain="", charge=""):
    text = (thought or "").strip()
    signal_hints = _explicit_signal_hints(
        discernment=discernment, territorial=territorial,
        clutch=clutch, strain=strain, charge=charge,
    )
    result = desire().pass_intent(drive_key, reason=text or None)
    pooled = _pool_drive_thought(drive_key, text, source="pass")
    weather_meta = _apply_drive_action_weather(
        "pass", drive_key, thought=text, chord=chord, signal_hints=signal_hints
    )
    engaged = _maybe_engage_pulse("pass", drive_key)
    return _merge_drive_result(result, pooled=pooled, weather_meta=weather_meta, pulse_engaged=engaged)

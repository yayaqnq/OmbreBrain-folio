"""
========================================
web/drive.py — 驱动引擎 Dashboard API 端点
========================================

提供 /api/drive/state、/api/drive/events、/api/drive/action 三个路由，
供平板面板 console-drive.js 使用。

对外暴露：register(mcp)
========================================
"""

from starlette.responses import JSONResponse

from . import _shared as sh


def register(mcp) -> None:

    @mcp.custom_route("/api/drive/state", methods=["GET"])
    async def api_drive_state(request):
        """只读：当前 drive/intent/pa_na 等快照，不 tick。"""
        from tools.drive.core import desire, _undertow_snapshot, _num

        state = desire().state()
        try:
            thoughts = sorted(
                state.get("thoughts", []),
                key=lambda t: float(t.get("born_at", 0) or 0),
                reverse=True,
            )
            state["thoughts"] = thoughts
            weather = desire().weather_state()
            warmth = float(weather.get("effective_PA", state.get("pa_na", {}).get("PA", 0.5)))
            shadow = float(weather.get("effective_NA", state.get("pa_na", {}).get("NA", 0.2)))
            top_drive, _, undertow_raw_value = _undertow_snapshot(state)
            _activations = state.get("effective_activations") or state.get("drive_activations") or {}
            undertow_value = _num(
                _activations.get(top_drive) if isinstance(_activations, dict) else None,
                undertow_raw_value,
            )
            state["pulse_weather"] = {
                "undertow": top_drive,
                "undertow_value": round(undertow_value, 3),
                "undertow_raw_value": round(undertow_raw_value, 3),
                "warmth": round(warmth, 3),
                "shadow": round(shadow, 3),
                "current_chord": weather.get("current_chord", ""),
                "active_chord": weather.get("active_chord", ""),
            }
        except Exception:
            pass
        return JSONResponse(state)

    @mcp.custom_route("/api/drive/events", methods=["GET"])
    async def api_drive_events(request):
        """最近的 drive 事件记录。"""
        from tools.drive.core import desire

        try:
            limit = int(request.query_params.get("limit", "20"))
        except (TypeError, ValueError):
            limit = 20
        limit = max(1, min(100, limit))
        events = desire().store.recent_drive_events(limit=limit)
        return JSONResponse({"events": events})

    @mcp.custom_route("/api/drive/action", methods=["POST"])
    async def api_drive_action(request):
        """从面板触发 drive 动作。"""
        from tools.drive import dispatch_drive

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "bad json"}, status_code=400)
        action = str(body.get("action", "")).strip().lower()
        drive_key = str(body.get("drive_key", "")).strip()
        delta = float(body.get("delta", 0.18) or 0.18)
        thought = str(body.get("thought", "")).strip()
        if action not in ("stir", "settle", "break", "pass"):
            return JSONResponse({"error": "action must be stir/settle/break/pass"}, status_code=400)
        if not drive_key:
            return JSONResponse({"error": "invalid drive_key"}, status_code=400)
        result = dispatch_drive(action=action, drive_key=drive_key, delta=delta, thought=thought)
        return JSONResponse(result)

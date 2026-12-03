from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.auth_helpers import SESSION_COOKIE_NAME
from app.services.container import AppContainer

ws_router = APIRouter()


@ws_router.websocket("/ws/agent-activity")
async def agent_activity_ws(websocket: WebSocket) -> None:
    container: AppContainer = websocket.app.state.container
    ws_user_id = None
    ws_role = "admin"
    if container.config.auth_required:
        raw_session = websocket.cookies.get(SESSION_COOKIE_NAME)
        sess = container.auth_db.get_session(raw_session)
        if not sess:
            await websocket.close(code=1008, reason="Authentication required")
            return
        user, _ = sess
        if user.role not in ("admin", "faculty", "staff"):
            await websocket.close(code=1008, reason="Insufficient permissions")
            return
        ws_user_id = user.user_id
        ws_role = user.role
    await container.store.register_ws(websocket, user_id=ws_user_id, role=ws_role)
    try:
        # Send initial snapshot on connect
        status_snapshot = container.store.get_agents_status()
        events_uid = None if ws_role == "admin" else ws_user_id
        await websocket.send_json(
            {
                "type": "snapshot",
                "agents": [a.model_dump() for a in status_snapshot["agents"]],
                "active_workflow_id": status_snapshot["active_workflow_id"],
                "recent_events": [
                    e.model_dump()
                    for e in container.store.get_recent_events(limit=25, user_id=events_uid)
                ],
            }
        )
        while True:
            # Keep connection open; respond to client pings if sent
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        container.store.unregister_ws(websocket)
    except Exception:
        container.store.unregister_ws(websocket)

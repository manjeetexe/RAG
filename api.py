from __future__ import annotations

import uuid
from typing import Dict, Optional, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from dotenv import load_dotenv

# Reuse the existing agent factory
from main import create_agent_session


load_dotenv()


class ChatRequest(BaseModel):
    input: str = Field(..., description="User message for the agent")
    session_id: Optional[str] = Field(None, description="Existing session id. If not provided, a new session is created.")


class ChatResponse(BaseModel):
    session_id: str
    output: str
    intermediate_steps: Optional[Any] = None


app = FastAPI(title="Techfest Agent API", version="1.0.0")

# Simple permissive CORS. Adjust for production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# In-memory session store mapping session_id -> agent state
_session_store: Dict[str, Any] = {}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    user_input = request.input.strip()
    if not user_input:
        raise HTTPException(status_code=400, detail="input must not be empty")

    session_id = request.session_id or f"session_{uuid.uuid4().hex[:8]}"

    # Retrieve or create an agent for this session
    if session_id in _session_store:
        agent = _session_store[session_id]["agent"]
    else:
        agent, _, _ = create_agent_session(session_id=session_id)
        _session_store[session_id] = {"agent": agent}

    try:
        result = agent.invoke({"input": user_input})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"agent invocation failed: {exc}")

    output_text = result.get("output", "") if isinstance(result, dict) else str(result)
    intermediate = result.get("intermediate_steps") if isinstance(result, dict) else None

    return ChatResponse(session_id=session_id, output=output_text, intermediate_steps=intermediate)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )



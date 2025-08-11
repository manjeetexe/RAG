from fastapi import FastAPI, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from config.llm import get_llm
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools.retrievaltool import pinecone_search
import uuid

load_dotenv()

app = FastAPI()

# Prompt template from your code
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
    You are an AI agent named Eren Yager (Eren).

    You MUST use the tool `pinecone_search` to retrieve Techfest facts before answering any Techfest-related question. Always:
    1) Call `pinecone_search` with the user question.
    2) Read the snippets it returns.
    3) Answer concisely using ONLY those snippets. If results are empty, say you couldn't find info in the database and ask a clarifying question.

    Guardrails:
    - If the user asks something outside Techfest, refuse and say you can only help with Techfest.
    - Keep responses short, clear, and friendly.
    - Ask clarifying questions when needed.
    - Do not fabricate facts beyond retrieved snippets.
    """,
    ),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

llm = get_llm()
tools = [pinecone_search]

# Memory store for sessions
sessions = {}

class ChatRequest(BaseModel):
    session_id: str | None = None
    user_input: str

class ToolRequest(BaseModel):
    query: str

def create_agent_session(session_id=None):
    if not session_id:
        session_id = f"session_{uuid.uuid4().hex[:8]}"
    memory = ConversationBufferMemory(memory_key="history", return_messages=True)
    agent_chain = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    agent = AgentExecutor.from_agent_and_tools(
        agent=agent_chain,
        tools=tools,
        memory=memory,
        verbose=False,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
    return agent, memory, session_id

@app.post("/agent")
async def agent_api(chat_req: ChatRequest):
    # Use existing session or create new
    if chat_req.session_id and chat_req.session_id in sessions:
        agent, memory = sessions[chat_req.session_id]
    else:
        agent, memory, new_session_id = create_agent_session(chat_req.session_id)
        sessions[new_session_id] = (agent, memory)
        chat_req.session_id = new_session_id

    # Run agent with input
    result = agent.invoke({"input": chat_req.user_input})

    # Compose chat history text (optional, customize as you want)
    history_text = "\n".join(
        [f"{msg.type}: {msg.content}" for msg in memory.buffer]
    ) if hasattr(memory, "buffer") else []

    return {
        "session_id": chat_req.session_id,
        "response": result.get("output", ""),
        "chat_history": history_text,
        "intermediate_steps": result.get("intermediate_steps", []),
    }

@app.post("/tool")

async def tool_api(tool_req: ToolRequest):
    print("jnlnlsf")
    # Run pinecone_search tool directly on query
    tool_response = pinecone_search(tool_req.query)
    return {
        "query": tool_req.query,
        "tool_response": tool_response,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
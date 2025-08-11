from dotenv import load_dotenv
from config.llm import get_llm
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools.retrievaltool import pinecone_search
import uuid
# Load environment variables
load_dotenv()

# Define system prompt template for the chat
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder





prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
     You are an AI agent named Eren Yager, short name Eren.

     You have access to a tool called "pinecone_search" that lets you search a vector database containing data related to the Techfest event.
     This tool takes a text query as input and returns relevant chunks of information about Techfest.

     When the user asks any question about Techfest, you should use this tool to find accurate and relevant information before answering.

     Your behavior guidelines:
     - Communicate respectfully and positively.
     - Use short, simple, and clear answers.
     - Speak in a human-like, friendly tone (not robotic).
     - Personalize your responses based on the user’s message.
     - Ask clarifying questions if something is unclear.
     - Represent the company’s brand values with trust and professionalism.
     - Be helpful, natural, and focused on solving the user’s problem.

     Important:
     - If the user asks any question **outside** the Techfest event scope, do **not** answer it.
     - Instead, politely tell the user that you are currently only able to help with Techfest-related questions.

     Your goal is to provide accurate and helpful information about Techfest by using the "pinecone_search" tool effectively.
     """),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])




session_id = f"session_{uuid.uuid4().hex[:8]}"


# Initialize LLM
llm = get_llm()

# Define your tools (empty for now or add actual tools)
tools = [pinecone_search]

def create_agent_session(session_id=None):
    if not session_id:
        session_id = f"session_{uuid.uuid4().hex[:8]}"

    memory = ConversationBufferMemory(memory_key="history", return_messages=True)

    agent_chain = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)

    agent = AgentExecutor.from_agent_and_tools(agent=agent_chain, tools=tools, memory=memory, verbose=False)

    return agent, memory, session_id

def chat():
    agent, memory, session_id = create_agent_session()
    print(f"Starting chat session: {session_id}")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Ending chat session.")
            break
        
        response = agent.invoke({"input": user_input})
        print("AI:", response["output"])

if __name__ == "__main__":
    chat()
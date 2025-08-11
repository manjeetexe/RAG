# llm_connector.py
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_community.chat_models import ChatOpenAI, ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.llms.base import BaseLLM

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # can be: gemini, openai, claude

def get_llm() -> BaseLLM:
    if LLM_PROVIDER == "openai":
        return ChatOpenAI(
            model="gpt-4",
            temperature=0.7,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )

    elif LLM_PROVIDER == "claude":
        return ChatAnthropic(
            model="claude-3-opus-20240229",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY")
        )

    elif LLM_PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.3,
            google_api_key=os.getenv("GEMINI_API_KEY")
        )

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")
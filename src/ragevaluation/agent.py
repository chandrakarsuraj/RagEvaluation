


from dotenv import load_dotenv

# Load local credentials before LangChain constructs its model clients.
load_dotenv()

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_openai import ChatOpenAI

from src.ragevaluation.objects import Answer
from src.ragevaluation.prompt import system_agent_prompt
from src.ragevaluation.tools import collecting_info

llm = ChatOpenAI(model="gpt-6-luna", timeout=30, max_retries=0)

agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=Answer,
)


def ask(question: str) -> dict:
    """Answer a question about the PDF."""
    print("Waiting for the answer model...", flush=True)
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    structured_response = result["structured_response"]

    return {
        "answer": structured_response.answer,
        "context": structured_response.context,
    }




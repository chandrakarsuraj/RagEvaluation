


from src.ragevaluation.prompt import system_agent_prompt
from langchain_openai import ChatOpenAI
from src.ragevaluation.tools import collecting_info,last_retrieved_context

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from src.ragevaluation.objects import Answer
from rich import print

llm = ChatOpenAI(model="gpt-6-luna")

agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=Answer
)

def ask(question) -> dict:
    """ Answer the user's question about the pdf"""

    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    structured_response = result["structured_response"]

    return {
        "answer" : structured_response.answer,
        "context": structured_response.context
    } 




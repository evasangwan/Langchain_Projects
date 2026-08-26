from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch


llm = ChatOllama(
    model="llama3.1",
    temperature=0
)

tools = [
    TavilySearch(
        max_results=10
    )
]

agent = create_agent(
    model=llm,
    tools=tools
)


def main():

    prompt = """
    Find exactly 3 currently active AI Engineer job postings in the Bay Area
    that specifically mention LangChain.

    Search the web with a strong preference for LinkedIn job postings.

    For each job, return:

    1. Job title
    2. Company
    3. Location
    4. Whether it is remote, hybrid, or onsite
    5. A direct LinkedIn job posting URL
    6. A short explanation of why the job is relevant to LangChain

    Important requirements:
    - Prefer linkedin.com/jobs postings.
    - Do not give me generic LinkedIn search pages.
    - Do not invent URLs.
    - Only provide a LinkedIn URL if it appeared in the search results.
    - If fewer than 3 valid LinkedIn postings are found, say how many
      were actually found instead of making up additional jobs.
    """

    result = agent.invoke({
        "messages": [
            HumanMessage(content=prompt)
        ]
    })

    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()

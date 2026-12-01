
from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper

import os


llm = ChatGroq(model="openai/gpt-oss-20b", api_key=os.getenv("GROQ_API_KEY"))

@tool
def search_tool(query:str):
    
    """
        A search tool that uses Google Serper API to search for up-to-date information on the internet.
        
        Args: query : The question asked by the User
         
    """
    
    search = GoogleSerperAPIWrapper(serper_api_key= os.getenv("SERPER_API_KEY"))
    return search.run(query=query)


system_prompt = """ You are a search assistant which can search the up to date information on the google"""

agent = create_agent(
    model=llm,
    tools=[search_tool],
    system_prompt=system_prompt
)


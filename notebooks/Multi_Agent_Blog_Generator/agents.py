import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

#### Get LLM 
def get_llm(model_name : str = "openai/gpt-oss-20b", temperature: int = 0.5):
    api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(model=model_name, temperature=temperature, api_key=api_key)
    return llm

#### Researcher Agent 
researcher_prompt = ChatPromptTemplate.from_messages([
    {"role":"system", "content":""" 
        "You are a Research Agent. Given a blog topic and audience, produce a clear, "
        "structured research outline. Include: \n"
        " 1. 5-7 point blog should cover\n"
        "2. Important facts,examples or stats for each points \n"
        "3. Suggested angle or hooks \n"
        " Be concise . Use bullet points. Do not write full blog yet ."
    """},
    {"role":"user", "content": "Topic :{topic}, audience : {audience}, {revision_hints}, write the research outline now " } 
])


### Researcher Agent 
def researcher_agent(llm : ChatGroq, topic: str, audience: str, feedback: str = ""):
    revision_hints = f"The human provided this feedback on your previous research , please address it :{feedback}"
    if not feedback:
        revision_hints = "This is the first research request, no feedback yet"
        
    chain = researcher_prompt | llm
    result = chain.invoke({
        "topic": topic,
        "audience": audience,
        "revision_hints": revision_hints
    })
    
    return result.content


writer_prompt = ChatPromptTemplate.from_messages([
    {"role":"system", "content":""" 
        "You are a blog writer agent. Using the research notes provided , write a complete "
        "engaging blog post. \n"
        " Rules: \n"
        "- Length : 500-800 words \n"
        " - structure: catchy title, intro hook,3-5 section with h2 headings, conclusion \n"
        " - tone : clear, friendly , suited to the target audience\n"
        " - use markdown formatting\n"
        " - Do not add a word count line at the end\n"
    """},
    {"role":"user", "content": "Topic :{topic}, audience : {audience}, research_notes :{research} ,{revision_hints}, write the full blog post  now " } 
])


def writer_agent(llm : ChatGroq, topic: str, audience: str, research:str = "", feedback: str = ""):
    revision_hints = f"The human provided this feedback on your previous draft and asked for these changes {feedback}. so please apply all these changes during the writing of the blog"
    if not feedback:
        revision_hints = "This is the first research request, no feedback yet"
        
    chain = writer_prompt | llm
    result = chain.invoke({
        "topic": topic,
        "audience": audience,
        "research": research,
        "revision_hints": revision_hints
    })
    
    return result.content


editor_prompt = ChatPromptTemplate.from_messages([
    {"role":"system", "content":""" 
        "You are an editor agent - the final quality gate before publishing. \n"
        "Take the draft and published the final polished version. specifically: \n"
        " - fix grammar, spelling and akward phrasing \n"
        "- Tighten wordy sentences \n"
        " - Improve flow and transition between sections \n"
        " - make the title and intro more compelling if needed \n"
        " - keep the same structure and markdown formatting\n"
        " - blog wording should look like human not AI, and do not use any special characters and complex / fancy words. \n"
        "Output only the final polished blog post - no commentary"
    """},
    {"role":"user", "content": """Topic :{topic},Draft :{draft} Return the pulished blog post"""} 
])

def editor_agent(llm : ChatGroq, topic: str, draft:str = ""):
     
    chain = editor_prompt | llm
    result = chain.invoke({
        "topic": topic,
        "draft": draft,
    })
    
    return result.content
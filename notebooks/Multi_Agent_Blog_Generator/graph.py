
from langgraph.graph import START,END,StateGraph
from langgraph.types import interrupt,Command
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal

from states import BlogState
from agents import researcher_agent, writer_agent, editor_agent, get_llm

MAX_REVISION = 3


def researcher_node(state: BlogState):
    """ Researcher Agent generate( or revise ) the research outline"""
    llm = get_llm()
    research_data = researcher_agent(
        llm = llm,
        topic = state.topic,
        audience= state.audience,
        feedback = state.research_feedback
    )
    state.research = research_data
    state.research_feedback = ""
    
    return state

def human_review_research_node(state:BlogState):
    """ Pause and ask the human to approve or send the feedback """
    desicion = interrupt({
        "stage": "researcher_review",
        "research" : state.research,
        "instructions":(
            "Reply with 'approve' to continue to writing",
            "or describe what to change to send it back to the researcher"
        )
    })
    
    if isinstance(desicion, dict):
        action = desicion.get("action","approve")
        feedback = desicion.get("feedback","")
    else:
        text = str(desicion)
        action = "approve" if text.lower() in ["approve","approved","ok","yes",""] else "revise"
        feedback = "" if action == "approve" else text
        
    state.research_feedback = feedback
    return state

def writer_node(state:BlogState):
    """ Writer Agent generate( or revise ) the blog draft"""
    llm = get_llm()
    draft_data = writer_agent(
        llm = llm,
        topic= state.topic,
        audience=state.audience,
        research=state.research,
        feedback=state.draft_feedback
    )
    
    state.draft = draft_data
    state.draft_feedback = ""
    return state
    

def human_review_writer_node(state:BlogState):
    """ Pause and ask the human to approve or send the feedback """
    desicion = interrupt({
        "stage": "writer_review",
        "draft" : state.draft,
        "instructions":(
            "Reply with 'approve' to continue to send to the editor",
            "or describe what to change to send it back to the writer"
        )
    })
    
    if isinstance(desicion, dict):
        action = desicion.get("action","approve")
        feedback = desicion.get("feedback","")
    else:
        text = str(desicion)
        action = "approve" if text.lower() in ["approve","approved","ok","yes",""] else "revise"
        feedback = "" if action == "approve" else text
        
    state.draft_feedback = feedback
    return state


def editor_node(state:BlogState):
    llm = get_llm()
    final = editor_agent(
        llm = llm,
        topic = state.topic,
        draft= state.draft
    )
    
    state.final_blog = final
    return state


#### Conditional Edges

def route_after_research_review(state:BlogState) -> Literal["research","writer"]:
    if state.research_feedback:
        return "research"
    else:
        return "writer"
    

def route_after_writer_review(state:BlogState) -> Literal["edit","writer"]:
    if state.draft_feedback and state.revision_count < MAX_REVISION:
        return "writer"
    else:
        return "edit"
    
    
#### building graph

def Graph_builder():
    
    graph = StateGraph(BlogState)
    
    graph.add_node("research", researcher_node)
    graph.add_node("research_review", human_review_research_node)
    graph.add_node("writer", writer_node)
    graph.add_node("writer_review", human_review_writer_node)
    graph.add_node("edit", editor_node)
    
    
    graph.add_edge(START, "research")
    graph.add_edge("research", "research_review")
    graph.add_conditional_edges("research_review", route_after_research_review,{"research":"research", "writer":"writer"})
    graph.add_edge("writer","writer_review")
    graph.add_conditional_edges("writer_review", route_after_writer_review,{"writer":"writer", "edit":"edit"})
    graph.add_edge("edit", END)
    
    graph = graph.compile(checkpointer=InMemorySaver())
    return graph
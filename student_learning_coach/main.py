import os
from typing import TypedDict, Dict, Any, List
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class CoachState(TypedDict):
    student_goal: str
    current_skills: List[str]
    learning_style: str
    roadmap: str
    quiz_questions: str
    quiz_answers: str
    evaluation_result: str
    needs_simplification: bool
    simplified_concept: str
    iteration_count: int
    final_report: str

def get_llm():
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key and not api_key.startswith("your_"):
        try:
            return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)
        except Exception as e:
            print(f"Warning: Failed to initialize Gemini LLM ({e}). Using mock responses.")
    return None

def call_llm_or_mock(prompt: str, mock_response: str) -> str:
    llm = get_llm()
    if llm:
        try:
            res = llm.invoke(prompt)
            return str(res.content)
        except Exception as e:
            print(f"Error calling Gemini LLM ({e}). Falling back to mock response.")
    return mock_response

def curriculum_planner_node(state: CoachState) -> Dict[str, Any]:
    print("[Node: curriculum_planner] Planning Personalized Learning Curriculum...")
    goal = state.get("student_goal", "")
    skills = ", ".join(state.get("current_skills", []))
    style = state.get("learning_style", "visual")
    simplified = state.get("simplified_concept", "")
    
    prompt = f"""
    You are an expert Educational Consultant. Create a structured learning curriculum.
    If there are simplified conceptual notes from a previous iteration, integrate them as prerequisite steps.
    
    Student Goal: {goal}
    Current Skills: {skills}
    Learning Style: {style}
    Previous Simplified Notes: {simplified}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Custom Learning Roadmap
- **Module 1: Foundations of Asynchronous Programming**
  - Threading vs. Multiprocessing vs. Asyncio.
  - Understanding the Event Loop.
- **Module 2: LangGraph Core Structures**
  - State management, Nodes, and Edges.
- **Module 3: Advanced Cyclical Workflows**
  - Conditional routes and subgraphs.
"""
    roadmap = call_llm_or_mock(prompt, mock_response)
    return {"roadmap": roadmap}

def quiz_generator_node(state: CoachState) -> Dict[str, Any]:
    print("[Node: quiz_generator] Generating Assessment Quiz for Module 1...")
    roadmap = state.get("roadmap", "")
    
    prompt = f"""
    You are a Teacher. Generate a 2-question multiple choice quiz testing the first module of this curriculum:
    {roadmap}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Module 1 Assessment Quiz
1. **Which mechanism is the core engine of python's asyncio framework?**
   - A) Multi-threading
   - B) Event Loop
   - C) Subprocesses
2. **What does LangGraph's State do?**
   - A) Stores database variables
   - B) Acts as shared memory updated by Nodes
   - C) Deletes execution history
"""
    quiz = call_llm_or_mock(prompt, mock_response)
    return {"quiz_questions": quiz}

def quiz_evaluator_node(state: CoachState) -> Dict[str, Any]:
    print("[Node: quiz_evaluator] Evaluating Student's Answers...")
    questions = state.get("quiz_questions", "")
    answers = state.get("quiz_answers", "")
    iter_cnt = state.get("iteration_count", 0)
    
    prompt = f"""
    You are an Exam Grader. Compare the student's answers to the quiz questions.
    Decide if they passed or if they need simpler, foundational explanations.
    
    Questions:
    {questions}
    
    Student's Answers:
    {answers}
    
    Respond in clean Markdown and make sure to state if they need simplification.
    """
    
    # We will mock the scenario: student fails on first try (iteration == 0), passes on second try (iteration > 0)
    needs_simplification = True
    if iter_cnt > 0:
        needs_simplification = False
        
    evaluation = ""
    if needs_simplification:
        evaluation = "### Evaluation Results\nScore: 50%. Student struggled to define the Event Loop conceptually. Needs simplified analogy."
    else:
        evaluation = "### Evaluation Results\nScore: 100%. Student demonstrated solid conceptual understanding of the Event Loop and State management."
        
    return {
        "evaluation_result": evaluation,
        "needs_simplification": needs_simplification,
        "iteration_count": iter_cnt + 1
    }

def decision_router(state: CoachState) -> str:
    needs_simp = state.get("needs_simplification", False)
    iter_cnt = state.get("iteration_count", 0)
    print(f"[Decision Router] Evaluation status: Needs Simplification={needs_simp}, Iteration={iter_cnt}")
    
    if needs_simp and iter_cnt < 2:
        return "concept_simplifier"
    return "final_report"

def concept_simplifier_node(state: CoachState) -> Dict[str, Any]:
    print("[Node: concept_simplifier] Student struggled. Simplifying key concepts (ELI5)...")
    roadmap = state.get("roadmap", "")
    eval_res = state.get("evaluation_result", "")
    
    prompt = f"""
    You are an expert tutor. Explain the concepts the student failed in {eval_res} using an ELI5 (Explain Like I'm 5) analogy.
    
    Curriculum context:
    {roadmap}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### ELI5: The Event Loop & State
- **The Event Loop is like a busy Pizza Chef**: Instead of making one chef wait while a pizza bakes, the chef puts a pizza in the oven, starts prep on the next pizza, and checks the oven periodically. That's asynchronous!
- **State is like the Order Ticket**: The ticket moves from the order desk (Node 1) to the chef (Node 2) to the delivery driver (Node 3). Each person writes updates on the same ticket, so everyone knows the pizza status.
"""
    simplified = call_llm_or_mock(prompt, mock_response)
    return {"simplified_concept": simplified}

def report_compiler_node(state: CoachState) -> Dict[str, Any]:
    print("[Node: report_compiler] Compiling final Learning Coach Report...")
    roadmap = state.get("roadmap", "")
    simplified = state.get("simplified_concept", "")
    eval_res = state.get("evaluation_result", "")
    iter_cnt = state.get("iteration_count", 0)
    
    prompt = f"""
    You are the Learning Coach Coordinator. Compile the final student profile and roadmap.
    Include:
    1. Study overview.
    2. Final Roadmap.
    3. Conceptual Simplifiers (if generated).
    4. Progress metrics.
    
    Roadmap: {roadmap}
    Simplified Concept: {simplified}
    Evaluation: {eval_res}
    """
    
    mock_response = f"""# STUDY PROGRAM SUMMARY & ADAPTIVE ROADMAP
    
## 1. Study Plan Overview
Personalized roadmap designed to master LangGraph multi-agent structures.

## 2. Updated Learning Roadmap
{roadmap}

## 3. Study Analogy Sheet (ELI5)
{simplified if simplified else "No simplification required. Student passed directly."}

## 4. Evaluation Progress
- **Assessment Results**: {eval_res}
- **Learning Iterations**: {iter_cnt}
- **Status**: **ACTIVE - CURRICULUM READY FOR STUDY**
"""
    report = call_llm_or_mock(prompt, mock_response)
    return {"final_report": report}

def build_coach():
    workflow = StateGraph(CoachState)
    
    # Add nodes
    workflow.add_node("curriculum_planner", curriculum_planner_node)
    workflow.add_node("quiz_generator", quiz_generator_node)
    workflow.add_node("quiz_evaluator", quiz_evaluator_node)
    workflow.add_node("concept_simplifier", concept_simplifier_node)
    workflow.add_node("report_compiler", report_compiler_node)
    
    # Setup graph flow
    workflow.set_entry_point("curriculum_planner")
    workflow.add_edge("curriculum_planner", "quiz_generator")
    workflow.add_edge("quiz_generator", "quiz_evaluator")
    
    # Cyclical routing logic
    workflow.add_conditional_edges("quiz_evaluator", decision_router, {
        "concept_simplifier": "concept_simplifier",
        "final_report": "report_compiler"
    })
    
    workflow.add_edge("concept_simplifier", "curriculum_planner")
    workflow.add_edge("report_compiler", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_coach()
    print("Learning Coach Workflow Compiled Successfully.\n")
    
    sample_goal = "I want to build complex multi-agent apps using LangGraph but I am new to asyncio."
    sample_skills = ["Python basics", "REST APIs"]
    
    initial_state = {
        "student_goal": sample_goal,
        "current_skills": sample_skills,
        "learning_style": "practical",
        "roadmap": "",
        "quiz_questions": "",
        # Student's mock answers (e.g. wrong on Event Loop first)
        "quiz_answers": "1: I think it's A (multi-threading); 2: It's B (shared memory).",
        "evaluation_result": "",
        "needs_simplification": False,
        "simplified_concept": "",
        "iteration_count": 0,
        "final_report": ""
    }
    
    print("--- Running Learning Coach Workflow ---")
    result = app.invoke(initial_state)
    print("\n--- Final Learning Coach Report ---")
    print(result.get("final_report"))

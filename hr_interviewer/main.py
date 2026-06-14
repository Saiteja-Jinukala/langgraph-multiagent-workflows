import os
import operator
from typing import TypedDict, Annotated, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class InterviewState(TypedDict):
    messages: Annotated[list, operator.add]
    job_description: str
    candidate_info: str
    jd_analysis: str
    experience_mapping: str
    behavioral_evaluation: str
    technical_evaluation: str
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

def jd_analyst_node(state: InterviewState) -> Dict[str, Any]:
    print("[Node: jd_analyst] Analyzing Job Description...")
    jd = state.get("job_description", "")
    
    prompt = f"""
    You are an expert HR Recruitment Analyst. Analyze the following Job Description (JD).
    Identify:
    1. Key Technical Skills required.
    2. Minimum Experience levels.
    3. Primary Job Responsibilities.
    
    Job Description:
    {jd}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Job Description Analysis
- **Key Technical Skills**: Python, LangGraph, LLM integration, FastAPI, PostgreSQL.
- **Experience Requirement**: Senior Python Engineer (typically 5+ years).
- **Key Responsibilities**: Design multi-agent system graphs, build backends with FastAPI, design PostgreSQL schema structures.
"""
    
    analysis = call_llm_or_mock(prompt, mock_response)
    return {
        "jd_analysis": analysis,
        "messages": [AIMessage(content="Analyzed the Job Description and extracted key requirements.")]
    }

def experience_mapper_node(state: InterviewState) -> Dict[str, Any]:
    print("[Node: experience_mapper] Mapping Candidate Profile against JD...")
    candidate = state.get("candidate_info", "")
    jd_analysis = state.get("jd_analysis", "")
    
    prompt = f"""
    You are an HR Experience Matcher. Compare the Candidate's Profile with the Job Description Analysis.
    Identify:
    1. Direct skill matches.
    2. Core skill gaps (missing experience or technologies).
    3. Relevance of their past projects.
    
    JD Analysis:
    {jd_analysis}
    
    Candidate Profile:
    {candidate}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Experience & Skill Mapping
- **Direct Matches**: Python (5 years), REST API development (FastAPI/Flask), PostgreSQL, Docker.
- **Skill Gaps**: No direct mentions of LangGraph (candidate has built LLM systems using LangChain, but not LangGraph specifically).
- **Project Relevance**: High relevance; candidate has built LLM-driven applications and designed database backends.
"""
    
    mapping = call_llm_or_mock(prompt, mock_response)
    return {
        "experience_mapping": mapping,
        "messages": [AIMessage(content="Completed candidate experience and skill matching.")]
    }

def behavioral_evaluator_node(state: InterviewState) -> Dict[str, Any]:
    print("[Node: behavioral_evaluator] Evaluating Behavioral Fit...")
    candidate = state.get("candidate_info", "")
    
    prompt = f"""
    You are an HR Behavioral Coach. Assess the candidate's soft skills and cultural fit based on their background.
    Identify:
    1. Core strengths (e.g., leadership, autonomy, teamwork).
    2. Potential communication or work style flags.
    
    Candidate Profile:
    {candidate}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Behavioral Evaluation
- **Strengths**: High autonomy; has demonstrated project ownership as a senior contributor.
- **Areas to Probe**: Verify if candidate is comfortable in collaborative, fast-paced team environments, given highly autonomous background.
"""
    
    eval_res = call_llm_or_mock(prompt, mock_response)
    return {
        "behavioral_evaluation": eval_res,
        "messages": [AIMessage(content="Completed candidate behavioral evaluation.")]
    }

def technical_evaluator_node(state: InterviewState) -> Dict[str, Any]:
    print("[Node: technical_evaluator] Evaluating Technical Capability...")
    candidate = state.get("candidate_info", "")
    jd_analysis = state.get("jd_analysis", "")
    
    prompt = f"""
    You are a Lead Technical Architect. Assess the candidate's technical skills relative to the job requirements.
    Identify:
    1. Technical depth in core technologies.
    2. Specific architectural questions to ask during the live interview to test their depth.
    
    JD Analysis:
    {jd_analysis}
    
    Candidate Profile:
    {candidate}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Technical Competency Assessment
- **Competency Rating**: 8.5/10. Strong background in core backend engineering, API designs, and databases.
- **Suggested Interview Questions**:
  1. *How do you transition a linear LangChain pipeline to a LangGraph StateGraph?*
  2. *Explain your design process for indexing and optimizing PostgreSQL queries for LLM history.*
"""
    
    eval_res = call_llm_or_mock(prompt, mock_response)
    return {
        "technical_evaluation": eval_res,
        "messages": [AIMessage(content="Completed candidate technical capability assessment.")]
    }

def brain_evaluator_node(state: InterviewState) -> Dict[str, Any]:
    print("[Node: brain_evaluator] Compiling Final Interview Evaluation Report...")
    candidate = state.get("candidate_info", "")
    jd_analysis = state.get("jd_analysis", "")
    exp_mapping = state.get("experience_mapping", "")
    behavioral = state.get("behavioral_evaluation", "")
    tech = state.get("technical_evaluation", "")
    
    prompt = f"""
    You are the Head of Hiring / Brain Evaluator. Review all evaluations and compile a final, comprehensive hiring report.
    Include:
    1. Candidate summary.
    2. Strengths vs. Weaknesses.
    3. Interview Decision (Hire / No Hire / Proceed to Next Round).
    4. Custom interview roadmap (questions to ask).
    
    Candidate Info:
    {candidate}
    
    JD Analysis:
    {jd_analysis}
    
    Skill Mapping:
    {exp_mapping}
    
    Behavioral Report:
    {behavioral}
    
    Technical Report:
    {tech}
    
    Format the output as clean Markdown.
    """
    
    mock_response = """# HR CANDIDATE EVALUATION REPORT
    
## Candidate Summary
**Jane Doe** is a highly qualified candidate applying for the Senior Python Engineer role. She brings 5 years of strong backend experience, including substantial hands-on experience building LLM pipelines.

## Key Evaluations
- **Technical Competency**: Outstanding backend and LangChain foundation. Requires a quick test of LangGraph familiarity.
- **Experience Alignment**: Matches 90% of technical requirements.
- **Cultural Fit**: Demonstrates maturity, ownership, and technical leadership.

## Hiring Decision: **PROCEED TO TECH PANEL INTERVIEW**

## Suggested Interview Roadmap
1. **LangGraph State Management**: Ask the candidate to explain how they would handle cyclical steps in an agent workflow.
2. **Database Optimization**: Have them walk through database optimizations in PostgreSQL for real-time AI memory tracking.
3. **Collaboration Patterns**: Probe into details of active team collaboration and agile communication.
"""
    
    report = call_llm_or_mock(prompt, mock_response)
    return {
        "final_report": report,
        "messages": [AIMessage(content="Compiled final hiring decision report.")]
    }

def build_workflow():
    workflow = StateGraph(InterviewState)
    
    workflow.add_node("jd_analyst", jd_analyst_node)
    workflow.add_node("experience_mapper", experience_mapper_node)
    workflow.add_node("behavioral_evaluator", behavioral_evaluator_node)
    workflow.add_node("technical_evaluator", technical_evaluator_node)
    workflow.add_node("brain_evaluator", brain_evaluator_node)
    
    workflow.set_entry_point("jd_analyst")
    workflow.add_edge("jd_analyst", "experience_mapper")
    workflow.add_edge("experience_mapper", "behavioral_evaluator")
    workflow.add_edge("behavioral_evaluator", "technical_evaluator")
    workflow.add_edge("technical_evaluator", "brain_evaluator")
    workflow.add_edge("brain_evaluator", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_workflow()
    print("HR Interviewer Workflow Compiled Successfully.\n")
    
    sample_jd = "Senior Python Engineer with experience building LLM multi-agent graphs using LangGraph, FastAPI, and PostgreSQL."
    sample_candidate = "Jane Doe: 5 years experience as a Backend Python Developer. Built several LLM-driven applications using LangChain. Proficient in PostgreSQL and Docker."
    
    initial_state = {
        "messages": [HumanMessage(content="Start candidate evaluation process.")],
        "job_description": sample_jd,
        "candidate_info": sample_candidate,
        "jd_analysis": "",
        "experience_mapping": "",
        "behavioral_evaluation": "",
        "technical_evaluation": "",
        "final_report": ""
    }
    
    print("--- Running Workflow Test Execution ---")
    result = app.invoke(initial_state)
    print("\n--- Final Compiled Report ---")
    print(result.get("final_report"))

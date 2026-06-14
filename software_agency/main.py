import os
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class SoftwareAgencyState(TypedDict):
    user_requirement: str
    project_type: str
    architecture_plan: str
    backend_plan: str
    database_plan: str
    qa_plan: str
    review_report: str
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

def requirement_analyzer(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: req_analyzer] Analyzing User Requirements...")
    req = state.get("user_requirement", "")
    
    req_upper = req.upper()
    if "AI" in req_upper or "LLM" in req_upper or "CHATBOT" in req_upper or "AGENT" in req_upper:
        category = "AI"
    elif "WEB" in req_upper or "FRONTEND" in req_upper or "WEBSITE" in req_upper:
        category = "WEB"
    else:
        category = "ENTERPRISE"
        
    return {"project_type": category}

def project_classifier(state: SoftwareAgencyState) -> SoftwareAgencyState:
    print(f"[Node: classifier] Routing based on project type: {state.get('project_type')}")
    return state

def route_project(state: SoftwareAgencyState) -> str:
    ptype = state.get("project_type", "").upper()
    if "AI" in ptype:
        return "ai_architect"
    elif "WEB" in ptype:
        return "frontend_architect"
    return "enterprise_architect"

def ai_architect(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: ai_architect] Designing AI-focused System Architecture...")
    req = state.get("user_requirement", "")
    prompt = f"Design an AI agent system architecture for this requirement: {req}"
    mock = """### AI Stack Architecture
- **Orchestration**: LangGraph StateGraph.
- **LLM Integrations**: Google Gemini 1.5/2.0 Models.
- **Vector DB**: Pinecone or pgvector for semantic search.
- **Latency Control**: In-memory caching & rate-limit handling.
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"architecture_plan": plan}

def frontend_architect(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: frontend_architect] Designing Web-focused Frontend Architecture...")
    req = state.get("user_requirement", "")
    prompt = f"Design a Web application frontend architecture for this requirement: {req}"
    mock = """### Web/Frontend Architecture
- **Framework**: Next.js (React) with TailwindCSS.
- **State Management**: Zustand for global client-side state.
- **Data Fetching**: React Query for caching server state.
- **Deployment**: Vercel for instant CDN hosting.
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"architecture_plan": plan}

def enterprise_architect(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: enterprise_architect] Designing Enterprise Backend/Architecture...")
    req = state.get("user_requirement", "")
    prompt = f"Design an Enterprise software architecture for this requirement: {req}"
    mock = """### Enterprise System Architecture
- **Language**: Java / Spring Boot.
- **Design Pattern**: Microservices with API Gateway routing.
- **Message Broker**: Apache Kafka for event-driven integration.
- **Deployment**: Kubernetes cluster on AWS (EKS).
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"architecture_plan": plan}

def backend_agent(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: backend] Designing API and Backend Services...")
    req = state.get("user_requirement", "")
    arch = state.get("architecture_plan", "")
    prompt = f"Design backend endpoints and API routes based on: \nRequirement: {req}\nArchitecture: {arch}"
    mock = """### Backend API & Service Design
- **API Framework**: FastAPI (Python) or Spring Boot endpoints.
- **Endpoints**:
  - `POST /api/v1/jobs/submit`: Submit a multi-agent processing task.
  - `GET /api/v1/jobs/{id}/status`: Track execution progress.
  - `GET /api/v1/reports/{id}`: Fetch generated system designs.
- **Middleware**: JWT authentication and CORSMiddleware.
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"backend_plan": plan}

def database_agent(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: database] Designing Database Schema and Storage Strategy...")
    req = state.get("user_requirement", "")
    arch = state.get("architecture_plan", "")
    prompt = f"Design database tables and storage strategy based on: \nRequirement: {req}\nArchitecture: {arch}"
    mock = """### Database Schema & Storage Strategy
- **DBMS**: PostgreSQL.
- **Tables**:
  - `users`: id (UUID), email (VARCHAR), created_at (TIMESTAMP).
  - `jobs`: id (UUID), user_id (UUID), status (VARCHAR), metadata (JSONB).
  - `reports`: id (UUID), job_id (UUID), content (TEXT), compiled_at (TIMESTAMP).
- **Indexing**: B-Tree indices on `jobs(user_id)` and GIN index on `jobs(metadata)`.
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"database_plan": plan}

def qa_agent(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: qa_agent] Defining QA Test Suite and Edge Cases...")
    req = state.get("user_requirement", "")
    prompt = f"Design QA test strategy for this requirement: {req}"
    mock = """### Quality Assurance & Testing Plan
- **Unit Testing**: PyTest with mock API endpoints.
- **Integration Testing**: Test connection integrity between LLMs, FastAPIs, and PostgreSQL.
- **Edge Cases Checked**:
  - Handling of missing/expired API keys.
  - Rate limiting handling (HTTP 429) from LLM endpoints.
  - Malformed schema payloads in JSON requests.
"""
    plan = call_llm_or_mock(prompt, mock)
    return {"qa_plan": plan}

def spec_compiler_node(state: SoftwareAgencyState) -> Dict[str, Any]:
    print("[Node: spec_compiler] Compiling Final System Design Specification...")
    req = state.get("user_requirement", "")
    ptype = state.get("project_type", "")
    arch = state.get("architecture_plan", "")
    backend = state.get("backend_plan", "")
    db = state.get("database_plan", "")
    qa = state.get("qa_plan", "")
    
    prompt = f"""
    You are the Principal Architect. Compile a final System Specification document.
    Include all parts:
    1. Introduction and Project Type.
    2. System Architecture.
    3. Backend APIs.
    4. Database Schema.
    5. QA Strategy.
    
    Project Type: {ptype}
    Architecture Plan: {arch}
    Backend Plan: {backend}
    Database Plan: {db}
    QA Plan: {qa}
    """
    
    mock_response = f"""# SYSTEM SPECIFICATION: {ptype} APPLICATION
    
## 1. Project Overview & Requirements
*Goal*: Design a robust framework to satisfy the client's request: "{req}".
*Category*: {ptype}

## 2. System Architecture Plan
{arch}

## 3. Backend & API Services
{backend}

## 4. Database Schema & Storage
{db}

## 5. QA & Testing Suite
{qa}
"""
    
    final = call_llm_or_mock(prompt, mock_response)
    return {"final_report": final}

def build_agency():
    workflow = StateGraph(SoftwareAgencyState)
    
    workflow.add_node("req_analyzer", requirement_analyzer)
    workflow.add_node("classifier", project_classifier)
    workflow.add_node("ai_architect", ai_architect)
    workflow.add_node("frontend_architect", frontend_architect)
    workflow.add_node("enterprise_architect", enterprise_architect)
    workflow.add_node("backend", backend_agent)
    workflow.add_node("database", database_agent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("spec_compiler", spec_compiler_node)

    workflow.set_entry_point("req_analyzer")
    workflow.add_edge("req_analyzer", "classifier")
    workflow.add_conditional_edges("classifier", route_project)

    for arch in ["ai_architect", "frontend_architect", "enterprise_architect"]:
        workflow.add_edge(arch, "backend")

    workflow.add_edge("backend", "database")
    workflow.add_edge("database", "qa_agent")
    workflow.add_edge("qa_agent", "spec_compiler")
    workflow.add_edge("spec_compiler", END)

    return workflow.compile()

if __name__ == "__main__":
    app = build_agency()
    print("Software Agency Multi-Agent System compiled successfully.\n")
    
    sample_req = "We need an AI Chatbot that runs on our corporate website, accesses our Postgres product catalog, and handles customer support queries."
    
    initial_state = {
        "user_requirement": sample_req,
        "project_type": "",
        "architecture_plan": "",
        "backend_plan": "",
        "database_plan": "",
        "qa_plan": "",
        "review_report": "",
        "final_report": ""
    }
    
    print("--- Running Agency Workflow Execution ---")
    result = app.invoke(initial_state)
    print("\n--- Final System Specification Document ---")
    print(result.get("final_report"))

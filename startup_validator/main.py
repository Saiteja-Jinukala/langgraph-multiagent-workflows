import os
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class StartupState(TypedDict):
    idea: str
    target_audience: str
    market_analysis: str
    risk_assessment: str
    validation_score: int
    pivot_suggestions: str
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

def idea_refiner_node(state: StartupState) -> Dict[str, Any]:
    print(f"[Node: idea_refiner] Refining Startup Idea (Iteration {state.get('iteration_count', 0) + 1})...")
    idea = state.get("idea", "")
    pivot = state.get("pivot_suggestions", "")
    
    prompt = f"""
    You are a Startup Incubator Director. Standardize and refine this startup idea.
    If there are pivot suggestions from a previous run, incorporate them to make the idea stronger.
    
    Startup Idea: {idea}
    Previous Pivot Suggestions: {pivot}
    
    Format the output as clean Markdown.
    """
    
    mock_response = f"""### Refined Startup Idea
*Concept*: An AI-powered personal grocery shopper and recipe builder. It scans local store databases, matches them with nutritional goals, and automates order checkout.
*Improvement*: Added automated coupon matching and dynamic recipe substitutions based on ingredients nearing expiration in user's home (pivoted to enhance retention).
"""
    refined_idea = call_llm_or_mock(prompt, mock_response)
    return {
        "idea": refined_idea,
        "iteration_count": state.get("iteration_count", 0) + 1
    }

def market_researcher_node(state: StartupState) -> Dict[str, Any]:
    print("[Node: market_researcher] Conducting Market Analysis...")
    idea = state.get("idea", "")
    
    prompt = f"""
    You are a Market Research Analyst. Evaluate the market demand and landscape for this refined idea:
    {idea}
    
    Analyze:
    1. Target Audience size and characteristics.
    2. Primary competitors.
    3. Industry trends.
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Market Analysis Report
- **Target Market**: Busy urban professionals (aged 25-45) and health-conscious meal-planners. Est. market size: 15M households.
- **Competitors**: Instacart (broad shopper, no nutrition focus), PlateJoy (recipes, manual ordering).
- **Trends**: Surging interest in hyper-personalized nutrition and time-saving automated convenience.
"""
    analysis = call_llm_or_mock(prompt, mock_response)
    return {"market_analysis": analysis}

def risk_assessor_node(state: StartupState) -> Dict[str, Any]:
    print("[Node: risk_assessor] Performing Risk Assessment...")
    idea = state.get("idea", "")
    market = state.get("market_analysis", "")
    
    prompt = f"""
    You are a Venture Capital Risk Analyst. Conduct a risk assessment for this startup:
    Idea: {idea}
    Market: {market}
    
    Highlight:
    1. Technical hurdles.
    2. Customer acquisition costs (CAC) vs. Lifetime Value (LTV) risks.
    3. Regulatory/Compliance risks (e.g. food delivery, user health data).
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Risk Assessment Report
- **Technical Risk**: Integrating with disparate APIs of local regional grocery chains is complex.
- **CAC/LTV Risk**: High churn risk if meal recommendations become repetitive. Grocery delivery has thin margins.
- **Compliance**: Storage of user dietary/health preferences needs GDPR/CCPA standard data isolation.
"""
    risks = call_llm_or_mock(prompt, mock_response)
    
    # Calculate dummy validation score
    score = 70  # default for mock first run
    # If the iteration has already happened, boost the score
    iter_cnt = state.get("iteration_count", 0)
    if iter_cnt > 1:
        score = 85
        
    return {
        "risk_assessment": risks,
        "validation_score": score
    }

def decision_router(state: StartupState) -> str:
    score = state.get("validation_score", 0)
    iter_cnt = state.get("iteration_count", 0)
    print(f"[Decision Router] Current Validation Score: {score}/100. Iteration: {iter_cnt}")
    
    # Loop threshold: If score is under 75 and we have iterated less than 2 times, route to pivot advisor
    if score < 75 and iter_cnt < 2:
        return "pivot_advisor"
    return "final_report"

def pivot_advisor_node(state: StartupState) -> Dict[str, Any]:
    print("[Node: pivot_advisor] Formulating Pivot Advice to improve the startup model...")
    idea = state.get("idea", "")
    risks = state.get("risk_assessment", "")
    
    prompt = f"""
    You are a Startup Pivot Coach. Provide concrete advice on how to improve this business idea.
    Address the following risks:
    {risks}
    
    Suggest:
    1. Features to lower complexity.
    2. Alternative monetization schemes.
    3. Strategic shifts.
    
    Format the output as clean Markdown.
    """
    
    mock_response = """### Pivot Recommendation
- **Complexity reduction**: Instead of custom integration with all grocery stores, partner with a unified API provider like Whisk or Instacart Connect.
- **Monetization**: Introduce a B2B subscription model for wellness coaches and nutritionists to manage their clients' shopping directly, boosting retention.
"""
    pivot = call_llm_or_mock(prompt, mock_response)
    return {"pivot_suggestions": pivot}

def report_compiler_node(state: StartupState) -> Dict[str, Any]:
    print("[Node: report_compiler] Compiling final Startup Validation Report...")
    idea = state.get("idea", "")
    market = state.get("market_analysis", "")
    risks = state.get("risk_assessment", "")
    score = state.get("validation_score", 0)
    iter_cnt = state.get("iteration_count", 0)
    
    prompt = f"""
    You are the Lead Analyst. Create a comprehensive Startup Pitch & Validation Report.
    Summarize:
    1. Core business proposition.
    2. Market Analysis.
    3. Risk Assessment.
    4. Iterations taken.
    5. Final Go/No-Go Decision (Score: {score}).
    
    Refined Idea: {idea}
    Market Analysis: {market}
    Risk Assessment: {risks}
    """
    
    mock_response = f"""# STARTUP VALIDATION REPORT: AI GROCERY PAL
    
## 1. Executive Summary
An AI grocery planner targeting busy families and health enthusiasts.

## 2. Market Fit
- **Demand**: High. personal nutrition market is expanding at 15% CAGR.
- **Competition**: Differentiated by focusing heavily on meal plan automation and food-waste reduction.

## 3. Risks & Mitigations
- **API Complexity**: Solved by utilizing unified middleware integrations.
- **Regulatory**: Isolated health data vaults.

## 4. Evaluation Score: **{score}/100**
## 5. Iterations Conducted: {iter_cnt}
## 6. Go/No-Go Verdict: **GO (PROCEED TO MVP DEVELOPMENT)**
"""
    report = call_llm_or_mock(prompt, mock_response)
    return {"final_report": report}

def build_validator():
    workflow = StateGraph(StartupState)
    
    # Add nodes
    workflow.add_node("idea_refiner", idea_refiner_node)
    workflow.add_node("market_researcher", market_researcher_node)
    workflow.add_node("risk_assessor", risk_assessor_node)
    workflow.add_node("pivot_advisor", pivot_advisor_node)
    workflow.add_node("report_compiler", report_compiler_node)
    
    # Setup graph flow
    workflow.set_entry_point("idea_refiner")
    workflow.add_edge("idea_refiner", "market_researcher")
    workflow.add_edge("market_researcher", "risk_assessor")
    
    # Cyclical routing logic
    workflow.add_conditional_edges("risk_assessor", decision_router, {
        "pivot_advisor": "pivot_advisor",
        "final_report": "report_compiler"
    })
    
    workflow.add_edge("pivot_advisor", "idea_refiner")
    workflow.add_edge("report_compiler", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_validator()
    print("Startup Validator Workflow Compiled Successfully.\n")
    
    sample_pitch = "AI that checks what groceries you need and automatically buys them."
    
    initial_state = {
        "idea": sample_pitch,
        "target_audience": "",
        "market_analysis": "",
        "risk_assessment": "",
        "validation_score": 0,
        "pivot_suggestions": "",
        "iteration_count": 0,
        "final_report": ""
    }
    
    print("--- Running Startup Validation Cycle ---")
    result = app.invoke(initial_state)
    print("\n--- Final Startup Evaluation Report ---")
    print(result.get("final_report"))

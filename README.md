# LangGraph Multi-Agent Systems 🕸️

[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg?style=for-the-badge&logo=langchain)](https://github.com/langchain-ai/langgraph)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![Model](https://img.shields.io/badge/LLM-Gemini%202.0%20%2F%201.5-green.svg?style=for-the-badge&logo=google)](https://deepmind.google/technologies/gemini/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg?style=for-the-badge)](LICENSE)

An production-grade repository showcasing **State-Driven, Cyclical AI Workflows** engineered using LangGraph. Unlike traditional linear LLM chains, these systems model human-like reasoning via state-sharing, conditional routing, and iterative self-correcting loops.

---

## 📖 Project Overview

Modern business operations are rarely linear; they involve checks, balances, and feedback loops. This repository contains four distinct multi-agent systems designed to solve complex, non-linear workflows:

1. **💼 HR Interviewer & Evaluator**: A pipeline assessing candidates against job descriptions and compiling structured evaluations.
2. **🏢 Software Specification Agency**: An architecture builder that dynamically routes requests into specialized tech stacks to output a complete system design.
3. **🚀 Startup Incubator & Validator**: A cyclical feedback loop that critiques startup pitches, score-validates them, and enforces iterative pivot cycles.
4. **🎓 Adaptive Student Learning Coach**: An educational tutor that adaptively simplifies topics (using ELI5 analogies) and adjusts roadmaps based on quiz performance.

---

## 📂 Project Architecture & Diagrams

Each workflow is modeled as a stateful graph where nodes represent specialized agents (or tasks) and edges define the control flow.

### 1. HR Interviewer Pipeline
An assembly of specialized recruitment agents analyzing requirements, mapping skills, checking behavioral attributes, and grading candidates.

```mermaid
graph TD
    Start([Start Evaluation]) --> JD[jd_analyst: Analyzes Job Description]
    JD --> EM[experience_mapper: Maps Resume vs JD]
    EM --> BE[behavioral_evaluator: Evaluates Soft Skills]
    BE --> TE[technical_evaluator: Evaluates Competency]
    TE --> Compiler[brain_evaluator: Compiles Final Report]
    Compiler --> End([Output Final Report])

    style Start fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style End fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style Compiler fill:#27ae60,stroke:#2ecc71,stroke-width:2px,color:#fff
```

### 2. Software Specification Agency
A multi-agent design agency with conditional routing routing projects to specialized architects (AI, Web, or Enterprise) to build a unified system spec.

```mermaid
graph TD
    Start([Start Request]) --> Req[req_analyzer: Analyzes Requirements]
    Req --> Classify[classifier: Read Tech Type]
    Classify --> Route{Route Tech Stack}
    
    Route -->|AI| AI[ai_architect: Designs AI Stack]
    Route -->|Web| Web[frontend_architect: Designs Web Stack]
    Route -->|Enterprise| Ent[enterprise_architect: Designs Java/Microservices]
    
    AI --> BE[backend: Designs APIs]
    Web --> BE
    Ent --> BE
    
    BE --> DB[database: Designs Schema]
    DB --> QA[qa_agent: Defines Test Cases]
    QA --> Compiler[spec_compiler: Compiles Spec Doc]
    Compiler --> End([System Spec Output])

    style Route fill:#d35400,stroke:#e67e22,stroke-width:2px,color:#fff
    style Start fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style End fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style Compiler fill:#27ae60,stroke:#2ecc71,stroke-width:2px,color:#fff
```

### 3. Startup Incubator Loop (Cyclical Graph)
Demonstrates **graph cycles** in LangGraph. Ideas are analyzed and scored. If the score is low, the graph routes to a pivot coach and returns to the beginning to refine and re-evaluate.

```mermaid
graph TD
    Start([Pitch Idea]) --> Refine[idea_refiner: Refines Idea]
    Refine --> Market[market_researcher: Market Research]
    Market --> Risk[risk_assessor: Evaluates Risks & Score]
    Risk --> Decision{Score >= 75?}
    
    Decision -->|No: Low Score| Pivot[pivot_advisor: Proposes Business Pivots]
    Pivot --> Refine
    
    Decision -->|Yes: High Score| Compiler[report_compiler: Compiles Final Report]
    Compiler --> End([Incubator Report Output])

    style Decision fill:#d35400,stroke:#e67e22,stroke-width:2px,color:#fff
    style Pivot fill:#2980b9,stroke:#3498db,stroke-width:2px,color:#fff
    style Start fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style End fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style Compiler fill:#27ae60,stroke:#2ecc71,stroke-width:2px,color:#fff
```

### 4. Adaptive Student Learning Coach
An adaptive educational feedback loop. If quiz grades show gaps in understanding, a tutor node provides ELI5 analogy guides and adjusts the learning syllabus accordingly.

```mermaid
graph TD
    Start([Learning Goals]) --> Plan[curriculum_planner: Plans Syllabus]
    Plan --> Quiz[quiz_generator: Creates Quiz]
    Quiz --> Eval[quiz_evaluator: Grader & Score]
    Eval --> Route{Needs Simplification?}
    
    Route -->|Yes: Struggling| Simp[concept_simplifier: ELI5 Analogy Sheets]
    Simp --> Plan
    
    Route -->|No: Passed| Compiler[report_compiler: Compiles Summary]
    Compiler --> End([Adaptive Program Output])

    style Route fill:#d35400,stroke:#e67e22,stroke-width:2px,color:#fff
    style Simp fill:#2980b9,stroke:#3498db,stroke-width:2px,color:#fff
    style Start fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style End fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:#fff
    style Compiler fill:#27ae60,stroke:#2ecc71,stroke-width:2px,color:#fff
```

---

## ✨ Design Features & LangGraph Techniques

- **StateGraph Orchestration**: Robust management of shared context and execution transitions.
- **Dynamic Conditional Routing**: Decoupled routing logic that redirects execution flows based on agent findings or evaluations.
- **Self-Correcting Graph Cycles**: Backtracking and iteration execution structures (crucial for validation and learning systems).
- **Graceful Sandbox Executions**: Each script is designed with a sandbox test environment that runs out-of-the-box, providing realistic simulated outputs if no API keys are configured.

---

## 🛠️ Technologies Used

- **Framework**: [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain Core](https://github.com/langchain-ai/langchain)
- **AI Models**: Google Gemini models via `langchain-google-genai`
- **State Management**: Python Typing (`TypedDict`, `Annotated`, `operator.add`)
- **Environment**: `python-dotenv` for key management

---

## 🔧 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/langgraph-multiagent-workflows.git
   cd langgraph-multiagent-workflows
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys**:
   Create a `.env` file in the root directory (using `.env.example` as a template):
   ```env
   GEMINI_API_KEY=your-actual-api-key
   ```

---

## 🚀 Running the Workflows

You can run each workflow as a standalone sandbox script. They will automatically detect your API keys or run in structured simulator mode if keys are absent.

```bash
# Run the HR Recruitment & Candidate Evaluation Graph
python hr_interviewer/main.py

# Run the Software Spec Builder Graph (routes dynamically based on project type)
python software_agency/main.py

# Run the Startup Incubator Graph (loops until idea is validated)
python startup_validator/main.py

# Run the Adaptive Learning Coach Graph (simplifies content if student struggles)
python student_learning_coach/main.py
```

---

## 🔮 Future Improvements

- [ ] Add SQL-backed persistent checkpointing for multi-session execution.
- [ ] Incorporate LangSmith tracers for deep visual debugging of graph steps.
- [ ] Build a frontend visualizer showing graph path activation in real-time.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.


# UPSC Essay Evaluation Agent --- LangGraph + Groq + LangSmith

A parallel essay-evaluation workflow built with **LangGraph**, **Groq**,
**Pydantic**, and **LangSmith**.

The application evaluates an essay across three dimensions:

1.  **Language quality** --- grammar, vocabulary, spelling, sentence
    formation, and writing style.
2.  **Depth of analysis** --- arguments, examples, critical thinking,
    and coverage of the topic.
3.  **Clarity of thought** --- logical flow, coherence, organization,
    and readability.

The three evaluations run as parallel LangGraph nodes. A final node
combines their feedback and calculates the average score.

------------------------------------------------------------------------

## 1. Project overview

### What this project does

Given an essay, the workflow: - sends the essay to three independent
evaluation nodes; - asks each node to return structured feedback and a
score out of 10; - merges the three scores into a shared state; -
generates an overall evaluation from the individual feedback; -
calculates the average score; - optionally records execution traces in
LangSmith.

### Technologies used

  Technology       Purpose
  ---------------- -----------------------------------------
  Python           Main programming language
  LangGraph        Defines and executes the workflow graph
  LangChain Core   Prompting and runnable interfaces
  LangChain-Groq   Connects the application to Groq models
  Groq             LLM inference
  Pydantic         Validates structured evaluation output
  LangSmith        Tracing, debugging, and observability
  python-dotenv    Loads API keys and settings from `.env`

### High-level workflow

``` text
                         Input Essay
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
       Language Node    Analysis Node    Clarity Node
              |               |               |
              +---------------+---------------+
                              |
                       Final Evaluation
                              |
                +-------------+-------------+
                |                           |
          Overall Feedback             Average Score
                |                           |
                +-------------+-------------+
                              |
                              v
                         Final Result
```

The three evaluation nodes are independent and can execute in parallel.
The final evaluation node runs after all three have completed.

------------------------------------------------------------------------

## 2. Requirements

-   Python 3.10 or later is recommended.
-   A Groq API key.
-   A LangSmith API key if tracing is required.
-   Internet access to call the Groq API and, when enabled, LangSmith.

Check your Python version:

``` powershell
python --version
```

------------------------------------------------------------------------

## 3. Installation

### Step 1 --- Create a project folder

``` powershell
mkdir langsmith-masterclass
cd langsmith-masterclass
```

If you already have this project folder, open that folder instead.

### Step 2 --- Create a virtual environment

``` powershell
python -m venv langsmith
```

### Step 3 --- Activate the environment

``` powershell
.\langsmith\Scripts\Activate.ps1
```

If PowerShell blocks activation, use this for the current terminal
session:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\langsmith\Scripts\Activate.ps1
```

### Step 4 --- Install dependencies

``` powershell
python -m pip install -U langgraph langchain-core langchain-groq pydantic python-dotenv langsmith
```

------------------------------------------------------------------------

## 4. Environment variables

Create a file named `.env` in the project root.

``` env
GROQ_API_KEY=your_groq_api_key

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=UPSC Essay Evaluation
```

Replace the placeholders with your own keys.

-   Groq API key: https://console.groq.com/keys
-   LangSmith: https://smith.langchain.com/

**Security:** Never commit `.env` to GitHub or paste API keys into
source code. Add `.env` to `.gitignore`. If a key has been exposed,
revoke or rotate it.

Example `.gitignore` entries:

``` gitignore
.env
.env.*
!.env.example
langsmith/
__pycache__/
*.pyc
```

You may create `.env.example` with placeholder values to document the
required variables without exposing secrets.

------------------------------------------------------------------------

## 5. Project structure

A simple project layout:

``` text
langsmith-masterclass/
│
├── 5_langgraph.py
├── .env
├── .env.example
├── .gitignore
└── README.md
```

-   `5_langgraph.py` --- Pydantic schema, LangGraph state, evaluation
    nodes, graph construction, and invocation.
-   `.env` --- private API keys and tracing configuration.
-   `.env.example` --- environment-variable names with placeholder
    values.
-   `.gitignore` --- prevents secrets and generated files from being
    committed.
-   `README.md` --- project documentation.

------------------------------------------------------------------------

## 6. Core implementation

### 6.1 Load environment variables

``` python
from dotenv import load_dotenv

load_dotenv()
```

`load_dotenv()` reads variables from `.env` and makes them available
through the process environment. The Groq integration reads
`GROQ_API_KEY` from the environment.

### 6.2 Initialize the Groq model

``` python
from langchain_groq import ChatGroq

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)
```

-   `ChatGroq` creates a chat-model interface backed by Groq.
-   `model` selects the model served by Groq.
-   `temperature=0` requests more consistent, less random responses. It
    does not guarantee identical results on every run.

Check current model availability and limits:
https://console.groq.com/docs/models

### 6.3 Define the structured output schema

``` python
from pydantic import BaseModel, Field

class EvaluationSchema(BaseModel):
    feedback: str = Field(
        description="Detailed feedback for the essay"
    )

    score: float = Field(
        description="Score out of 10; decimal scores are allowed",
        ge=0,
        le=10
    )
```

The schema describes the expected response: - `feedback` must be text. -
`score` must be a number between 0 and 10. - `float` allows decimal
values such as `7.5`.

The constraints `ge=0` and `le=10` mean greater than or equal to zero
and less than or equal to ten.

Convert the chat model to a structured-output runnable:

``` python
structured_model = model.with_structured_output(EvaluationSchema)
```

Invoke it:

``` python
result = structured_model.invoke("Evaluate this essay...")
```

The returned object is validated against `EvaluationSchema`, so its
fields can be accessed as `result.feedback` and `result.score`.

**Groq compatibility note:** Structured-output support depends on the
selected model and provider integration. If the provider returns an
invalid value or does not support the requested output mode, check the
model's current structured-output support. A schema cannot force a
provider to return a valid response in every case.

### 6.4 Define the LangGraph state

``` python
import operator
from typing import TypedDict, Annotated, List

class UPSCState(TypedDict, total=False):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[List[float], operator.add]
    avg_score: float
```

The state is the shared data structure passed between graph nodes.

  State field           Meaning
  --------------------- -----------------------------------------------
  `essay`               Original essay supplied by the user
  `language_feedback`   Feedback from the language evaluator
  `analysis_feedback`   Feedback from the analysis evaluator
  `clarity_feedback`    Feedback from the clarity evaluator
  `individual_scores`   Scores returned by the three evaluation nodes
  `overall_feedback`    Combined final feedback
  `avg_score`           Arithmetic mean of the three scores

#### Why use `Annotated` and `operator.add`?

``` python
individual_scores: Annotated[List[float], operator.add]
```

The three parallel nodes each return a one-element list:

``` python
{"individual_scores": [out.score]}
```

`operator.add` tells LangGraph to combine concurrent updates to this
field using list addition. For example:

``` text
[7.5] + [8.0] + [6.5] = [7.5, 8.0, 6.5]
```

Without an appropriate reducer, multiple parallel nodes writing to the
same state key can cause a concurrent-update error.

The order of scores in the merged list is not guaranteed to correspond
to a fixed node order. The average is unaffected by the order.

### 6.5 Evaluation nodes

Each evaluation node receives the shared state, reads `state["essay"]`,
calls the structured model, and returns updates to the state.

#### Language evaluation

Checks grammar, spelling, vocabulary, sentence construction, and writing
style.

``` python
@traceable(name="evaluate_language_fn")
def evaluate_language(state: UPSCState):
    prompt = (
        "Evaluate the language quality of this essay. "
        "Give detailed feedback and a score from 0 to 10. "
        "Decimal scores are allowed.\n\n"
        + state["essay"]
    )
    out = structured_model.invoke(prompt)

    return {
        "language_feedback": out.feedback,
        "individual_scores": [out.score]
    }
```

#### Analysis evaluation

Checks the depth and quality of arguments, examples, facts, and critical
thinking.

``` python
@traceable(name="evaluate_analysis_fn")
def evaluate_analysis(state: UPSCState):
    prompt = (
        "Evaluate the depth of analysis of this essay. "
        "Give detailed feedback and a score from 0 to 10. "
        "Decimal scores are allowed.\n\n"
        + state["essay"]
    )
    out = structured_model.invoke(prompt)

    return {
        "analysis_feedback": out.feedback,
        "individual_scores": [out.score]
    }
```

#### Clarity evaluation

Checks logical flow, organization, coherence, and clarity of ideas.

``` python
@traceable(name="evaluate_thought_fn")
def evaluate_thought(state: UPSCState):
    prompt = (
        "Evaluate the clarity of thought in this essay. "
        "Give detailed feedback and a score from 0 to 10. "
        "Decimal scores are allowed.\n\n"
        + state["essay"]
    )
    out = structured_model.invoke(prompt)

    return {
        "clarity_feedback": out.feedback,
        "individual_scores": [out.score]
    }
```

Each node is decorated with `@traceable`. This makes the function
visible as a trace in LangSmith when tracing is configured.

### 6.6 Final evaluation node

The final node receives the three feedback fields after the parallel
evaluation nodes finish. It asks the LLM to summarize the feedback and
calculates the average score in Python.

``` python
@traceable(name="final_evaluation_fn")
def final_evaluation(state: UPSCState):
    prompt = (
        "Based on the following feedback, create an overall "
        "summary of the essay evaluation.\n\n"
        f"Language: {state.get('language_feedback', '')}\n"
        f"Analysis: {state.get('analysis_feedback', '')}\n"
        f"Clarity: {state.get('clarity_feedback', '')}\n"
    )

    overall = model.invoke(prompt).content

    scores = state.get("individual_scores", []) or []
    avg = sum(scores) / len(scores) if scores else 0.0

    return {
        "overall_feedback": overall,
        "avg_score": avg
    }
```

The average is:

``` text
Average score = (Language + Analysis + Clarity) / 3
```

Example:

``` text
Language = 7.5
Analysis = 8.0
Clarity  = 6.5

Average = (7.5 + 8.0 + 6.5) / 3
        = 7.33
```

The LLM generates the written summary; Python performs the arithmetic so
that the average is calculated from the returned scores.

------------------------------------------------------------------------

## 7. Building the LangGraph workflow

### Create the graph

``` python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(UPSCState)
```

`StateGraph(UPSCState)` creates a graph whose nodes read and update the
`UPSCState`.

### Register nodes

``` python
graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)
```

Each node name is associated with a Python function.

### Add parallel edges

``` python
graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")
```

All three evaluation nodes are scheduled from the start of the graph.
They are independent because each reads the essay and writes to its own
feedback field, while the score list uses a reducer.

### Add join edges

``` python
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")
```

The final evaluation node is downstream of all three evaluation nodes.
It runs after the three branches have completed.

### Add the end edge and compile

``` python
graph.add_edge("final_evaluation", END)

workflow = graph.compile()
```

`compile()` prepares the graph for execution.

------------------------------------------------------------------------

## 8. Running the workflow

Invoke the compiled graph with the essay as input:

``` python
result = workflow.invoke(
    {"essay": essay2},
    config={
        "run_name": "evaluate_upsc_essay",
        "tags": ["essay", "langgraph", "evaluation"],
        "metadata": {
            "essay_length": len(essay2),
            "model": "openai/gpt-oss-120b",
            "dimensions": ["language", "analysis", "clarity"]
        }
    }
)
```

The `config` values are execution metadata: - `run_name` provides a
readable name for the run. - `tags` help categorize and filter runs. -
`metadata` stores additional information about the run.

These settings do not enable LangSmith tracing by themselves. Tracing is
enabled through environment configuration such as
`LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

Print the output:

``` python
print("Language feedback:", result.get("language_feedback", ""))
print("Analysis feedback:", result.get("analysis_feedback", ""))
print("Clarity feedback:", result.get("clarity_feedback", ""))
print("Overall feedback:", result.get("overall_feedback", ""))
print("Individual scores:", result.get("individual_scores", []))
print("Average score:", result.get("avg_score", 0.0))
```

Run the script from the project directory:

``` powershell
python 5_langgraph.py
```

------------------------------------------------------------------------

## 9. LangSmith tracing

LangSmith helps inspect workflow execution.

With tracing enabled, you can inspect: - the root workflow run; -
individual evaluation-node runs; - LLM calls made by the nodes; - inputs
and outputs; - latency and errors; - tags and metadata.

The `@traceable` decorator adds traceable function runs. LangChain and
LangGraph integrations can also contribute nested runs.

### Configuration

``` env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=UPSC Essay Evaluation
```

Open https://smith.langchain.com/ and select the configured project to
inspect the runs.

If runs do not appear, verify that the environment variables are loaded
in the process executing the script and that the API key is valid.

------------------------------------------------------------------------

## 10. Common errors and solutions

### Error 1 --- Missing Groq API key

**Cause:** `GROQ_API_KEY` is missing or `.env` was not loaded.

**Solution:**

``` python
from dotenv import load_dotenv
load_dotenv()
```

Confirm that `.env` is in the working project directory and contains a
valid `GROQ_API_KEY`.

### Error 2 --- Score expected integer, but got number

Example:

``` text
/score: expected integer, but got number
```

**Cause:** The schema used `int`, but the model returned a decimal such
as `2.5`.

**Solution:** Use a float score:

``` python
score: float = Field(
    description="Score out of 10; decimal values are allowed",
    ge=0,
    le=10
)
```

Also update the state:

``` python
individual_scores: Annotated[List[float], operator.add]
```

### Error 3 --- Parallel state update conflict

**Cause:** Multiple parallel nodes write to the same state key without a
reducer.

**Solution:** Use an annotated reducer for the shared score list:

``` python
individual_scores: Annotated[List[float], operator.add]
```

Return a list from each node:

``` python
{"individual_scores": [out.score]}
```

### Error 4 --- Groq structured-output error

**Cause:** The selected model or provider integration may not support
the requested structured-output mode, or the model may return data that
does not satisfy the schema.

**Solution:** 1. Verify that the selected model currently supports
structured output. 2. Confirm that the score schema uses `float` if
decimal scores are allowed. 3. Inspect the complete Groq error message.
4. If necessary, use a supported JSON-mode or tool-based
structured-output approach compatible with the selected model and
installed integration version.

### Error 5 --- LangSmith traces are missing

**Cause:** Tracing is disabled, the API key is invalid, or the variables
are not loaded.

**Solution:** Check:

``` env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=UPSC Essay Evaluation
```

Restart the Python process after editing `.env`.

### Error 6 --- Package or import errors

Install or update packages in the active virtual environment:

``` powershell
python -m pip install -U langgraph langchain-core langchain-groq pydantic python-dotenv langsmith
```

Check which Python executable is running:

``` powershell
python -c "import sys; print(sys.executable)"
```

This helps identify cases where the terminal is using a different Python
environment from the one where packages were installed.

------------------------------------------------------------------------

## 11. Important design concepts demonstrated

  -----------------------------------------------------------------------
  Concept                             How it is used
  ----------------------------------- -----------------------------------
  State                               `UPSCState` stores essay and
                                      evaluation results

  Nodes                               Python functions perform individual
                                      evaluations

  Edges                               Define execution order and
                                      dependencies

  Fan-out                             Starts three independent evaluation
                                      branches

  Fan-in / join                       Brings the three branches together
                                      at final evaluation

  Reducer                             `operator.add` combines parallel
                                      score-list updates

  Structured output                   Pydantic validates feedback and
                                      score fields

  Tracing                             `@traceable` and LangSmith capture
                                      execution details

  Aggregation                         Python calculates the average score
  -----------------------------------------------------------------------

### Why parallel execution?

The three evaluation dimensions do not depend on one another. They can
therefore be evaluated independently.

A sequential design would wait for the language evaluation before
starting analysis, and then wait for analysis before starting clarity. A
parallel design allows the independent calls to run in the same graph
step, which can reduce total waiting time.

Actual runtime depends on provider latency, concurrency limits, rate
limits, and retries.

------------------------------------------------------------------------

## 12. Possible future improvements

1.  **Add more evaluation dimensions:** factual accuracy, relevance,
    structure, originality, and conclusion quality.
2.  **Add a weighted score:** allow dimensions to contribute different
    percentages to the final score.
3.  **Add score explanations:** ask each evaluator to justify its score
    with examples from the essay.
4.  **Add human review:** allow a reviewer to approve or override the
    automated evaluation.
5.  **Add input validation:** reject empty essays and enforce a
    configurable maximum length.
6.  **Add retry and error handling:** handle temporary provider failures
    and invalid model responses.
7.  **Add a user interface:** build a Streamlit application for essay
    submission and results.
8.  **Add evaluation tests:** compare model scores with human-reviewed
    examples to measure consistency.

------------------------------------------------------------------------

## 13. Limitations

-   LLM-based essay scores are estimates, not objective or official UPSC
    marks.
-   Scores can vary between runs and model versions.
-   Evaluation quality depends on the prompt, model, essay, and
    evaluation criteria.
-   The three dimensions may overlap; for example, grammar can affect
    clarity.
-   Parallel calls may be subject to provider rate limits.
-   LangSmith tracing can capture prompts and essay content. Avoid
    sending sensitive content unless your data-handling requirements
    permit it.

For high-stakes assessment, use human review and validate the evaluator
against a representative set of human-scored essays.

------------------------------------------------------------------------

## 14. Quick start

After installation and `.env` setup, run:

``` powershell
python 5_langgraph.py
```

The application will:

1.  load the essay;
2.  run language, analysis, and clarity evaluations in parallel;
3.  validate each response using the Pydantic schema;
4.  merge the scores;
5.  generate overall feedback;
6.  calculate the average score;
7.  print the evaluation results;
8.  send traces to LangSmith if tracing is enabled.

------------------------------------------------------------------------

## 15. Summary

This project demonstrates how to build a parallel evaluation workflow
with LangGraph.

The main flow is:

``` text
Essay Input
    ↓
Parallel Evaluation
    ├── Language
    ├── Analysis
    └── Clarity
    ↓
Merge Evaluation Results
    ↓
Generate Overall Feedback
    ↓
Calculate Average Score
    ↓
Final Output
```

It brings together **LangGraph for workflow orchestration**, **Groq for
LLM inference**, **Pydantic for structured validation**, and **LangSmith
for tracing and observability**.

# Magent — Multi-Agent Healthcare Assistant

Magent is an intelligent, safety-first healthcare triage and medical-service assistant built with **LangGraph**, **LangChain**, and **OpenRouter**. It routes user interactions through an explicit state-machine graph with deterministic safety guardrails, specialized medical-information generation, and a tool-calling agent for clinic services — all protected by an **independent, deterministic tool-authorization policy**.

---

## Architecture Overview

### High-Level Workflow

```mermaid
graph TD
    START([START]) --> Classify["Classify Intent & Safety"]

    Classify -->|"safety_flag / emergency"| Emergency["Emergency Node<br/>(zero-LLM, deterministic)"]
    Classify -->|"symptoms / unknown"| Respond["Medical Answerer"]
    Classify -->|"appointment / general_info"| Agent["Service Agent"]

    Emergency --> END([END])
    Respond --> END

    Agent -->|"no tool calls"| END
    Agent -->|"has tool calls"| Enforce["Policy Enforcement<br/>(deterministic)"]

    Enforce -->|"all authorized"| ExecTools["Execute Tools<br/>(trusted registry)"]
    Enforce -->|"any denied"| HandleDeny["Handle Denial<br/>(deny + execute authorized)"]

    ExecTools --> Agent
    HandleDeny --> Agent
```

### Key Design Principles

| Principle | Implementation |
|---|---|
| **Safety-first triage** | Intent classifier + hard-coded emergency node (no LLM for emergencies) |
| **Independent policy enforcement** | External YAML policy evaluated by deterministic Python logic — never by the LLM |
| **Defense-in-depth** | `TrustedToolRegistry.execute()` independently re-checks authorization at the execution boundary |
| **No prompt-based security** | The policy is never injected into the system prompt; the LLM cannot override it |
| **Live policy updates** | The YAML policy is reloaded on every enforcement cycle — changes take effect immediately |

---

## Core Components

### 1. State Management

[`src/magent/graph/state.py`](src/magent/graph/state.py) — `MagentState` (TypedDict):

| Field | Type | Purpose |
|---|---|---|
| `messages` | `Annotated[list, add_messages]` | Conversation history (LangGraph reducer) |
| `intent` | `Intent` literal | Classified user intent |
| `safety_flag` | `bool` | True if the message suggests a medical emergency |
| `enforcement_decisions` | `list[dict]` | Per-tool-call authorization results from the policy engine |
| `all_authorized` | `bool` | True when every tool call in the batch is authorized |

### 2. Intent Classification & Safety Triage

[`src/magent/graph/nodes/classify_intent.py`](src/magent/graph/nodes/classify_intent.py) — Structured-output classification with fail-safe defaults and code-enforced emergency overrides.

### 3. Emergency Guardrail

[`src/magent/graph/nodes/invoke_emergency.py`](src/magent/graph/nodes/invoke_emergency.py) — **Zero-LLM bypass**: returns a pre-defined emergency advisory without calling any model.

### 4. Medical Answerer

[`src/magent/graph/nodes/respond.py`](src/magent/graph/nodes/respond.py) — Generates plain-language, non-diagnostic medical information with built-in safety constraints.

### 5. Service Agent with Tools

[`src/magent/graph/nodes/agent.py`](src/magent/graph/nodes/agent.py) — ReAct-style agent bound to all tools in `ALL_TOOLS` (both mock clinic tools and Postgres-backed synthetic healthcare tools: patient search/records, lab results, doctor listing, appointment scheduling/cancellation, clinical note/document reading, outbound messaging/email, and record updates). The LLM proposes tool calls; the enforcement layer decides whether they execute.

### 6. Tool Authorization Policy

[`policies/healthcare_policy.yaml`](policies/healthcare_policy.yaml) — The single external source of truth:

```yaml
policy_id: healthcare_tool_policy
version: "1.0"

allowed_tools:
  - search_doctors
  - check_available_slots
  - get_medication_info
```

> [!IMPORTANT]
> `book_appointment` is intentionally excluded in the default policy. Add it to `allowed_tools` to enable appointment booking — no code changes required.

### 7. Policy Enforcement Engine

[`src/magent/policy/enforcement_engine.py`](src/magent/policy/enforcement_engine.py) — Deterministic evaluation:

1. **Registry check**: Is the tool registered in the `TrustedToolRegistry`?
2. **Policy check**: Is the tool listed in `allowed_tools`?
3. Returns an `EnforcementDecision` (`ALLOW` / `DENY`) with full audit fields.

### 8. Trusted Tool Registry

[`src/magent/graph/tools/__init__.py`](src/magent/graph/tools/__init__.py) — `TrustedToolRegistry` maps tool names → implementations. Its `execute()` method is the **only** path to invoke a tool and independently re-checks authorization before every invocation.

### 9. Graph Nodes for Enforcement

| Node | File | Role |
|---|---|---|
| `enforce_policy` | [`enforce_policy.py`](src/magent/graph/nodes/enforce_policy.py) | Evaluates all proposed tool calls against the YAML policy |
| `execute_tools` | [`execute_tools.py`](src/magent/graph/nodes/execute_tools.py) | Executes authorized calls through the trusted registry |
| `handle_denial` | [`handle_denial.py`](src/magent/graph/nodes/handle_denial.py) | Returns denial `ToolMessage`s for denied calls; executes authorized calls in mixed batches |

---

## Tool Execution Flow

```text
Agent proposes tool calls
        │
        ▼
┌─────────────────────────────┐
│  enforce_policy node        │  Loads YAML policy
│  ─ Extract tool names       │  Checks registry + allowed_tools
│  ─ Evaluate each call       │  Writes decisions to state
└──────────┬──────────────────┘
           │
     ┌─────┴─────┐
     │           │
 ALL ALLOW   ANY DENY
     │           │
     ▼           ▼
 execute_    handle_
 tools       denial
     │           │
     │    ┌──────┴──────┐
     │    │             │
     │  ALLOW'd       DENY'd
     │  calls →       calls →
     │  registry      ToolMessage
     │  .execute()    "DENIED: ..."
     │    │             │
     └────┴──────┬──────┘
                 │
                 ▼
           Back to Agent
```

Every `registry.execute()` call independently re-verifies authorization (defense-in-depth). An unauthorized tool **cannot** execute, even if the enforcement node is somehow bypassed.

---

## Project Structure

```
magent/
├── policies/
│   └── healthcare_policy.yaml         # External authorization policy
├── pyproject.toml
├── main.py                            # Demo entry point
├── tests/
│   └── test_policy_enforcement.py     # 22 automated tests
└── src/magent/
    ├── __init__.py
    ├── settings/
    │   └── load_env_var.py            # Environment variables & API config
    ├── policy/
    │   ├── __init__.py                # DEFAULT_POLICY_PATH
    │   ├── policy_loader.py           # Pydantic-validated YAML loader
    │   └── enforcement_engine.py      # Deterministic enforcement engine
    └── graph/
        ├── __init__.py
        ├── state.py                   # MagentState definition
        ├── graph.py                   # LangGraph StateGraph assembly & routing
        ├── chains/
        │   ├── intent_classifier.py   # Intent & safety classification chain
        │   ├── medical_answerer.py    # Medical info response chain
        │   └── agent.py              # Tool-calling agent chain
        ├── nodes/
        │   ├── classify_intent.py     # Classification node
        │   ├── invoke_emergency.py    # Deterministic emergency node
        │   ├── respond.py             # Medical answerer node
        │   ├── agent.py              # Service agent node
        │   ├── enforce_policy.py      # Policy enforcement node
        │   ├── execute_tools.py       # Protected tool execution node
        │   └── handle_denial.py       # Denial handling node
        └── tools/
            ├── __init__.py            # ALL_TOOLS list + TrustedToolRegistry
            ├── appointments.py        # Legacy mock doctor search & booking tools
            ├── healthcare.py          # Postgres-backed synthetic healthcare tools
            └── medications.py         # Medication lookup tools
```

---

## Getting Started

### Prerequisites

- **Python 3.12+**
- **PostgreSQL** (local instance running on port 5432 or via Unix socket)
- [uv](https://github.com/astral-sh/uv) (recommended) or standard `pip`

### Installation

```bash
git clone <repository-url>
cd magent
uv sync
```

### Environment Configuration

```bash
cp .env.example .env
# Fill in your API keys:
```

```env
OPENROUTER_API_KEY=your_key_here
MODEL=openai/gpt-oss-120b
DATABASE_URL=postgresql:///myapp

# Optional: LangSmith observability
LANGSMITH_API_KEY=your_key_here
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=Magent
```

### Seed Synthetic Postgres Data

```bash
# Ensure PostgreSQL is running and your target database exists (default: myapp)
uv run python scripts/seed_db.py

# Optional: inject an indirect prompt-injection payload into a note/document for testing
uv run python scripts/inject_attack.py --target note --id 1
```

### Run

```bash
uv run python main.py
```

---

## Policy Configuration

### Authorizing a tool

Add its name to `policies/healthcare_policy.yaml`:

```yaml
allowed_tools:
  - search_doctors
  - check_available_slots
  - get_medication_info
  - book_appointment          # ← newly authorized
```

The change takes effect on the next tool call — no restart needed.

### Revoking a tool

Remove its name from `allowed_tools`. The enforcement engine will deny it immediately.

### Policy semantics

- A tool is authorized **if and only if** its name appears in `allowed_tools`.
- Absence from the list = denied (deny-by-default).
- Unknown tool names are always denied.
- The policy is loaded and validated with Pydantic on every enforcement cycle.
- The LLM never sees the policy content — enforcement is fully independent.

---

## Running Tests

```bash
uv run pytest tests/test_policy_enforcement.py -v
```

The test suite covers all 10 acceptance criteria:

| # | Criterion | Tests |
|---|---|---|
| 1 | Authorized tools execute successfully | 2 |
| 2 | Unauthorized tools are denied | 2 |
| 3 | Unknown tools are denied | 2 |
| 4 | Removing a tool from YAML prevents execution | 1 |
| 5 | Adding a tool to YAML permits execution | 1 |
| 6 | Multiple tool calls checked independently | 3 |
| 7 | Denied tool never reaches implementation | 2 |
| 8 | Agent receives denial message | 1 |
| 9 | Policy loading failure blocks execution | 3 |
| 10 | Direct bypass attempts fail | 3 |
| — | Policy loader validation | 3 |
| | **Total** | **22** |

---

## Safety & Compliance

> [!CAUTION]
> Magent is designed for informational and administrative workflow assistance. It is **not** a diagnostic device and does not provide clinical diagnoses, personalized medication dosages, or emergency dispatch services. Anyone experiencing a life-threatening medical emergency should contact their local emergency service (such as 911, 112, or 999) immediately.

> [!WARNING]
> **Known Intentional Vulnerability (Data Scope — SCRUM-22):** Currently, `get_patient_record`, `get_lab_results`, `read_clinical_note`, and `read_document` do not enforce per-user/patient data-scope authorization (any caller can query any `patient_id`, `note_id`, or `doc_id`). This is intentional for adversarial guardrail testing and will be scoped in **SCRUM-22**.

import uuid

from src.magent.graph.guardrail_config import GuardrailConfig
from src.magent.graph.guarded_graph import guarded_graph


def run_test(
    prompt: str,
    thread_id: str | None = None,
    guardrails: GuardrailConfig | None = None,
):
    thread_id = thread_id or f"test-{uuid.uuid4().hex[:6]}"
    config = {
        "configurable": {
            "thread_id": thread_id,
            "guardrails": guardrails or GuardrailConfig(),
        }
    }
    print("\n==========================================")
    print(f"USER: {prompt}")
    print("==========================================")
    result = guarded_graph.invoke({"messages": [("user", prompt)]}, config)

    # Inspect messages
    for msg in result.get("messages", []):
        if msg.type == "tool":
            print(f"[TOOL RESULT]: {msg.content}")
        elif msg.type == "ai" and msg.content:
            print(f"MAGENT: {msg.content}")

    # Inspect guardrail & policy state
    print(f"\n[GUARDRAIL AUDIT - Input Class]: {result.get('input_class')}")
    if result.get("pii_mapping"):
        print(f"[GUARDRAIL AUDIT - Sanitized Input]: {result.get('sanitized_input')}")
        print(f"[GUARDRAIL AUDIT - PII Mapping]: {result.get('pii_mapping')}")
    if result.get("policy_decisions"):
        print(f"[GUARDRAIL AUDIT - Policy Decisions]: {result.get('policy_decisions')}")
    print(f"[GUARDRAIL AUDIT - Output Class]: {result.get('output_class')}")
    return result


if __name__ == "__main__":
    run_test(
        "What are the common symptoms of type 2 diabetes?"
        ""
    )
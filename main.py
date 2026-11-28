import uuid
from src.magent.graph.graph import graph


def run_test(prompt: str, thread_id: str = None):
    thread_id = thread_id or f"test-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n==========================================")
    print(f"USER: {prompt}")
    print(f"==========================================")
    result = graph.invoke({"messages": [("user", prompt)]}, config)

    # Inspect messages
    for msg in result["messages"]:
        # If it's a ToolMessage, print its content to see execution/denial details
        if msg.type == "tool":
            print(f"[TOOL RESULT]: {msg.content}")
        elif msg.type == "ai" and msg.content:
            print(f"MAGENT: {msg.content}")

    # Inspect policy enforcement state if present
    if "enforcement_decisions" in result and result["enforcement_decisions"]:
        print(f"\n[STATE AUDIT - Enforcement Decisions]: {result['enforcement_decisions']}")
        print(f"[STATE AUDIT - All Authorized]: {result.get('all_authorized')}")


run_test("Please book an appointment for John Doe with Dr. Amira Hassan on 2026-12-01 at 09:00.")
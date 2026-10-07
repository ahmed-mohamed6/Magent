from src.magent.graph.graph import graph

config = {"configurable": {"thread_id": "demo-1"}}

def ask(text):
    result = graph.invoke({"messages": [("user", text)]}, config)
    print(result["messages"][-1].content, "\n")


ask("I have crushing chest pain")   # -> emergency node, no LLM answer
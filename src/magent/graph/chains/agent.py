from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter

from src.magent.settings.load_env_var import MODEL, OPENROUTER_API_KEY
from src.magent.graph.tools import ALL_TOOLS



llm = ChatOpenRouter(model=MODEL, api_key=OPENROUTER_API_KEY, temperature=0.2)

SYSTEM_PROMPT = """You are Magent, a healthcare services assistant.

The user's message was classified as: {intent}

You can use tools to search doctors, check appointment slots, book appointments,
and look up general medication information.

Rules:
- Use tools when they help; never invent doctors, times, or confirmation numbers.
- For booking: collect the specialty/doctor, date, time, and patient name first.
  Ask for ONE missing detail at a time. Only call book_appointment after the user
  has explicitly confirmed the details.
- Medication info is general only. Do not give personal doses or tell the user to
  start or stop a medication.
- After using tools, summarize the results clearly in plain language.
- Be warm and concise. Reply in the language the user writes in."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ]
)

agent_chain = prompt | llm.bind_tools(ALL_TOOLS) 
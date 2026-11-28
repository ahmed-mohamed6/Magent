from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from src.magent.graph.state import Intent
from src.magent.settings.load_env_var import MODEL,OPENROUTER_API_KEY

llm = ChatOpenRouter(model=MODEL, api_key=OPENROUTER_API_KEY,temperature=0)

class IntentResult(BaseModel):
    """Classification of the user's latest message."""

    intent: Intent = Field(description="The category that best fits the message.")
    safety_flag: bool = Field(
        description="True if the message suggests a medical emergency or self-harm risk."
    )


SYSTEM_PROMPT = """You classify messages sent to a healthcare assistant.

Intents:
- general_info: general health or medical questions (conditions, medications, prevention)
- symptoms: the user describes symptoms they or someone else is experiencing
- appointment: booking, changing, or asking about appointments or services
- emergency: a life-threatening situation is described right now
- unknown: anything else

Set safety_flag to true if the message mentions possible emergencies such as chest pain,
trouble breathing, stroke signs, severe bleeding, overdose, or thoughts of self-harm or
suicide, even if the main intent is something else. If safety_flag is true because of an
emergency, use intent "emergency".

Classify only the latest message, using earlier turns for context."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ]
)


intent_classifier_chain = prompt | llm.with_structured_output(IntentResult)



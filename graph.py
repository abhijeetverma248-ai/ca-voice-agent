from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
import json

# 1. Load templates
with open("templates.json") as f:
    TEMPLATES = json.load(f)

# 2. LLM - Local, Free, No API Key
llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11434")

# 3. State = Memory of the call
class CallState(TypedDict):
    phone: str
    client_name: str
    user_message: str
    intent: str
    response: str
    docs_needed: list

# 4. Node 1: Identify (For Week 1, fake lookup)
def identify_client(state: CallState):
    # Week 1: Just use phone as name. Week 2: Connect Supabase
    return {"client_name": "Test Client"}

# 5. Node 2: Classify Intent
def classify_intent(state: CallState):
    prompt = f"""
    Classify this client message into ONLY ONE: GST_NOTICE, ITR_DEFECTIVE, FILING_STATUS, HUMAN_REQUEST
    Message: {state['user_message']}
    Reply with ONLY the label. No explanation.
    """
    result = llm.invoke(prompt).content.strip()
    return {"intent": result}

# 6. Node 3: Explain using Template (NO hallucination)
def explain_with_template(state: CallState):
    if state["intent"] == "HUMAN_REQUEST":
        return {"response": "Bilkul, main aapka message CA sir ko bhej raha hoon. Woh aapko 2 ghante me call karenge.", "docs_needed": []}
    
    template = TEMPLATES.get(state["intent"], TEMPLATES["FILING_STATUS"])
    # Simple Hinglish response from template
    response = f"{template['plain_hindi']} Aapko ye documents chahiye: {', '.join(template['docs_needed'])}. {template['next_step']}"
    return {"response": response, "docs_needed": template["docs_needed"]}

# 7. Node 4: Create Ticket (Week 1: Just print)
def create_ticket(state: CallState):
    print(f"\n--- TICKET CREATED ---")
    print(f"Client: {state['client_name']}")
    print(f"Intent: {state['intent']}")
    print(f"Docs Needed: {state['docs_needed']}")
    print(f"Response: {state['response']}")
    print(f"----------------------\n")
    return {}

# 8. Build Graph
graph = StateGraph(CallState)
graph.add_node("identify", identify_client)
graph.add_node("classify", classify_intent)
graph.add_node("explain", explain_with_template)
graph.add_node("ticket", create_ticket)

graph.add_edge("identify", "classify")
graph.add_edge("classify", "explain")
graph.add_edge("explain", "ticket")
graph.add_edge("ticket", END)
graph.set_entry_point("identify")

app = graph.compile()
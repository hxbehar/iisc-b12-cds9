# multi_agent_hf_http.py
import os
import json
import requests
from dataclasses import dataclass
from typing import List, Dict, Any
from langgraph.graph import StateGraph, END
from huggingface_hub import InferenceClient
from fastapi import FastAPI, Body
from pydantic import BaseModel

# ============= config ============
HF_TOKEN = ""
if not HF_TOKEN:
    raise RuntimeError("Set HUGGINGFACEHUB_API_TOKEN in environment before running.")

MODEL_ID = "Wengwengwhale/llama-3.1-8B-Instruct-finance-analyst"
PROVIDER = "featherless-ai"  # as you requested
# -----------------------
# State dataclass
# -----------------------
@dataclass
class AgentState:
    messages: List[Dict[str, str]]
    turns: int = 0

# -----------------------
# Helper: normalize any return into AgentState
# -----------------------
def normalize_state(obj: Any) -> AgentState:
    """
    Convert an AgentState-like dict or an AgentState into a proper AgentState instance.
    """
    if isinstance(obj, AgentState):
        return obj
    if isinstance(obj, dict):
        msgs = obj.get("messages") or obj.get("message") or []
        # Sometimes messages might be a single dict; wrap if needed
        if isinstance(msgs, dict):
            msgs = [msgs]
        # Validate messages list shape; ensure list of {"role","content"}
        safe_msgs = []
        for m in msgs:
            if isinstance(m, dict) and "role" in m and "content" in m:
                safe_msgs.append({"role": m["role"], "content": m["content"]})
            else:
                # fallback: try to string-coerce
                safe_msgs.append({"role": "assistant", "content": str(m)})
        turns = obj.get("turns") or obj.get("turn") or 0
        try:
            turns = int(turns)
        except Exception:
            turns = 0
        return AgentState(messages=safe_msgs, turns=turns)
    # If it's some other type (e.g. string), create AgentState as assistant reply
    if isinstance(obj, str):
        return AgentState(messages=[{"role": "assistant", "content": obj}], turns=1)
    # fallback empty state
    return AgentState(messages=[], turns=0)

# -----------------------
# HF Chat wrapper (uses InferenceClient.chat.completions.create)
# -----------------------
class HFChatWrapper:
    def __init__(self, model: str, token: str, provider: str = "featherless-ai"):
        # create client once
        self.client = InferenceClient(provider=provider, api_key=token)
        self.model = model

    def invoke(self, messages: List[Dict[str, str]]) -> str:
        """
        messages: list of dicts like {"role": "...", "content": "..."}
        returns: assistant reply text
        """
        # call HF chat completion in the form you provided earlier
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=messages)
        except Exception as e:
            # bubble up useful detail
            raise RuntimeError(f"Hugging Face chat completion failed: {e}") from e

        # Extract text robustly
        # Typical structure: resp.choices[0].message -> {"role":"assistant","content": "..."}
        try:
            choice0 = resp.choices[0]
            # choice0.message might be a dict-like object
            message = choice0.message
            # message could be dict or object; handle both
            if isinstance(message, dict):
                return message.get("content", "") or ""
            # if message has attributes:
            content = getattr(message, "content", None)
            if content is not None:
                return content
            # final fallback
            return str(message)
        except Exception:
            # fallback full repr
            return str(resp)

# -----------------------
# Sub-agents (ensure they return AgentState)
# -----------------------
def build_insurance_agent():
    g = StateGraph(AgentState)
    def insurance_logic(state: AgentState) -> AgentState:
        reply = "[InsuranceAgent] Placeholder insurance recommendations."
        return AgentState(messages=state.messages + [{"role":"assistant","content": reply}], turns=state.turns+1)
    g.add_node("insurance", insurance_logic)
    g.set_entry_point("insurance")
    g.add_edge("insurance", END)
    return g.compile()

def build_goal_planner_agent():
    g = StateGraph(AgentState)
    def planner_logic(state: AgentState) -> AgentState:
        reply = "[GoalPlannerAgent] Placeholder goal planner result."
        return AgentState(messages=state.messages + [{"role":"assistant","content": reply}], turns=state.turns+1)
    g.add_node("planner", planner_logic)
    g.set_entry_point("planner")
    g.add_edge("planner", END)
    return g.compile()

def build_portfolio_agent():
    g = StateGraph(AgentState)
    def portfolio_logic(state: AgentState) -> AgentState:
        reply = "[PortfolioAgent] Placeholder portfolio suggestion."
        return AgentState(messages=state.messages + [{"role":"assistant","content": reply}], turns=state.turns+1)
    g.add_node("portfolio", portfolio_logic)
    g.set_entry_point("portfolio")
    g.add_edge("portfolio", END)
    return g.compile()

# -----------------------
# Supervisor + routing (normalize sub-agent output)
# -----------------------
SYSTEM_PROMPT = (
    "You are a careful personal finance advisor. If you can answer directly, reply in plain text.\n"
    "If you need to delegate, reply with EXACT JSON on a single line: {\"route\": \"insurance\"} or {\"route\": \"goal_planner\"} or {\"route\": \"portfolio\"}.\n"
    "No extra explanation on the delegation line."
)

def call_supervisor(state: AgentState, llm: HFChatWrapper, sub_agents: Dict[str, Any]) -> AgentState:
    # Build chat messages for HF chat API
    messages = [{"role":"system","content":SYSTEM_PROMPT}] + state.messages
    # ensure messages are dicts with role/content (HF client expects that)
    # call LLM
    raw_response = llm.invoke(messages)
    # raw_response is string (assistant content)
    # try parse delegation JSON
    try:
        parsed = json.loads(raw_response.strip())
        if isinstance(parsed, dict) and "route" in parsed:
            route = parsed["route"]
            if route in sub_agents:
                sub_res = sub_agents[route].invoke(state)
                sub_norm = normalize_state(sub_res)
                return sub_norm
    except Exception:
        # not delegating or invalid JSON -> continue
        pass

    # otherwise return as assistant text
    return AgentState(messages=state.messages + [{"role":"assistant","content": raw_response}], turns=state.turns+1)

# -----------------------
# Build supervisor workflow (top-level graph)
# -----------------------
def build_supervisor_workflow(llm: HFChatWrapper):
    insurance = build_insurance_agent()
    planner = build_goal_planner_agent()
    portfolio = build_portfolio_agent()
    subs = {"insurance": insurance, "goal_planner": planner, "portfolio": portfolio}

    g = StateGraph(AgentState)
    g.add_node("supervisor", lambda s: call_supervisor(s, llm, subs))
    g.set_entry_point("supervisor")
    g.add_edge("supervisor", END)
    return g.compile()

# # -----------------------
# # CLI loop — normalize the result of app.invoke(...) every time
# # -----------------------
# def main():
#     llm = HFChatWrapper(model=MODEL_ID, token=HF_TOKEN, provider=PROVIDER)
#     app = build_supervisor_workflow(llm)
#     state = AgentState(messages=[], turns=0)

#     print("Multi-agent finance advisor ready (type 'exit' to quit).")
#     while True:
#         q = input("You: ")
#         if q.strip().lower() in {"exit", "quit"}:
#             break
#         state.messages.append({"role":"user","content": q})
#         raw = app.invoke(state)           # MAY be AgentState or dict
#         state = normalize_state(raw)      # guarantee AgentState
#         last = next((m for m in reversed(state.messages) if m.get("role") == "assistant"), None)
#         if last:
#             print("\nAssistant:\n" + last["content"] + "\n")

# if __name__ == "__main__":
#     main()


# -----------------------
# API
# -----------------------
app = FastAPI(title="Finance Multi-Agent API")

llm = HFChatWrapper(model=MODEL_ID, token=HF_TOKEN, provider=PROVIDER)
graph = build_supervisor_workflow(llm)

class ChatRequest(BaseModel):
    question: str
    history: list = []

class ChatResponse(BaseModel):
    answer: str
    history: list

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest = Body(...)):
    state = AgentState(messages=req.history + [{"role": "user", "content": req.question}], turns=len(req.history))
    result = graph.invoke(state)
    result = normalize_state(result)
    last = next((m for m in reversed(result.messages) if m["role"] == "assistant"), None)
    answer = last["content"] if last else ""
    return ChatResponse(answer=answer, history=result.messages)
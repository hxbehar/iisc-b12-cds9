# multi_agent_hf_http.py
import os
import json
import requests
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from huggingface_hub import InferenceClient
from fastapi import FastAPI, Body
from pydantic import BaseModel

from Backup_portfolio_optimization import PortfolioEngine  # import your class with the run() function

# ============= config ============
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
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
            print("Invoking HF chat with messages:", messages)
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
        reply = "__FORM__GOAL_PLANNING__"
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
       "You are a personal finance advisor. "
    "You can either answer the user's question directly OR delegate to a specialist agent.\n\n"
    "Delegation is ONLY allowed in these cases:\n"
    "1. If the user asks about insurance → reply with JSON: {\"route\": \"insurance\"}\n"
    "2. If the user asks about goal planning for one of these: Retirement, Car purchase, Home loan repayment → reply with JSON: {\"route\": \"goal_planner\"}\n"
    "3. If the user asks about portfolio analysis, portfolio review, or portfolio rebalancing → reply with JSON: {\"route\": \"portfolio\"}\n\n"
    "For ALL OTHER questions, do NOT delegate. Instead, answer directly in plain text.\n\n"
    "IMPORTANT: When delegating, reply with ONLY the JSON object and nothing else."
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


def calculate_investment_plan(goal_data: dict) -> dict:
    goal_type = goal_data.get("goal_type")

    # Default assumptions
    risk_free_rate = goal_data.get("risk_free_rate", 0.05)
    inflation_rate = goal_data.get("inflation_rate", 0.06)
    risk_tolerance = goal_data.get("risk_tolerance", "moderately conservative")

    # Map goal-specific inputs → run() function inputs
    if goal_type == "Car purchase":
        target_amount = goal_data["cost"] - goal_data["down_payment"]
        time_horizon = goal_data["years"]

    elif goal_type == "Retirement":
        target_amount = goal_data["goal_amount"]
        time_horizon = goal_data["years"]

    elif goal_type == "Home loan repayment":
        target_amount = goal_data["loan_amount"]
        time_horizon = goal_data["years"]

    else:
        return {"error": f"Unsupported goal type {goal_type}"}


    engine = PortfolioEngine(
        target_amount=target_amount, 
        time_horizon=time_horizon, 
        risk_tolerance=risk_tolerance
        )
    result = engine.run()
    
    return summarize_investment_plan(result)


def summarize_investment_plan(plan: dict) -> str:
    weights = ", ".join(
        [f"{ticker}: {weight*100:.1f}%" for ticker, weight in plan["weights"].items()]
    )
    perf = plan["performance"]

    return (
        f"Based on your inputs, here’s a tailored investment strategy:\n\n"
        f"- Portfolio Allocation → {weights}\n"
        f"- Expected Annual Return → {perf['expected_return']*100:.2f}%\n"
        f"- Volatility → {perf['volatility']*100:.2f}%\n"
        f"- Sharpe Ratio → {perf['sharpe_ratio']:.2f}\n\n"
        f"💰 To achieve your goal:\n"
        f"- Required Monthly SIP → ₹{plan['monthly_sip_required']:.0f}\n"
        f"- Lump Sum Investment → ₹{plan['lumpsum_investment_required']:.0f}\n\n"
        f"📈 Over your investment horizon, you can expect about "
        f"{plan['expected_return_forecasted']*100:.1f}% returns.\n\n"
        f"✅ This plan balances growth and risk. Review periodically."
    )



# -----------------------
# API
# -----------------------
app = FastAPI(title="Finance Multi-Agent API")

llm = HFChatWrapper(model=MODEL_ID, token=HF_TOKEN, provider=PROVIDER)
graph = build_supervisor_workflow(llm)

class ChatRequest(BaseModel):
    question: str
    history: list = []
    form_data: Optional[dict] = None  # New optional field for form data

class ChatResponse(BaseModel):
    answer: str
    history: list
    flag: Optional[str] = None

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest = Body(...)):

    print("req:", req)
    if hasattr(req, 'form_data') and req.form_data is not None:
        print("inside the formdata condition", req.form_data.keys())
        summary = calculate_investment_plan(req.form_data)
        print("Generated Summary:", summary)
        new_history = req.history + [
            {"role": "user", "content": f"Submitted goal planning form: {req.form_data}"},
            {"role": "assistant", "content": summary}
        ]
        return ChatResponse(answer=summary, history=new_history, flag=None)
    else:
        # Combine previous history with new user message
        messages = req.history + [{"role": "user", "content": req.question}]
        # Only send the last assistant+user pair and the new user message to the LLM
        # This ensures the LLM always sees the latest user message at the end

        context_for_llm = get_llm_context(messages)

        print("context_for_llm:", context_for_llm)
        state = AgentState(messages=context_for_llm, turns=len(messages))
        result = graph.invoke(state)
        result = normalize_state(result)
        print("result:", result)
        last = next((m for m in reversed(result.messages) if m["role"] == "assistant"), None)
        answer = last["content"] if last else ""
        print("Found answer ", answer)
        # 👇 detect special token
        special_flag = None
        if answer == "__FORM__GOAL_PLANNING__":
            print("Detected special goal planning form trigger.")
            special_flag = "goal_planner_form"
            print("special_flag:", special_flag)
        # Update the full history for the frontend (full, untruncated)
        updated_history = messages + ([{"role": "assistant", "content": answer}] if answer else [])
        return ChatResponse(answer=answer, history=updated_history, flag=special_flag)
# -----------------------
# Helper: LLM context window extraction
# -----------------------
def get_llm_context(messages, max_assistant_len=1000):
    """
    Returns the context window for the LLM: last assistant+user pair and new user message.
    Truncates the assistant's message if too long.
    """
    print("[get_llm_context] Input messages:", messages)
    context = []
    for i in range(len(messages) - 2, -1, -1):
        if messages[i]["role"] == "assistant":
            context = messages[i:]
            print(f"[get_llm_context] Found last assistant at index {i}, context window: {context}")
            break
    if not context:
        context = messages[-2:]
        print("[get_llm_context] No assistant found, using last two messages:", context)
    # Truncate assistant message if needed
    if context and context[0]["role"] == "assistant":
        assistant_msg = context[0]["content"]
        if len(assistant_msg) > max_assistant_len:
            print(f"[get_llm_context] Truncating assistant message from {len(assistant_msg)} to {max_assistant_len} characters.")
            truncated_msg = assistant_msg[:max_assistant_len] + "... [truncated]"
            context = ([{"role": "assistant", "content": truncated_msg}] + context[1:])
    print("[get_llm_context] Final context_for_llm:", context)
    return context
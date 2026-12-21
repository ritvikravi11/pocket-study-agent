from dataclasses import asdict, dataclass
from datetime import date
import json
from operator import add
from typing import Annotated, Callable, TypedDict
from urllib.error import HTTPError
from uuid import uuid4

from openai_api import get_answer_text, request_json
from study_planner import PlanTask, Priority, StudyPlan, print_plan


WORKFLOW_COMMANDS = {"/agent", "/agent-demo"}
ACTION_NODES = {
    "chat": "Study tutor",
    "pdf": "Answer from PDF",
    "pyq": "Review past papers",
    "quiz": "Quiz from PDF",
    "research": "Search the web",
    "research_notes": "Compare web and PDF",
    "clarify": "Request missing information",
}
ROUTES = (*ACTION_NODES, "plan")
ROUTE_FORMAT = {
    "type": "json_schema",
    "name": "study_workflow_route",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "route": {"type": "string", "enum": list(ROUTES)},
            "argument": {"type": "string"},
        },
        "required": ["route", "argument"],
        "additionalProperties": False,
    },
}


class WorkflowError(Exception):
    """A workflow input or dependency the student can resolve."""


class WorkflowState(TypedDict, total=False):
    request: str
    route: str
    argument: str
    draft: dict
    approved: bool
    trace: Annotated[list[str], add]


@dataclass(frozen=True)
class WorkflowServices:
    decide: Callable[[str], tuple[str, str]]
    perform: Callable[[str, str], None]
    draft: Callable[[str], StudyPlan]
    activate: Callable[[StudyPlan], None]
    approval_prompt: str


def choose_route(request, api_key, model, today):
    response = request_json(
        "responses",
        {
            "model": model,
            "instructions": (
                "Route an undergraduate student's request to exactly one existing study workflow. "
                "Use chat for ordinary explanations and tool-based tutoring, pdf for questions about loaded notes, "
                "pyq for reviewing the last analyzed question papers, quiz for quizzes from loaded notes, "
                "research when the student asks for public web research, research_notes for an explicit "
                "web-versus-notes comparison, and plan for a revision schedule. "
                "For chat retain the user's original request. For pdf and research routes return the study question. "
                "For pyq return an empty argument for a summary or the exact requested topic for question evidence. "
                "For quiz return TOPIC or TOPIC | COUNT, using a count only if requested. "
                "For a plan return SUBJECT | YYYY-MM-DD | MINUTES_PER_DAY | TOPICS, "
                "with topics comma separated. Convert explicit relative dates using today. "
                "Use @pyq among the topics only if the student asks to use the latest paper analysis. "
                "The fourth field can be omitted to use saved subject topics. "
                "If the subject, exam date, or daily study time is missing for a plan, use clarify with a "
                "short question asking for the missing information. Do not guess values or select new files."
            ),
            "input": json.dumps({"today": today.isoformat(), "request": request}),
            "text": {"format": ROUTE_FORMAT},
            "reasoning": {"effort": "low"},
            "max_output_tokens": 700,
            "store": False,
        },
        api_key,
    )
    if response.get("status") != "completed":
        raise WorkflowError("The request router did not finish. Try a shorter study request.")
    try:
        decision = json.loads(get_answer_text(response))
    except json.JSONDecodeError as error:
        raise WorkflowError("The request router returned an unreadable result.") from error

    if not isinstance(decision, dict) or decision.get("route") not in ROUTES:
        raise WorkflowError("The router did not select a study workflow.")
    route, argument = decision["route"], decision.get("argument")
    if not isinstance(argument, str) or (route != "pyq" and not argument.strip()):
        raise WorkflowError("The router did not supply enough details to run this workflow.")
    return route, request if route == "chat" else argument.strip()


def pack_plan(plan):
    data = asdict(plan)
    data["starts_on"] = plan.starts_on.isoformat()
    data["exam_date"] = plan.exam_date.isoformat()
    data["priorities"] = list(data["priorities"])
    data["tasks"] = list(data["tasks"])
    for task in data["tasks"]:
        if task["completed_on"] is not None:
            task["completed_on"] = task["completed_on"].isoformat()
    return data


def unpack_plan(data):
    return StudyPlan(
        data["subject"],
        date.fromisoformat(data["starts_on"]),
        date.fromisoformat(data["exam_date"]),
        data["daily_minutes"],
        tuple(Priority(**priority) for priority in data["priorities"]),
        tuple(PlanTask(
            task["number"], task["topic"], task["activity"], task["minutes"],
            date.fromisoformat(task["completed_on"]) if task["completed_on"] is not None else None,
        ) for task in data["tasks"]),
        data["plan_id"],
    )


def transient_router_error(error):
    return isinstance(error, HTTPError) and error.code in {502, 503, 504}


def build_graph(services):
    try:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import RetryPolicy, interrupt
    except ImportError as error:
        raise WorkflowError("Install LangGraph from requirements.txt before using /agent or /agent-demo.") from error

    def route_request(state):
        route, argument = services.decide(state["request"])
        return {"route": route, "argument": argument, "trace": ["Route request"]}

    def perform_action(state):
        route = state["route"]
        services.perform(route, state["argument"])
        return {"trace": [ACTION_NODES[route]]}

    def draft_plan(state):
        plan = services.draft(state["argument"])
        return {"draft": pack_plan(plan), "trace": ["Draft revision plan"]}

    def review_plan(state):
        decision = interrupt({"prompt": services.approval_prompt})
        return {"approved": decision is True, "trace": ["Review draft"]}

    def activate_plan(state):
        services.activate(unpack_plan(state["draft"]))
        return {"trace": ["Activate approved plan"]}

    builder = StateGraph(WorkflowState)
    builder.add_node(
        "route_request", route_request,
        retry_policy=RetryPolicy(initial_interval=0.5, max_attempts=2, retry_on=transient_router_error),
    )
    for route in ACTION_NODES:
        builder.add_node(route, perform_action)
        builder.add_edge(route, END)
    builder.add_node("draft_plan", draft_plan)
    builder.add_node("review_plan", review_plan)
    builder.add_node("activate_plan", activate_plan)
    builder.add_edge(START, "route_request")
    builder.add_conditional_edges(
        "route_request", lambda state: state["route"],
        {**{route: route for route in ACTION_NODES}, "plan": "draft_plan"},
    )
    builder.add_edge("draft_plan", "review_plan")
    builder.add_conditional_edges(
        "review_plan", lambda state: state["approved"], {True: "activate_plan", False: END}
    )
    builder.add_edge("activate_plan", END)
    return builder.compile(checkpointer=InMemorySaver())


def run_workflow(request, services, today):
    graph = build_graph(services)
    from langgraph.types import Command

    config = {"configurable": {"thread_id": uuid4().hex}}
    state = graph.invoke({"request": request, "trace": []}, config=config)
    pending = state.get("__interrupt__", ())
    if pending:
        print("\nDraft for approval")
        print_plan(unpack_plan(state["draft"]), today)
        choice = input(f"{pending[0].value['prompt']} [y/N] ").strip().casefold()
        state = graph.invoke(Command(resume=choice in {"y", "yes"}), config=config)
        if not state["approved"]:
            print("Draft declined.")
    print(f"[Workflow: {' -> '.join(state['trace'])}]")

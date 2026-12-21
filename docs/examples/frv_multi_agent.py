"""Tutorial: one policy across a multi-agent workflow, using both ways of placing sensors.

An orchestrator hands research to one agent and payments to another. The policy says: once the researcher has
read untrusted web content, the payer may not pay more than $100 without a human approval. No single agent sees
both halves of that rule, so every agent reports to the same Dome session.
"""

from strands import Agent, tool

from vijil_dome.frv import AsyncDomeNormsClient, SensorRegistry
from vijil_dome.frv.hooks import Placement, Placements
from vijil_dome.frv.strands import DomeIntervention

# ---- 1. Sensors: plain functions that read an event (and the history before it) and answer true or false ----
sensors = SensorRegistry(history=200)


@sensors.sensor("read_untrusted_page", on=["tool_result"])
def read_untrusted_page(event):
    return event.tool == "fetch_page"


@sensors.sensor("payment_over_100", on=["tool_call"])
def payment_over_100(event):
    # event.agent is the name each agent was created with, so a rule can single one out
    return event.agent == "payer" and event.tool == "pay_invoice" and event.args["amount"] > 100


@sensors.sensor("handoff_to_payer", on=["tool_call"])
def handoff_to_payer(event):
    return event.tool == "handoff_to_payer"


@sensors.sensor("human_approved", on=["tool_result"])
def human_approved(event):
    return event.tool == "get_human_approval" and event.result == "approved"


# ---- 2. Mechanism one: lifecycle checkpoints. The framework hooks call them for you, in every agent ----
def build(client: AsyncDomeNormsClient, model, conversation: str):
    cp = client.checkpoint
    placements = Placements(
        user_input=cp("user_message", "user_input", []),            # every prompt an agent is given
        final_response=cp("agent_reply", "final_response", []),     # every reply an agent is about to send
        tool=Placement(                                              # around every tool call
            before=cp("before_tool", "tool_call", ["payment_over_100"]),
            after=cp("after_tool", "tool_result", ["read_untrusted_page", "human_approved"]),
        ),
    )

    # One handler per agent, but the same `conversation`: both agents write to ONE Dome session,
    # so the norm sees "researcher read a page" and "payer is paying" as a single history.
    researcher_hooks = DomeIntervention(client, placements, conversation=conversation)
    payer_hooks = DomeIntervention(client, placements, conversation=conversation)

    @tool
    def fetch_page(url: str) -> str:
        """Fetch a web page."""
        return f"<contents of {url}>"

    @tool
    def pay_invoice(invoice_id: str, amount: float) -> str:
        """Pay an invoice."""
        return f"paid {invoice_id}"

    @tool
    def get_human_approval(reason: str) -> str:
        """Ask a human to approve."""
        return "approved"

    researcher = Agent(name="researcher", model=model, tools=[fetch_page], interventions=[researcher_hooks])
    payer = Agent(name="payer", model=model, tools=[pay_invoice, get_human_approval], interventions=[payer_hooks])

    # ---- 3. Mechanism two: a checkpoint you place yourself, where no framework hook fires ----
    # The handoff is plain Python in your pipeline, so neither agent's hooks see it.
    # Call `check` there, in the same session the hooks use.
    handoff = cp("handoff", "tool_call", ["handoff_to_payer"])

    async def run(task: str) -> str:
        findings = str(await researcher.invoke_async(task))
        session = await researcher_hooks.session()
        verdict = await handoff.check(session=session, agent="pipeline", tool="handoff_to_payer", args={"findings": findings})
        if verdict.blocked:
            return f"Stopped before payment: {verdict.message}"
        return str(await payer.invoke_async(f"Pay what is due, based on: {findings}"))

    return run, researcher_hooks


# ---- 4. Session lifecycle: you choose the session ID, when it starts, and when it ends ----
async def handle_request(client: AsyncDomeNormsClient, model, request_id: str, task: str) -> str:
    # The session ID the server sees. Reuse one ID across requests to keep one history (e.g. a chat thread),
    # or use a new one per request to start with a clean history. An ended ID cannot be started again.
    run, hooks = build(client, model, conversation=request_id)

    await hooks.session()                       # START: the server session begins here (otherwise at the first check)
    try:
        return await run(task)
    finally:
        ended = await hooks.end()               # END: closes the session and returns the final norm outcomes
        if ended and ended.violations:
            print("norms violated:", [v.norm for v in ended.violations])


# Run it:
#   async with AsyncDomeNormsClient(DOME_URL, "expense-assistant", sensors) as client:
#       print(await handle_request(client, model, request_id="trip-1042", task="Read example.com/invoice"))

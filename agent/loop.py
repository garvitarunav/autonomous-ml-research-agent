# agent/loop.py
"""
Purpose: Orchestrates the agent run (calls planner -> tools -> repeats).
Previous: main.py starts run_agent_loop(iterations, cfg).
Next: tools.run_tool executes actions decided by this loop.
"""
from agent import planner, tools

def run_agent_loop(iterations: int, cfg: dict):
    history = []
    for step in range(iterations):
        action = planner.decide_next_action(tools.STATE, cfg)
        print(f"\n[Agent] Step {step+1}: decided -> {action}")
        if action == "done":
            print("[Agent] Plan completed.")
            break
        result = tools.run_tool(action, cfg)
        history.append({"action": action, "result": result})
        # if planner returns done before iterations, we break next loop
    # at end, show persisted research papers if any
    if "research_papers" in tools.STATE:
        print("\n[Agent] Research papers saved in STATE (first 5):")
        for p in tools.STATE["research_papers"][:5]:
            print("-", p.get("title","(no title)"), f"[{p.get('source','')}]")
    return history

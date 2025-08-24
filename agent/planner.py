# agent/planner.py
"""
Purpose: Research-aware planner that chooses the next action.
Previous: agent/loop.py calls decide_next_action(state, cfg).
Next: Returns an action string that agent/tools.run_tool executes.
"""
from agent.research import ResearchFetcher

fetcher = ResearchFetcher()

def decide_next_action(state: dict, cfg: dict):
    """
    state: shared STATE dict (may contain X_train, model, evaluation, research_papers)
    cfg: configuration dict (contains 'task' and other run args)
    returns: action string: one of ['load_data','train_model','tune_model','evaluate_model','done']
    """
    # Step 1: load data if missing
    if "X_train" not in state or "y_train" not in state:
        return "load_data"

    # Step 2: if no model, fetch research first then train
    if "model" not in state:
        # determine task type for research
        task = cfg.get("task", "classification")
        # map some task names to research keys
        map_task = "nlp" if task == "text_classification" else ("vision" if task == "image_classification" else ("tabular" if task == "tabular_classification" else "classification"))
        papers = fetcher.fetch_research(map_task, max_results=3)
        # save papers into state for traceability
        state.setdefault("research_papers", papers)
        # print brief listing
        print("\n[Research] Top papers fetched:")
        for p in papers:
            title = p.get("title","(no title)")
            src = p.get("source","")
            link = p.get("link","")
            print(f"- {title} [{src}]")
            if link:
                print(f"  {link}")
        return "train_model"

    # Step 3: if model exists but tuning desired and not done, tune
    if cfg.get("n_trials", 0) and not state.get("tuned", False):
        return "tune_model"

    # Step 4: evaluate if not evaluated
    if "evaluation" not in state:
        return "evaluate_model"

    # Done
    return "done"

# agent/tools.py
"""
Purpose: Tool registry and executor that runs concrete ML/RAG steps and stores STATE.
Previous: planner.decide_next_action provides an action; loop.py calls run_tool(action,cfg).
Next: Calls ml_pipeline.* trainers/tuners and ml_pipeline.eval to persist models; STATE is used by planner.
"""
from ml_pipeline import data, models, tune
import ml_pipeline.eval as evalmod

# Shared run STATE (persisted in memory during a run)
STATE = {}

def run_tool(action: str, cfg: dict):
    task = cfg.get("task", "text_classification")

    if action == "load_data":
        if task == "text_classification":
            split = data.load_hf_text(dataset=cfg.get("hf_dataset","imdb"),
                                      text_col=cfg.get("hf_text_col","text"),
                                      label_col=cfg.get("hf_label_col","label"),
                                      frac=cfg.get("frac", 0.05))
        elif task == "tabular_classification":
            split = data.load_tabular_csv(path=cfg.get("csv_path"), label_col=cfg.get("csv_label_col"), test_size=0.2)
        elif task == "image_classification":
            split = data.load_image_folder(root=cfg.get("image_dir"), img_size=224, batch_size=cfg.get("batch_size",32))
        else:
            return {"error":"unsupported task for load_data"}
        STATE.update(split)
        return {"status":"ok","loaded":True, "n_train": len(split.get("X_train", []))}

    if action == "train_model":
        if task == "text_classification":
            model = models.train_text_baseline(STATE["X_train"], STATE["y_train"])
        elif task == "tabular_classification":
            model = models.train_tabular_xgb(STATE["X_train"], STATE["y_train"])
        elif task == "image_classification":
            model = models.train_image_resnet18(STATE["train_loader"], STATE["val_loader"], epochs=cfg.get("epochs",1))
        else:
            return {"error":"unsupported task for train_model"}
        STATE["model"] = model
        return {"status":"ok","model":"trained"}

    if action == "tune_model":
        if task == "text_classification":
            best = tune.tune_text(STATE["X_train"], STATE["y_train"], STATE["X_test"], STATE["y_test"], n_trials=cfg.get("n_trials",8))
        elif task == "tabular_classification":
            best = tune.tune_tabular_xgb(STATE["X_train"], STATE["y_train"], STATE["X_test"], STATE["y_test"], n_trials=cfg.get("n_trials",8))
        else:
            best = STATE.get("model")
        STATE["model"] = best
        STATE["tuned"] = True
        return {"status":"ok","model":"tuned"}

    if action == "evaluate_model":
        metrics = evalmod.evaluate(cfg.get("task","text_classification"), STATE)
        STATE["evaluation"] = metrics
        return {"status":"ok","metrics":metrics}

    return {"error": f"Unknown action: {action}"}

"""
eval.py
What: Task-aware evaluation and saving to artifacts/best_model.joblib
Prev: tune/train
Next: deploy/api.py
"""
import os, joblib
from sklearn.metrics import accuracy_score, classification_report

ART_DIR = "artifacts"; MODEL_PATH = os.path.join(ART_DIR, "best_model.joblib")

def evaluate(task, STATE):
    os.makedirs(ART_DIR, exist_ok=True)

    if task in ["text_classification","tabular_classification"]:
        model = STATE["model"]
        X_test, y_test = STATE["X_test"], STATE["y_test"]
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"[Eval] Accuracy: {acc:.4f}")
        print("[Eval] Report:\n", classification_report(y_test, preds, digits=4))
        joblib.dump(model, MODEL_PATH)
        return {"accuracy": float(acc), "model_path": MODEL_PATH}

    if task == "image_classification":
        # quick sanity eval on val set
        import torch
        model = STATE["model"]; loader = STATE["val_loader"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval(); correct=total=0
        with torch.no_grad():
            for x,y in loader:
                x,y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                correct += (pred==y).sum().item(); total += y.numel()
        acc = correct/total if total else 0.0
        torch.save(model.state_dict(), os.path.join(ART_DIR, "best_image_model.pt"))
        print(f"[Eval] Image Accuracy: {acc:.4f}")
        return {"accuracy": float(acc), "model_path": os.path.join(ART_DIR, "best_image_model.pt")}

    return {"error":"Unsupported task"}

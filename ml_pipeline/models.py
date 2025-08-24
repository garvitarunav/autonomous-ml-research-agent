"""
models.py
What: Trainers per task (text/tabular/image)
Prev: data loaders
Next: tune/eval
"""
# ---- Text ----
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def train_text_baseline(X_train, y_train):
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=5000)), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(X_train, y_train)
    return pipe

# ---- Tabular (XGBoost) ----
def train_tabular_xgb(X_train, y_train):
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=200, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        learning_rate=0.1, tree_method="hist", eval_metric="logloss"
    )
    model.fit(X_train, y_train)
    return model

# ---- Image (ResNet18) ----
def train_image_resnet18(train_loader, val_loader, epochs=1):
    import torch
    import torch.nn as nn
    from torchvision import models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = len(train_loader.dataset.classes)
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    net.to(device)

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(net(x), y); loss.backward(); opt.step()
    return net

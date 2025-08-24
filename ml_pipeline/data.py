"""
data.py
What: Data loaders for text (HF), tabular (CSV), image (folder)
Prev: tools.run_tool('load_data')
Next: models.* trainers
"""
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd

def load_hf_text(dataset="imdb", text_col="text", label_col="label", frac=0.05):
    ds = load_dataset(dataset)
    df = pd.DataFrame(ds["train"])
    if 0 < frac < 1.0:
        df = df.sample(frac=frac, random_state=42)
    X = df[text_col]
    y = df[label_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

def load_tabular_csv(path: str, label_col: str, test_size=0.2):
    df = pd.read_csv(path)
    X = df.drop(columns=[label_col])
    y = df[label_col]
    return _split(X, y, test_size)

def _split(X, y, test_size):
    return dict(*train_test_split(X, y, test_size=test_size, random_state=42, stratify=y))

# ----- Image (optional) -----
def load_image_folder(root: str, img_size=224, batch_size=32):
    try:
        import torch
        from torchvision import datasets, transforms
    except ImportError:
        raise RuntimeError("Install torch and torchvision to use image task.")
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(root=f"{root}/train", transform=tfm)
    val_ds   = datasets.ImageFolder(root=f"{root}/val",   transform=tfm)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return dict(train_loader=train_loader, val_loader=val_loader, num_classes=len(train_ds.classes))

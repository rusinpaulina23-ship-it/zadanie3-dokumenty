import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def crop_document(pil_img: Image.Image) -> Image.Image:
    img_rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = img_rgb.shape
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:5]:
        if cv2.contourArea(cnt) < h * w * 0.15:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rect = order_points(approx.reshape(4, 2))
            max_w = max(int(np.linalg.norm(rect[2] - rect[3])), int(np.linalg.norm(rect[1] - rect[0])))
            max_h = max(int(np.linalg.norm(rect[1] - rect[2])), int(np.linalg.norm(rect[0] - rect[3])))
            if max_w > 50 and max_h > 50:
                dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
                matrix = cv2.getPerspectiveTransform(rect, dst)
                warped = cv2.warpPerspective(img_rgb, matrix, (max_w, max_h))
                return Image.fromarray(warped)
    return Image.fromarray(img_rgb)


def preprocess_image(pil_img: Image.Image) -> Image.Image:
    cropped = crop_document(pil_img)
    img_rgb = np.array(cropped)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    h, w, _ = enhanced.shape
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    padded = cv2.copyMakeBorder(
        enhanced, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    return Image.fromarray(padded)


class DocTransform:
    def __init__(self, img_size: int = 224, is_train: bool = False):
        aug = []
        if is_train:
            aug = [
                transforms.RandomRotation(6),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        self.tf = transforms.Compose([
            transforms.Lambda(preprocess_image),
            *aug,
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.tf(img)


def train(
    data_dir: str = "/workspaces/dataset",
    epochs: int = 6,
    batch_size: int = 16,
    lr: float = 3e-4,
    model_path: str = "/workspaces/model.pth",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=DocTransform(is_train=True))
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=DocTransform(is_train=False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = correct / max(total, 1)
        print(f"Epoch {epoch}/{epochs} - Val Acc: {acc:.2%}")
        if acc >= best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "classes": train_ds.classes}, model_path)


def predict(image_path: str, model_path: str = "/workspaces/model.pth") -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)
    classes = ckpt["classes"]

    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()

    tf = DocTransform(is_train=False)
    img = Image.open(image_path)
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    return {cls: float(probs[i]) for i, cls in enumerate(classes)}


if __name__ == "__main__":
    # Oczekiwane klasy dokumentów: "dowod_osobisty", "faktura"
    train()
    print(predict("/workspaces/dataset/val/faktura/faktura_0.png"))

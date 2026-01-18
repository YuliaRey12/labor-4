# ================================================================
# 1. Импорты и проверка устройства
# ================================================================
import torch, torchvision, time, onnx, onnxruntime, numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print("total_memory_GB:", round(props.total_memory / (1024**3), 2))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
# ================================================================

# ================================================================
# 2. Преобразования и загрузка CIFAR-10
# ================================================================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_ds = datasets.CIFAR10(root="data", train=True,  download=True, transform=transform)
val_ds   = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=0)
# ================================================================

# ================================================================
# 3. A/B EfficientNet (B3 -> B0)
#    Замените B3 → B0, измерьте drop точности и прирост FPS
# ================================================================
MODEL_NAME = "b0"  # "b3" или "b0"

if MODEL_NAME == "b3":
    model = torchvision.models.efficientnet_b3(pretrained=True)
elif MODEL_NAME == "b0":
    model = torchvision.models.efficientnet_b0(pretrained=True)
else:
    raise ValueError("MODEL_NAME must be 'b3' or 'b0'")

model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 10)
model = model.to(device)

from tqdm import tqdm   # pip install tqdm

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

def accuracy(net, loader):
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (net(x).argmax(1) == y).sum().item()
            total   += y.size(0)
    return correct/total

def measure_fps(net, batch_size=64, runs=100):
    net.eval()
    x = torch.randn(batch_size, 3, 224, 224).to(device)

    with torch.no_grad():
        for _ in range(10):
            _ = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.time()
        for _ in range(runs):
            _ = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.time()

    fps = (runs * batch_size) / (end - start)
    return fps
# ================================================================

# ================================================================
# 4. Обучение и оценка (общий код для B3 и B0)
# ================================================================
for epoch in range(3):
    model.train()
    with tqdm(train_loader, desc=f"{MODEL_NAME} | Epoch {epoch+1}") as pbar:
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=loss.item())

    print(f"Epoch {epoch+1}  val-acc={accuracy(model, val_loader):.3f}")

final_acc = accuracy(model, val_loader)
final_fps = measure_fps(model, batch_size=64, runs=100)

print("MODEL:", MODEL_NAME)
print("VAL_ACC:", round(final_acc, 4))
print("FPS:", round(final_fps, 2))
# ================================================================

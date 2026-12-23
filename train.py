# Run in Google Colab with a GPU. First, in a separate cell:  !pip install onnx onnxscript
import kagglehub, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T

# 1. Get the pictures (FER-2013: 48x48 gray faces, 7 emotions)
path = kagglehub.dataset_download("msambare/fer2013")

# 2. Prepare the pictures
basic = [T.Grayscale(), T.ToTensor(), T.Normalize([0.5], [0.5])]
plain = T.Compose(basic)
augment = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10)] + basic)

train_full = datasets.ImageFolder(f"{path}/train", augment)
val_full = datasets.ImageFolder(f"{path}/train", plain)
test_set = datasets.ImageFolder(f"{path}/test", plain)
print(train_full.classes)

order = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(42)).tolist()
cut = int(0.9 * len(order))
train_dl = DataLoader(Subset(train_full, order[:cut]), batch_size=64, shuffle=True, num_workers=2)
val_dl = DataLoader(Subset(val_full, order[cut:]), batch_size=256)
test_dl = DataLoader(test_set, batch_size=256)

# 3. Build the brain (CNN)
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25))

model = nn.Sequential(
    block(1, 32), block(32, 64), block(64, 128), block(128, 256),
    nn.Flatten(), nn.Linear(256 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(256, 7))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)
model.to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=3)

def accuracy(dl):
    model.eval()
    good = total = 0
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu()
            good += (pred == y).sum().item()
            total += len(y)
    return good / total

# 4. Teach the brain
best = 0
for epoch in range(40):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    acc = accuracy(val_dl)
    sched.step(acc)
    print(f"Epoch {epoch+1}: validation accuracy {acc:.3f}")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "best.pt")

# 5. Final exam, then save for the website
model.load_state_dict(torch.load("best.pt"))
print(f"TEST accuracy: {accuracy(test_dl):.3f}")

model.cpu().eval()
torch.onnx.export(model, (torch.zeros(1, 1, 48, 48),), "emotion.onnx",
                  input_names=["face"], output_names=["scores"],
                  dynamo=True, external_data=False)

from google.colab import files
files.download("emotion.onnx")

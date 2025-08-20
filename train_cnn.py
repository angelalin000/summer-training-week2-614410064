# Step 0: 匯入必要模組
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, models
from rfmid_dataset import RFMiDDataset
from torchvision.models import resnet18, vgg16, resnet50
import wandb
from focal_loss import FocalLoss

# Step 1: 設定超參數（可手動調整）
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
IMG_SIZE = 224
TRAIN_SPLIT = 0.8

# wandb
wandb.init(
    project="RFMiD ",
    name="FocalLoss_resnet18",
    config={
        "learning_rate": 0.001,
        "epochs": 10,
        "batch_size": 32, 
        "loss_fn": "FocalLoss"
    }
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Step 2: 定義圖像轉換（Resize, Normalize 等）
transform = transforms.Compose([
    # Resize to (224, 224)
    # Convert to Tensor
    # Normalize
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Step 3: 建立 RFMiD Dataset
dataset = RFMiDDataset(csv_file='Retinal-disease-classification/Training_Set/RFMiD_Training_Labels.csv',
                       img_dir='Retinal-disease-classification/Training_Set/Training',
                       transform=transform)

# Step 4: 切分訓練集與驗證集
train_size = int(TRAIN_SPLIT * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])


# Step 5: 建立 DataLoader
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Step 6: 初始化模型
# 修改輸出層以對應 RFMiD 類別數
# resnet
model = models.resnet18(pretrained=True)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 46)
# vgg
# model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
# num_features = model.classifier[6].in_features
# model.classifier[6] = torch.nn.Linear(num_features, 46)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Step 7: 定義損失函數與 optimizer
# criterion = torch.nn.CrossEntropyLoss()  # CrossEntropyLoss
criterion = FocalLoss(alpha=1.0, gamma=2.0) # FocalLoss
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Step 8: 開始訓練迴圈
for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss, total_correct = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        # 前向傳播
        outputs = model(images)
        loss = criterion(outputs, labels)
        # 反向傳播與更新參數
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # 計算 loss
        total_loss += loss.item()
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
    train_loss = total_loss / len(train_loader)
    train_acc = total_correct / len(train_dataset)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

    model.eval()
    val_loss, val_correct , total_samples = 0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            # 驗證階段：計算 loss 與準確率
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            val_loss += loss.item() * batch_size
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size
    val_loss /= total_samples
    val_acc = val_correct / total_samples
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    
    # 記錄到 wandb（可選）
    wandb.log({
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

# Step 9: 儲存模型或畫出 loss/acc 曲線（可選）
torch.save(model.state_dict(), "rfmid_resnet18_03.pth")

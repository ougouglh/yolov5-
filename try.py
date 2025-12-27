import os
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights
import matplotlib.pyplot as plt


# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 定义早停机制
class EarlyStopping:
    def __init__(self, patience=5, delta=0.001):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# 定义 EfficientNetV2-l 模型
class EfficientNetV2WithLogisticRegression(nn.Module):
    def __init__(self):
        super(EfficientNetV2WithLogisticRegression, self).__init__()
        self.efficient_net = efficientnet_v2_l(weights=EfficientNet_V2_L_Weights.DEFAULT)

        # 替换最后的分类层
        in_features = self.efficient_net.classifier[1].in_features
        self.efficient_net.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 1)
        )

    def forward(self, x):
        x = self.efficient_net(x)
        return torch.sigmoid(x)


# 绘制损失和准确率
def draw_metrics(train_loss, test_loss, test_acc):
    plt.figure(figsize=(12, 5))
    plt.subplot(121, title='Loss')
    plt.plot(range(len(train_loss)), train_loss, color='blue', label='Train Loss')
    plt.plot(range(len(test_loss)), test_loss, color='red', label='Test Loss')
    plt.legend()
    plt.subplot(122, title='Test Accuracy')
    plt.plot(range(len(test_acc)), test_acc, color='r')
    plt.legend(['Test Accuracy'])
    plt.show()


# 获取预测概率和标签
def get_predictions_and_probs(model, data_loader, device):
    model.eval()
    predictions, probabilities, true_labels = [], [], []
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            probs = outputs.squeeze().cpu().numpy()  # 获取预测概率

            # 如果只有一个样本，确保 `probs` 是一个 1 维数组
            if probs.ndim == 0:
                probs = np.expand_dims(probs, axis=0)

            preds = (outputs > 0.5).float().cpu().numpy()  # 获取预测标签

            predictions.extend(preds)
            probabilities.extend(probs)
            true_labels.extend(labels.cpu().numpy())
    return predictions, probabilities, true_labels



if __name__ == '__main__':
    # 设置随机种子
    set_seed(42)

    # 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据增强和数据转换
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 加载训练和测试数据集
    train_data = ImageFolder(os.path.join('datasets/cats-images/train'), transform=transform_train)
    test_data = ImageFolder(os.path.join('datasets/cats-images/test'), transform=transform_test)

    # 创建数据加载器
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    # 初始化模型、损失函数和优化器
    model = EfficientNetV2WithLogisticRegression().to(device)

    # 解冻 EfficientNetV2-l 的最后两个 blocks 和分类层以增强特征学习
    for name, param in model.efficient_net.named_parameters():
        if 'blocks.5' in name or 'blocks.6' in name or 'classifier' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    early_stopping = EarlyStopping(patience=5, delta=0.001)

    # 添加变量用于追踪最佳指标
    best_accuracy = 0.0
    best_test_loss = float('inf')
    best_train_loss = float('inf')

    # 训练模型
    num_epochs = 40
    train_loss_list = []
    test_loss_list = []
    test_acc_list = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels.float().unsqueeze(1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_train_loss = running_loss / len(train_loader)
        train_loss_list.append(avg_train_loss)

        # 测试模型
        model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels.float().unsqueeze(1))
                test_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels.unsqueeze(1)).sum().item()

        avg_test_loss = test_loss / len(test_loader)
        test_accuracy = correct / total
        test_loss_list.append(avg_test_loss)
        test_acc_list.append(test_accuracy)

        print(
            f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, '
            f'Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}'
        )

        # 检查当前模型是否为最佳模型
        if (test_accuracy > best_accuracy or
                (test_accuracy == best_accuracy and avg_test_loss < best_test_loss) or
                (
                        test_accuracy == best_accuracy and avg_test_loss == best_test_loss and avg_train_loss < best_train_loss)):
            best_accuracy = test_accuracy
            best_test_loss = avg_test_loss
            best_train_loss = avg_train_loss
            torch.save(model.state_dict(), 'best_efficientnet_v2_large_logistic_model.pth')
            print(
                f"Model saved with accuracy: {best_accuracy:.4f}, test loss: {best_test_loss:.4f}, train loss: {best_train_loss:.4f} at epoch {epoch + 1}")

        # 检查是否应当早停
        early_stopping(avg_test_loss)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    # 训练结束后进行预测概率分析
    train_preds, train_probs, train_labels = get_predictions_and_probs(model, train_loader, device)
    test_preds, test_probs, test_labels = get_predictions_and_probs(model, test_loader, device)

    # 创建 DataFrame 保存预测概率和标签
    train_results = pd.DataFrame({
        "True Label": train_labels,
        "Predicted Label": train_preds,
        "Predicted Probability": train_probs
    })
    test_results = pd.DataFrame({
        "True Label": test_labels,
        "Predicted Label": test_preds,
        "Predicted Probability": test_probs
    })

    # 输出预测概率分析结果
    print("\n训练集预测概率分析:")
    print(train_results.head())  # 打印前几行，查看预测概率

    print("\n验证集预测概率分析:")
    print(test_results.head())  # 打印前几行，查看预测概率

    # 绘制训练过程的指标
    draw_metrics(train_loss_list, test_loss_list, test_acc_list)

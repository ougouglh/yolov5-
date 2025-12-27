import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from efficientnet_pytorch import EfficientNet
import matplotlib.pyplot as plt


# 定义包含 EfficientNet 的模型
class EfficientNetWithLogisticRegression(nn.Module):
    def __init__(self):
        super(EfficientNetWithLogisticRegression, self).__init__()
        # 加载 EfficientNet 的预训练模型，不指定 `num_classes`
        self.efficient_net = EfficientNet.from_name('efficientnet-b0')
        # 加载预训练权重，并忽略最后的 `_fc` 层
        state_dict = torch.load(r"C:\Users\浩浩\ku\adv-efficientnet-b0-b64d5a18.pth")
        del state_dict['_fc.weight']
        del state_dict['_fc.bias']
        self.efficient_net.load_state_dict(state_dict, strict=False)

        # 替换最后的 `_fc` 层为适合二分类问题的层，并添加 Dropout
        self.efficient_net._fc = nn.Sequential(
            nn.Dropout(p=0.5),           # 增加 Dropout 防止过拟合
            nn.Linear(1280, 1)           # 1280 是 EfficientNet-b0 的特征输出
        )

    def forward(self, x):
        x = self.efficient_net(x)
        return torch.sigmoid(x)  # 使用 Sigmoid 函数直接输出概率值


# 绘制损失和准确率
def draw_metrics(train_loss, test_loss, test_acc):
    plt.subplot(121, title='Loss')
    plt.plot(range(len(train_loss)), train_loss, color='blue', label='Train Loss')
    plt.plot(range(len(test_loss)), test_loss, color='red', label='Test Loss')
    plt.legend()
    plt.subplot(122, title='Test Accuracy')
    plt.plot(range(len(test_acc)), test_acc, color='r')
    plt.show()


if __name__ == '__main__':
    # 选择设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据增强和数据转换
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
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
    model = EfficientNetWithLogisticRegression().to(device)

    # 冻结 EfficientNet 的卷积层，仅训练最后一层
    for param in model.efficient_net.parameters():
        param.requires_grad = False
    for param in model.efficient_net._fc.parameters():
        param.requires_grad = True

    criterion = nn.BCELoss()  # 使用二元交叉熵损失
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)

    # 训练模型
    num_epochs = 10
    train_loss_list = []
    test_loss_list = []
    test_acc_list = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # 前向传播
            outputs = model(images)

            # 损失计算
            loss = criterion(outputs, labels.float().unsqueeze(1))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        train_loss_list.append(running_loss / len(train_loader))

        # 测试模型
        model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)

                # 前向传播
                outputs = model(images)

                # 损失计算
                loss = criterion(outputs, labels.float().unsqueeze(1))
                test_loss += loss.item()

                # 预测
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels.unsqueeze(1)).sum().item()

        test_loss_list.append(test_loss / len(test_loader))
        test_acc_list.append(correct / total)

        # 调整学习率
        scheduler.step(test_loss / len(test_loader))  # 使用测试集平均损失来调整学习率

        print(
            f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {running_loss / len(train_loader):.4f}, '
            f'Test Loss: {test_loss / len(test_loader):.4f}, Test Accuracy: {correct / total:.4f}'
        )

    # 绘制训练过程的指标
    draw_metrics(train_loss_list, test_loss_list, test_acc_list)

    # 保存模型
    torch.save(model.state_dict(), 'efficientnet_logistic_model.pth')

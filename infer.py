import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights
import torch.nn as nn

# 定义包含 EfficientNet 的模型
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

# 定义类别
classes = ['non-cat', 'cat']

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 实例化模型并加载参数
model = EfficientNetV2WithLogisticRegression().to(device)
model.load_state_dict(torch.load('2best_efficientnet_v2_large_logistic_model.pth', map_location=device))
model.eval()  # 设置为评估模式

# 图片预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 加载并预处理图片
image_path = '25.png'  # 替换为你想要测试的图片路径
image = Image.open(image_path).convert('RGB')
input_tensor = preprocess(image).unsqueeze(0).to(device)  # 增加 batch 维度

# 进行预测
with torch.no_grad():
    out = model(input_tensor)
    predicted_prob = out.item()
    prediction = classes[int(predicted_prob < 0.5)]
    print(f"这是一个 {prediction}，预测概率为: {predicted_prob:.4f}")

# 显示图片
plt.imshow(image)
plt.title(f"预测结果: {prediction}")
plt.axis('off')  # 关闭坐标轴
plt.show()

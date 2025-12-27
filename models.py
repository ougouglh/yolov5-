import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights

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

# 实例化模型并加载预训练权重
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EfficientNetV2WithLogisticRegression().to(device)
    print(model)
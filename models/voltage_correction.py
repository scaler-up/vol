import torch
import torch.nn as nn
from models.common import Conv, C3, autopad

class VoltageCorrectionModel(nn.Module):
    """电压校正模型 - 基于YOLOv5架构的多模态回归网络"""
    
    def __init__(self, img_size=256, voltage_dim=256, hidden_dim=512):
        super(VoltageCorrectionModel, self).__init__()
        
        # 图像编码器 (基于YOLOv5的backbone)
        self.image_encoder = nn.Sequential(
            Conv(3, 64, 6, 2, 2),  # 输入: 3x256x256 -> 64x128x128
            Conv(64, 128, 3, 2),   # 128x64x64
            C3(128, 128, 3),
            Conv(128, 256, 3, 2),  # 256x32x32
            C3(256, 256, 3),
            Conv(256, 512, 3, 2),  # 512x16x16
            C3(512, 512, 3),
            Conv(512, 1024, 3, 2), # 1024x8x8
            C3(1024, 1024, 2),
            nn.AdaptiveAvgPool2d(1)  # 全局平均池化 -> 1024x1x1
        )
        
        # 电压编码器
        self.voltage_encoder = nn.Sequential(
            nn.Linear(voltage_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 特征融合模块
        self.fusion = nn.Sequential(
            nn.Linear(1024 + hidden_dim, 2048),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2048, 1024),
            nn.ReLU()
        )
        
        # 解码器 - 预测校正电压
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, voltage_dim),  # 输出256维校正电压
            nn.Tanh()  # 假设电压值在[-1,1]范围内
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x_img, x_voltage):
        # 图像特征提取
        img_features = self.image_encoder(x_img)
        img_features = img_features.view(img_features.size(0), -1)  # [batch, 1024]
        
        # 电压特征提取
        volt_features = self.voltage_encoder(x_voltage)  # [batch, hidden_dim]
        
        # 特征融合
        combined = torch.cat([img_features, volt_features], dim=1)  # [batch, 1024+hidden_dim]
        fused = self.fusion(combined)  # [batch, 1024]
        
        # 预测校正电压
        correction_voltage = self.decoder(fused)  # [batch, voltage_dim]
        
        return correction_voltage


def parse_model(d, ch):  # model_dict, input_channels(3)
    """解析模型配置 - 兼容YOLOv5的配置方式"""
    return VoltageCorrectionModel(), sorted([0])  # 返回模型和保存的层索引
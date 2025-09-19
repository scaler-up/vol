import torch
import numpy as np
import pandas as pd
from models.voltage_correction import VoltageCorrectionModel
from PIL import Image
import torchvision.transforms as T
import os


class VoltageCorrector:
    """电压校正器"""

    def __init__(self, model_path, img_size=256, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.img_size = img_size
        self.model = VoltageCorrectionModel(img_size=img_size).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

    def predict_single(self, start_image_path, start_voltage):
        """预测单个样本的校正电压"""
        # 加载图像
        image = Image.open(start_image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 转换电压数据
        if isinstance(start_voltage, list):
            start_voltage = np.array(start_voltage)
        voltage_tensor = torch.FloatTensor(start_voltage).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            correction = self.model(image_tensor, voltage_tensor)

        return correction.cpu().numpy()[0]

    def predict_batch(self, data_dir, output_file='predictions.csv'):
        """批量预测整个数据集的校正电压"""
        # 加载电压数据
        start_voltages = pd.read_csv(os.path.join(data_dir, 'start_voltages.csv'), header=None).values
        predictions = []

        for idx, start_voltage in enumerate(start_voltages):
            # 构建图像路径
            img_path = os.path.join(data_dir, 'start_fields', f'start{idx + 1}.png')

            if os.path.exists(img_path):
                # 预测校正电压
                correction = self.predict_single(img_path, start_voltage)
                predictions.append(correction)
            else:
                print(f"Warning: Image {img_path} not found")
                predictions.append(np.zeros(256))  # 填充零值

        # 保存预测结果
        predictions_df = pd.DataFrame(predictions)
        predictions_df.to_csv(output_file, index=False, header=False)
        print(f"Predictions saved to {output_file}")

        return predictions


# 使用示例
if __name__ == '__main__':
    corrector = VoltageCorrector('voltage_correction_final.pth')

    # 示例1: 预测单个样本
    start_voltage = np.random.randn(256)  # 替换为实际电压数据
    correction = corrector.predict_single('path/to/start_fields/start1.png', start_voltage)
    print(f"Predicted correction voltage: {correction[:10]}...")  # 只显示前10个值

    # 示例2: 批量预测
    # corrector.predict_batch('path/to/test/data', 'test_predictions.csv')
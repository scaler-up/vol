import os
import glob
import pandas as pd
from PIL import Image
import torch
import torchvision.transforms as T


class VoltageCorrectionDataset(torch.utils.data.Dataset):
    """电压校正数据集类 - 新的文件结构"""

    def __init__(self, data_dir, img_size=256, transform=None, mode='train'):
        """
        初始化数据集

        Args:
            data_dir: 数据目录路径
            img_size: 图像大小
            transform: 图像变换
            mode: 'train' 或 'val'
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.transform = transform
        self.mode = mode

        # 加载电压数据
        self.start_voltages = pd.read_csv(os.path.join(data_dir, 'start_voltages.csv'), header=None).values
        self.end_voltages = pd.read_csv(os.path.join(data_dir, 'end_voltages.csv'), header=None).values

        # 检查数据一致性
        assert len(self.start_voltages) == len(self.end_voltages), \
            "起始电压和结束电压数量不一致"

        # 设置默认变换
        if transform is None:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
            ])

        # 检查图像文件是否存在
        self.valid_indices = []
        for idx in range(len(self.start_voltages)):
            start_img_path = os.path.join(data_dir, 'start_fields', f'start{idx + 1}.png')
            end_img_path = os.path.join(data_dir, 'end_fields', f'end{idx + 1}.png')

            if os.path.exists(start_img_path) and os.path.exists(end_img_path):
                self.valid_indices.append(idx)

        print(f"找到 {len(self.valid_indices)} 个有效数据样本")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        # 获取实际索引
        actual_idx = self.valid_indices[index]

        # 构建图像路径
        start_img_path = os.path.join(self.data_dir, 'start_fields', f'start{actual_idx + 1}.png')
        end_img_path = os.path.join(self.data_dir, 'end_fields', f'end{actual_idx + 1}.png')

        # 加载图像
        start_img = Image.open(start_img_path).convert('RGB')
        end_img = Image.open(end_img_path).convert('RGB')

        # 应用变换
        start_img_tensor = self.transform(start_img)
        end_img_tensor = self.transform(end_img)

        # 获取电压数据
        start_voltage = torch.FloatTensor(self.start_voltages[actual_idx])
        end_voltage = torch.FloatTensor(self.end_voltages[actual_idx])

        return {
            'start_image': start_img_tensor,
            'end_image': end_img_tensor,
            'start_voltage': start_voltage,
            'end_voltage': end_voltage,
            'index': actual_idx
        }

def exif_transpose(image):
    """
    Transpose a PIL image accordingly if it has an EXIF Orientation tag.
    Inplace version of https://github.com/python-pillow/Pillow/blob/master/src/PIL/ImageOps.py exif_transpose()

    :param image: The image to transpose.
    :return: An image.
    """
    exif = image.getexif()
    orientation = exif.get(0x0112, 1)  # default 1
    if orientation > 1:
        method = {2: Image.FLIP_LEFT_RIGHT,
                  3: Image.ROTATE_180,
                  4: Image.FLIP_TOP_BOTTOM,
                  5: Image.TRANSPOSE,
                  6: Image.ROTATE_270,
                  7: Image.TRANSVERSE,
                  8: Image.ROTATE_90,
                  }.get(orientation)
        if method is not None:
            image = image.transpose(method)
            del exif[0x0112]
            image.info["exif"] = exif.tobytes()
    return image

def create_voltage_dataloader(data_dir, batch_size=4, img_size=256, workers=8, mode='train'):
    """创建电压校正数据加载器"""

    dataset = VoltageCorrectionDataset(
        data_dir=data_dir,
        img_size=img_size,
        mode=mode
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=(mode == 'train'),
        pin_memory=True,
        #drop_last=(mode == 'train')
        drop_last=False
    )

    return dataloader


def create_voltage_datasets(data_dict, img_size=256):
    """创建训练和验证数据集"""

    train_dataset = VoltageCorrectionDataset(
        data_dir=data_dict['train'],
        img_size=img_size,
        mode='train'
    )

    val_dataset = VoltageCorrectionDataset(
        data_dir=data_dict['val'],
        img_size=img_size,
        mode='val'
    )

    return train_dataset, val_dataset
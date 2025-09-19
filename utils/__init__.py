"""
YOLOv5 utils package initialization with custom voltage correction utilities.
简化版 - 只导入我们实际需要的函数
"""

# 导入YOLOv5原有的核心工具模块
from . import (
    general, datasets, metrics, plots, torch_utils
)

# 导入我们自定义的电压校正相关函数
from .datasets import (
    create_voltage_dataloader,
    VoltageCorrectionDataset,
    create_voltage_datasets
)

from .general import (
    colorstr, check_file, check_dir, check_dataset,
    setup_device, print_args, plot_losses, compute_accuracy
)

# 导出我们自定义的函数
__all__ = [
    # 自定义数据集函数
    'create_voltage_dataloader',
    'VoltageCorrectionDataset',
    'create_voltage_datasets',

    # 自定义通用函数
    'colorstr', 'check_file', 'check_dir', 'check_dataset',
    'setup_device', 'print_args', 'plot_losses', 'compute_accuracy'
]

# 版本信息
__version__ = '7.0.0+custom'
__author__ = 'Ultralytics with custom voltage correction'
__license__ = 'AGPL-3.0'

def init():
    """Initialize the utils package."""
    from .general import set_logging
    set_logging()
    #print(f"YOLOv5 utils package with voltage correction initialized (version {__version__})")

# Auto-initialize when imported
init()
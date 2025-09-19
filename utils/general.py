import os
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import time
import glob
import math
import signal
import re
import contextlib
import pkg_resources as pkg
import platform
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_logging(name=None, verbose=True):
    # Sets level and returns logger
    rank = int(os.getenv('RANK', -1))  # rank in world for Multi-GPU trainings
    logging.basicConfig(format="%(message)s", level=logging.INFO if (verbose and rank in (-1, 0)) else logging.WARNING)
    return logging.getLogger(name)
LOGGER = set_logging(__name__)  # define globally (used in train.py, val.py, detect.py, etc.)

def make_divisible(x, divisor):
    # Returns x evenly divisible by divisor
    return math.ceil(x / divisor) * divisor

def segment2box(segment, width=640, height=640):
    # Convert 1 segment label to 1 box label, applying inside-image constraint, i.e. (xy1, xy2, ...) to (xyxy)
    x, y = segment.T  # segment xy
    inside = (x >= 0) & (y >= 0) & (x <= width) & (y <= height)
    x, y, = x[inside], y[inside]
    return np.array([x.min(), y.min(), x.max(), y.max()]) if any(x) else np.zeros((1, 4))  # xyxy


def resample_segments(segments, n=1000):
    # Up-sample an (n,2) segment
    for i, s in enumerate(segments):
        x = np.linspace(0, len(s) - 1, n)
        xp = np.arange(len(s))
        segments[i] = np.concatenate([np.interp(x, xp, s[:, i]) for i in range(2)]).reshape(2, -1).T  # segment xy
    return segments

# 颜色输出
class colorstr:
    """彩色字符串输出"""
    BLACK = '\033[30m'  # 黑色
    RED = '\033[31m'    # 红色
    GREEN = '\033[32m'  # 绿色
    YELLOW = '\033[33m' # 黄色
    BLUE = '\033[34m'   # 蓝色
    MAGENTA = '\033[35m' # 洋红色
    CYAN = '\033[36m'   # 青色
    WHITE = '\033[37m'  # 白色
    RESET = '\033[0m'   # 重置颜色
    
    @staticmethod
    def apply(color, *args):
        """应用颜色到文本"""
        return f"{color}{' '.join(map(str, args))}{colorstr.RESET}"

def check_file(file):
    """检查文件是否存在"""
    if not os.path.isfile(file):
        raise FileNotFoundError(f"File not found: {file}")
    return file

def check_dir(directory):
    """检查目录是否存在"""
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"Directory not found: {directory}")
    return directory

def is_chinese(s='人工智能'):
    # Is string composed of any Chinese characters?
    return re.search('[\u4e00-\u9fff]', s)

def try_except(func):
    # try-except function. Usage: @try_except decorator
    def handler(*args, **kwargs):
        try:
            func(*args, **kwargs)
        except Exception as e:
            print(e)

    return handler

def user_config_dir(dir='Ultralytics', env_var='YOLOV5_CONFIG_DIR'):
    # Return path of user configuration directory. Prefer environment variable if exists. Make dir if required.
    env = os.getenv(env_var)
    if env:
        path = Path(env)  # use environment variable
    else:
        cfg = {'Windows': 'AppData/Roaming', 'Linux': '.config', 'Darwin': 'Library/Application Support'}  # 3 OS dirs
        path = Path.home() / cfg.get(platform.system(), '')  # OS-specific config dir
        path = (path if is_writeable(path) else Path('/tmp')) / dir  # GCP and AWS lambda fix, only /tmp is writeable
    path.mkdir(exist_ok=True)  # make if required
    return path

def is_writeable(dir, test=False):
    # Return True if directory has write permissions, test opening a file with write permissions if test=True
    if test:  # method 1
        file = Path(dir) / 'tmp.txt'
        try:
            with open(file, 'w'):  # open file with write permissions
                pass
            file.unlink()  # remove file
            return True
        except OSError:
            return False
    else:  # method 2
        return os.access(dir, os.R_OK)  # possible issues on Windows

def is_ascii(s=''):
    # Is string composed of all ASCII (no UTF) characters? (note str().isascii() introduced in python 3.7)
    s = str(s)  # convert list, tuple, None, etc. to str
    return len(s.encode().decode('ascii', 'ignore')) == len(s)

def check_version(current='0.0.0', minimum='0.0.0', name='version ', pinned=False, hard=False):
    # Check version vs. required version
    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
    result = (current == minimum) if pinned else (current >= minimum)  # bool
    if hard:  # assert min requirements met
        assert result, f'{name}{minimum} required by YOLOv5, but {name}{current} is currently installed'
    else:
        return result

class Timeout(contextlib.ContextDecorator):
    # Usage: @Timeout(seconds) decorator or 'with Timeout(seconds):' context manager
    def __init__(self, seconds, *, timeout_msg='', suppress_timeout_errors=True):
        self.seconds = int(seconds)
        self.timeout_message = timeout_msg
        self.suppress = bool(suppress_timeout_errors)

    def _timeout_handler(self, signum, frame):
        raise TimeoutError(self.timeout_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self._timeout_handler)  # Set handler for SIGALRM
        signal.alarm(self.seconds)  # start countdown for SIGALRM to be raised

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.alarm(0)  # Cancel SIGALRM if it's scheduled
        if self.suppress and exc_type is TimeoutError:  # Suppress TimeoutError
            return True







def check_suffix(file='yolov5s.pt', suffix=('.pt',), msg=''):
    # Check file(s) for acceptable suffix
    if file and suffix:
        if isinstance(suffix, str):
            suffix = [suffix]
        for f in file if isinstance(file, (list, tuple)) else [file]:
            s = Path(f).suffix.lower()  # file suffix
            if len(s):
                assert s in suffix, f"{msg}{f} acceptable suffix is {suffix}"

def check_dataset(data_config):
    """检查数据集配置"""
    if isinstance(data_config, str):
        # 如果是文件路径，加载YAML配置
        with open(data_config, 'r') as f:
            data_config = yaml.safe_load(f)
    
    # 检查必要的键
    required_keys = ['train', 'val', 'nc']
    for key in required_keys:
        if key not in data_config:
            raise ValueError(f"Missing required key in dataset config: {key}")
    
    # 检查训练和验证目录是否存在
    check_dir(data_config['train'])
    check_dir(data_config['val'])
    
    return data_config

def increment_path(path, exist_ok=False, sep=''):
    """递增路径，避免覆盖现有文件"""
    path = Path(path)
    if path.exists() and not exist_ok:
        suffix = path.suffix
        path = path.with_suffix('')
        dirs = glob.glob(f"{path}{sep}*")
        matches = [re.search(rf"%s{sep}(\d+)" % path.stem, d) for d in dirs]
        i = [int(m.groups()[0]) for m in matches if m]
        i = max(i) + 1 if i else 2
        path = Path(f"{path}{sep}{i}{suffix}")
    return path

def set_logging(rank=-1):
    """设置日志"""
    logging.basicConfig(
        format="%(message)s",
        level=logging.INFO if rank in [-1, 0] else logging.WARN
    )

def init_seeds(seed=0):
    """初始化随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def time_sync():
    """同步CUDA时间"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()

def xywh2xyxy(x):
    """转换边界框格式"""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y

def xyxy2xywh(x):
    # Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = (x[:, 0] + x[:, 2]) / 2  # x center
    y[:, 1] = (x[:, 1] + x[:, 3]) / 2  # y center
    y[:, 2] = x[:, 2] - x[:, 0]  # width
    y[:, 3] = x[:, 3] - x[:, 1]  # height
    return y

def clip_coords(boxes, img_shape):
    """裁剪坐标到图像边界内"""
    boxes[:, 0].clamp_(0, img_shape[1])  # x1
    boxes[:, 1].clamp_(0, img_shape[0])  # y1
    boxes[:, 2].clamp_(0, img_shape[1])  # x2
    boxes[:, 3].clamp_(0, img_shape[0])  # y2

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """缩放坐标到原始图像尺寸"""
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    
    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords

def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, multi_label=False):
    """非极大值抑制"""
    # 这里简化实现，实际使用时需要完整实现
    return prediction

def plot_images(images, targets, paths=None, fname='images.jpg'):
    """绘制图像和标签"""
    # 这里简化实现
    pass

def fitness(x):
    """模型适应度计算"""
    # 这里简化实现
    return 0.0

def one_cycle(y1=0.0, y2=1.0, steps=100):
    """单周期学习率调度"""
    return lambda x: ((1 - math.cos(x * math.pi / steps)) / 2) * (y2 - y1) + y1

def check_amp(model):
    """检查混合精度训练"""
    device = next(model.parameters()).device
    return device.type != 'cpu'

def copy_attr(a, b, include=(), exclude=()):
    """复制属性"""
    for k, v in b.__dict__.items():
        if (len(include) and k not in include) or k.startswith('_') or k in exclude:
            continue
        else:
            setattr(a, k, v)

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=30, verbose=False, delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
    
    def __call__(self, val_loss, model):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
    
    def save_checkpoint(self, val_loss, model):
        """保存检查点"""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def print_args(args):
    """打印参数"""
    logger.info(colorstr.apply(colorstr.CYAN, 'Arguments:'))
    for k, v in vars(args).items():
        logger.info(f'{k}: {v}')

def setup_device(device=''):
    """设置设备"""
    if device and device.lower() != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = device
        assert torch.cuda.is_available(), f'CUDA unavailable, invalid device {device} requested'
        cuda = True
        device = torch.device('cuda')
    else:
        cuda = False
        device = torch.device('cpu')
    
    logger.info(f'Using device: {device}')
    return device, cuda

def load_model_weights(model, weights_path, device):
    """加载模型权重"""
    if weights_path.endswith('.pt') or weights_path.endswith('.pth'):
        checkpoint = torch.load(weights_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        logger.info(f'Loaded weights from {weights_path}')
    else:
        raise ValueError(f'Unsupported weights format: {weights_path}')
    
    return model

def save_model(model, path, optimizer=None, scheduler=None, epoch=None, loss=None):
    """保存模型"""
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict() if optimizer else None,
        'scheduler': scheduler.state_dict() if scheduler else None,
        'epoch': epoch,
        'loss': loss
    }
    torch.save(checkpoint, path)
    logger.info(f'Model saved to {path}')

def compute_accuracy(predictions, targets, threshold=0.5):
    """计算准确率（用于回归任务的简化版本）"""
    mse = torch.mean((predictions - targets) ** 2)
    return 1.0 / (1.0 + mse.item())  # 将MSE转换为"准确率"

def plot_losses(train_losses, val_losses, save_path='loss_plot.png'):
    """绘制损失曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    logger.info(f'Loss plot saved to {save_path}')
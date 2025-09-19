import os
import torch
import torch.nn as nn
import torch.optim as optim
from models.voltage_correction import VoltageCorrectionModel
from utils.datasets import create_voltage_dataloader, create_voltage_datasets
from utils.general import colorstr, check_dataset, check_file, check_dir, setup_device, print_args
import logging
from datetime import datetime
from pathlib import Path
import yaml
import csv
import json


def setup_logging_and_dirs(opt):
    """设置日志文件和训练保存目录"""

    # 创建runs目录
    runs_dir = Path('runs')
    runs_dir.mkdir(exist_ok=True)

    # 查找最新的run目录
    existing_runs = [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('run')]
    if existing_runs:
        # 提取数字并找到最大值
        run_numbers = []
        for run_dir in existing_runs:
            try:
                num = int(run_dir.name[3:])
                run_numbers.append(num)
            except ValueError:
                continue
        next_run_num = max(run_numbers) + 1 if run_numbers else 1
    else:
        next_run_num = 1

    # 创建新的run目录
    run_dir = runs_dir / f'run{next_run_num}'
    run_dir.mkdir()

    # 创建子目录
    (run_dir / 'weights').mkdir()
    (run_dir / 'logs').mkdir()
    (run_dir / 'plots').mkdir()
    (run_dir / 'configs').mkdir()

    # 设置日志
    log_file = run_dir / 'logs' / 'training.log'

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger('VoltageCorrection')

    logger.info(f'Training run {next_run_num} started at {datetime.now()}')
    logger.info(f'Run directory: {run_dir}')

    return run_dir, logger


def save_configs(run_dir, opt, hyp, data_dict):
    """保存配置信息"""
    config_dir = run_dir / 'configs'

    # 保存训练配置
    train_config = {
        'epochs': opt.epochs,
        'batch_size': opt.batch_size,
        'img_size': opt.img_size,
        'workers': opt.workers,
        'device': str(opt.device),
        'data_config': opt.data
    }

    with open(config_dir / 'train_config.json', 'w', encoding='utf-8') as f:
        json.dump(train_config, f, indent=4, ensure_ascii=False)

    # 保存超参数
    with open(config_dir / 'hyp.json', 'w', encoding='utf-8') as f:
        json.dump(hyp, f, indent=4, ensure_ascii=False)

    # 保存数据配置
    with open(config_dir / 'data_config.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(data_dict, f, allow_unicode=True)


def save_training_history(run_dir, train_losses, val_losses, learning_rates):
    """保存训练历史"""
    history_file = run_dir / 'logs' / 'training_history.csv'

    with open(history_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'Learning_Rate'])

        for epoch, (train_loss, val_loss, lr) in enumerate(zip(train_losses, val_losses, learning_rates)):
            writer.writerow([epoch + 1, f'{train_loss:.6f}', f'{val_loss:.6f}', f'{lr:.6f}'])


def train_voltage(hyp, opt, device, run_dir, logger):
    """训练电压校正模型"""

    # 加载数据配置
    with open(opt.data, encoding="utf-8") as f:
        data_dict = yaml.safe_load(f)

    # 保存配置
    save_configs(run_dir, opt, hyp, data_dict)

    # 检查数据文件是否存在
    train_start_voltages = os.path.join(data_dict['train'], data_dict.get('start_voltages_file', 'start_voltages.csv'))
    train_end_voltages = os.path.join(data_dict['train'], data_dict.get('end_voltages_file', 'end_voltages.csv'))
    val_start_voltages = os.path.join(data_dict['val'], data_dict.get('start_voltages_file', 'start_voltages.csv'))
    val_end_voltages = os.path.join(data_dict['val'], data_dict.get('end_voltages_file', 'end_voltages.csv'))

    check_file(train_start_voltages)
    check_file(train_end_voltages)
    check_file(val_start_voltages)
    check_file(val_end_voltages)

    # 检查图像目录
    train_start_fields = os.path.join(data_dict['train'], data_dict.get('start_fields_dir', 'start_fields'))
    train_end_fields = os.path.join(data_dict['train'], data_dict.get('end_fields_dir', 'end_fields'))
    val_start_fields = os.path.join(data_dict['val'], data_dict.get('start_fields_dir', 'start_fields'))
    val_end_fields = os.path.join(data_dict['val'], data_dict.get('end_fields_dir', 'end_fields'))

    check_dir(train_start_fields)
    check_dir(train_end_fields)
    check_dir(val_start_fields)
    check_dir(val_end_fields)

    # 创建数据加载器
    train_loader = create_voltage_dataloader(
        data_dir=data_dict['train'],
        batch_size=opt.batch_size,
        img_size=opt.img_size,
        workers=opt.workers,
        mode='train'
    )

    val_loader = create_voltage_dataloader(
        data_dir=data_dict['val'],
        batch_size=opt.batch_size,
        img_size=opt.img_size,
        workers=opt.workers,
        mode='val'
    )

    logger.info(f"Training: {len(train_loader.dataset)} samples")
    logger.info(f"Validation: {len(val_loader.dataset)} samples")

    # 初始化模型
    model = VoltageCorrectionModel(
        img_size=opt.img_size,
        voltage_dim=data_dict['nc']
    ).to(device)

    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=hyp['lr0'], weight_decay=hyp['weight_decay'])

    # 学习率调度器
    lf = lambda x: (1 - x / opt.epochs) * (1.0 - hyp['lrf']) + hyp['lrf']  # linear
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    # 损失函数
    criterion = nn.MSELoss()

    # 训练循环
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    learning_rates = []

    for epoch in range(opt.epochs):
        model.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            start_images = batch['start_image'].to(device)
            start_voltages = batch['start_voltage'].to(device)
            target_voltages = batch['end_voltage'].to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs = model(start_images, start_voltages)

            # 计算损失
            loss = criterion(outputs, target_voltages)

            # 反向传播
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if batch_idx % 50 == 0 and opt.verbose:
                logger.info(f'Epoch: {epoch} [{batch_idx * len(start_images)}/{len(train_loader.dataset)}] '
                            f'Loss: {loss.item():.6f}')

        # 验证
        val_loss = validate(model, val_loader, criterion, device)

        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        learning_rates.append(current_lr)

        # 记录损失
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss)

        # 打印训练信息
        logger.info(f'Epoch {epoch + 1}/{opt.epochs}, '
                    f'Train Loss: {train_losses[-1]:.6f}, '
                    f'Val Loss: {val_losses[-1]:.6f}, '
                    f'LR: {current_lr:.6f}')

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = run_dir / 'weights' / 'best_voltage_correction.pth'
            torch.save(model.state_dict(), model_path)
            logger.info(f'Best model saved with val loss: {val_loss:.6f}')

    # 保存最终模型
    final_model_path = run_dir / 'weights' / 'voltage_correction_final.pth'
    torch.save(model.state_dict(), final_model_path)

    # 保存训练历史
    save_training_history(run_dir, train_losses, val_losses, learning_rates)

    logger.info("Training completed. Final model saved.")

    # 绘制损失曲线
    from utils.general import plot_losses
    plot_path = run_dir / 'plots' / 'training_losses.png'
    plot_losses(train_losses, val_losses, str(plot_path))


def validate(model, val_loader, criterion, device):
    """验证模型"""
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            start_images = batch['start_image'].to(device)
            start_voltages = batch['start_voltage'].to(device)
            target_voltages = batch['end_voltage'].to(device)

            outputs = model(start_images, start_voltages)
            loss = criterion(outputs, target_voltages)
            val_loss += loss.item()

    return val_loss / len(val_loader)


if __name__ == '__main__':
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/voltage_correction.yaml', help='dataset.yaml path')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16, help='total batch size for all GPUs')
    parser.add_argument('--img-size', type=int, default=256, help='train, val image size (pixels)')
    parser.add_argument('--workers', type=int, default=8, help='maximum number of dataloader workers')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--verbose', action='store_true', help='show progress bar')
    opt = parser.parse_args()

    # 超参数
    hyp = {
        'lr0': 0.001,  # 初始学习率
        'lrf': 0.01,  # 最终学习率倍数
        'weight_decay': 5e-4,
    }

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if opt.device:
        device = torch.device(opt.device)

    # 设置日志和目录
    run_dir, logger = setup_logging_and_dirs(opt)

    logger.info(f"Using device: {device}")

    # 开始训练
    train_voltage(hyp, opt, device, run_dir, logger)
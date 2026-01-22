import datetime
import os
import platform
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.deeplabv3_plus import DeepLab
from nets.deeplabv3_training import get_lr_scheduler, set_optimizer_lr, weights_init
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


def read_classes(classes_path: str):
    """
    一行一个类名。要求第一行是 background（class id = 0）。
    返回：classes(list[str])
    """
    if not os.path.exists(classes_path):
        return None
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = [x.strip() for x in f.readlines()]
    classes = [c for c in classes if c != ""]
    if len(classes) == 0:
        raise ValueError(f"[cls] {classes_path} is empty.")
    if classes[0].lower() != "background":
        raise ValueError(f"[cls] 第一行必须是 background，但你现在是：{classes[0]}")
    return classes


def guess_batch_by_vram_gb(vram_gb: float):
    """
    给一个“稳收敛优先”的 batch 建议（512x512 + mobilenet deeplab）。
    """
    if vram_gb >= 35: return 64, 32
    if vram_gb >= 22: return 48, 24
    if vram_gb >= 14: return 32, 16
    if vram_gb >= 10: return 24, 12
    if vram_gb >= 7:  return 16, 8
    return 8, 4


if __name__ == "__main__":
    # --------------------------------------------------#
    # 基础开关
    # --------------------------------------------------#
    Cuda = True
    seed = 11
    distributed = False
    sync_bn = False
    fp16 = True

    # --------------------------------------------------#
    # 类别
    # --------------------------------------------------#
    classes_path = "model_data/cls_classes.txt"
    classes = read_classes(classes_path)
    num_classes = len(classes)  # 自动计算类别数

    # --------------------------------------------------#
    # 模型配置
    # --------------------------------------------------#
    backbone = "mobilenet"

    # ✅ 修复点1：这里虽然设为 True，表示我们"想"用预训练权重...
    # 但是在下面构建 DeepLab 时，我们会传 False，防止它去外网瞎下载
    pretrained = True

    # 预训练权重路径（确保文件真实存在于 model_data 下）
    model_path = "model_data/deeplab_mobilenetv2.pth"

    downsample_factor = 16
    input_shape = [512, 512]

    # --------------------------------------------------#
    # 训练 epoch
    # --------------------------------------------------#
    Init_Epoch = 0
    Freeze_Epoch = 15
    UnFreeze_Epoch = 100
    Freeze_Train = True

    # --------------------------------------------------#
    # Batch Size
    # --------------------------------------------------#
    AUTO_BATCH = True
    Freeze_batch_size = 32
    Unfreeze_batch_size = 16

    # --------------------------------------------------#
    # 优化器
    # --------------------------------------------------#
    optimizer_type = "adamw"
    Init_lr = 5e-4
    Min_lr = Init_lr * 0.05
    momentum = 0.9
    weight_decay = 1e-4
    lr_decay_type = "cos"

    save_period = 5
    save_dir = "logs"

    eval_flag = True
    eval_period = 5

    # --------------------------------------------------#
    # 数据集路径
    # --------------------------------------------------#
    VOCdevkit_path = "VOCdevkit"

    # --------------------------------------------------#
    # Loss 配置 (✅ 强制关闭 Dice Loss 以保收敛)
    # --------------------------------------------------#
    dice_loss = False
    focal_loss = False
    cls_weights = np.ones([num_classes], np.float32)

    # --------------------------------------------------#
    # Workers
    # --------------------------------------------------#
    if platform.system().lower().startswith("win"):
        num_workers = 4
    else:
        num_workers = 4

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_rank = 0
    rank = 0

    if AUTO_BATCH and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        fb, ub = guess_batch_by_vram_gb(vram_gb)
        Freeze_batch_size, Unfreeze_batch_size = fb, ub
        print(f"[AUTO_BATCH] GPU={props.name}, VRAM={vram_gb:.1f}GB -> Freeze_bs={fb}, Unfreeze_bs={ub}")

    # -------------------------#
    # 构建模型
    # -------------------------#
    # ✅ 修复点2：强制 pretrained=False
    # 这样 DeepLab 类就不会尝试去 Google/PyTorch 下载权重，从而避免连接错误
    model = DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=False
    )

    # 如果不加载预训练，就随机初始化（但下面我们会加载的）
    if not pretrained:
        weights_init(model)

    # -------------------------#
    # 手动加载本地预训练权重
    # -------------------------#
    if model_path != "" and os.path.exists(model_path):
        print(f"Load weights {model_path}.")
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)

        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)

        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)

        print("\nSuccessful Load Key Num:", len(load_key))
        print("Fail To Load Key num:", len(no_load_key))
        print("---------------------------------------------------------")
        print("✅ 成功加载本地权重！如果 Key Num > 0 说明加载正常。")
        print("   (Head部分不匹配是正常的，因为分类数不同)")
        print("---------------------------------------------------------")
    else:
        print(f"[WARN] model_path not found: {model_path} (will train from random init)")

    # -------------------------#
    # Loss 记录
    # -------------------------#
    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(save_dir, "loss_" + str(time_str))
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    if fp16:
        from torch.cuda.amp import GradScaler

        scaler = GradScaler()
    else:
        scaler = None

    model_train = model.train()
    if Cuda and torch.cuda.is_available():
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    train_txt = os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/train.txt")
    val_txt = os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt")

    with open(train_txt, "r", encoding="utf-8") as f:
        train_lines = f.readlines()
    with open(val_txt, "r", encoding="utf-8") as f:
        val_lines = f.readlines()

    num_train = len(train_lines)
    num_val = len(val_lines)

    show_config(
        num_classes=num_classes, backbone=backbone, model_path=model_path, input_shape=input_shape,
        Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch,
        Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size, Freeze_Train=Freeze_Train,
        Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum,
        lr_decay_type=lr_decay_type,
        save_period=save_period, save_dir=save_dir, num_workers=num_workers, num_train=num_train, num_val=num_val
    )

    train_dataset = DeeplabDataset(train_lines, input_shape, num_classes, True, VOCdevkit_path)
    val_dataset = DeeplabDataset(val_lines, input_shape, num_classes, False, VOCdevkit_path)

    UnFreeze_flag = False

    if Freeze_Train:
        for param in model.backbone.parameters():
            param.requires_grad = False

    batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

    nbs = 16
    if optimizer_type.lower() in ["adam", "adamw"]:
        lr_limit_max = 8e-4
        lr_limit_min = 5e-6
    else:
        lr_limit_max = 1e-1
        lr_limit_min = 5e-4

    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 0.1), lr_limit_max * 0.1)

    if optimizer_type.lower() == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay)

    lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

    epoch_step = num_train // batch_size
    epoch_step_val = max(1, num_val // batch_size)

    if epoch_step == 0:
        raise ValueError("Batch Size 过大导致 steps=0，请把 Batch Size 调小。")

    gen = DataLoader(
        train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed),
    )
    gen_val = DataLoader(
        val_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, drop_last=False, collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed),
    )

    eval_callback = EvalCallback(
        model, input_shape, num_classes, val_lines, VOCdevkit_path, log_dir, Cuda,
        eval_flag=eval_flag, period=eval_period
    )

    for epoch in range(Init_Epoch, UnFreeze_Epoch):
        if epoch >= Freeze_Epoch and (not UnFreeze_flag) and Freeze_Train:
            batch_size = Unfreeze_batch_size
            Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
            Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 0.1), lr_limit_max * 0.1)
            lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

            for param in model.backbone.parameters():
                param.requires_grad = True

            epoch_step = num_train // batch_size
            epoch_step_val = max(1, num_val // batch_size)
            if epoch_step == 0:
                raise ValueError("Unfreeze Batch Size 过大导致 steps=0。")

            gen = DataLoader(
                train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
                pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed),
            )
            gen_val = DataLoader(
                val_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers,
                pin_memory=True, drop_last=False, collate_fn=deeplab_dataset_collate,
                worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed),
            )
            UnFreeze_flag = True

        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        fit_one_epoch(
            model_train, model, loss_history, eval_callback, optimizer, epoch,
            epoch_step, epoch_step_val, gen, gen_val,
            UnFreeze_Epoch, Cuda, dice_loss, focal_loss, cls_weights, num_classes,
            fp16, scaler, save_period, save_dir, local_rank
        )

    loss_history.writer.close()
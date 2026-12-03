"""จำแนกภาพ: MobileNetV2 (pretrained ImageNet) -> เทรน 2 ขั้น -> quantize int8 (.espdl) สำหรับ ESP32-S3

บนบอร์ด firmware ตัดตรงกลางภาพเป็นสี่เหลี่ยมจัตุรัส แล้วย่อเป็น img_size (nearest) และ normalize แบบ ImageNet
-> ที่นี่ทำแบบเดียวกัน (SquareCenterCrop + MEAN/STD ต้องตรงกับ main/classifier.cpp)
"""
import copy
import os
import random
import time
from collections import defaultdict

from .common import SEED, TARGET, WORK, figure, grid, save_fig
from .icons import TIP, WARN

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

DEFAULTS = dict(img_size=128, hflip=True, epochs_head=5, epochs_ft=15, use_tqt=False, batch=32, val_split=0.2)


class SquareCenterCrop:
    def __call__(self, img):
        import torchvision.transforms as T

        return T.functional.center_crop(img, min(img.size))


def transforms(img_size, hflip):
    import torchvision.transforms as T

    # บนบอร์ดย่อภาพแบบ nearest; ตอนเทรนสุ่มทั้ง nearest/bilinear ให้โมเดลชินทั้งคู่
    def rrc(interp):
        return T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.18), interpolation=interp)

    train_tf = T.Compose([
        SquareCenterCrop(),
        T.RandomChoice([rrc(T.InterpolationMode.BILINEAR), rrc(T.InterpolationMode.NEAREST)]),
        *([T.RandomHorizontalFlip()] if hflip else []),
        T.RandomRotation(10),
        T.ColorJitter(0.35, 0.35, 0.3, 0.03),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([
        SquareCenterCrop(),
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def _confusion(y_true, y_pred, classes, title, cmap, path):
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    n = len(classes)
    fig = figure(max(4.5, 0.6 * n + 2.5), max(4, 0.6 * n + 2))
    ax = fig.add_subplot()
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=range(n)), display_labels=classes).plot(
        ax=ax, xticks_rotation=45, cmap=cmap, colorbar=False)
    ax.set_title(title)
    return save_fig(fig, path)


class _Stop(Exception):
    pass


def train(job, ds, cfg, out_dir):
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import ImageFolder
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    cfg = {**DEFAULTS, **cfg}
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = int(cfg["img_size"])
    shots = WORK / "results"

    # ---- ข้อมูล
    job.set(0.01, "เตรียมข้อมูล")
    train_tf, eval_tf = transforms(img_size, cfg["hflip"])
    ds_train_full = ImageFolder(ds.root, transform=train_tf)
    ds_eval_full = ImageFolder(ds.root, transform=eval_tf)
    classes = ds_train_full.classes
    n_cls = len(classes)

    by_cls = defaultdict(list)  # แบ่ง train/val แบบรักษาสัดส่วนทุกคลาส
    for i, (_, y) in enumerate(ds_train_full.samples):
        by_cls[y].append(i)
    train_idx, val_idx = [], []
    rng = random.Random(SEED)
    for y, idx in by_cls.items():
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * cfg["val_split"]))
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    train_ds, val_ds = Subset(ds_train_full, train_idx), Subset(ds_eval_full, val_idx)
    bs = int(cfg["batch"])
    workers = min(4, os.cpu_count() or 2)
    train_loader = DataLoader(train_ds, bs, shuffle=True, num_workers=workers, drop_last=len(train_ds) > bs)
    val_loader = DataLoader(val_ds, bs, shuffle=False, num_workers=workers)
    job.log(f"{n_cls} คลาส: {classes} | train {len(train_ds)} ภาพ | val {len(val_ds)} ภาพ | {device}")

    images = []
    # ตัวอย่างภาพหลังสุ่มปรับ (สิ่งที่โมเดลเห็นตอนเทรน)
    aug = []
    for i in rng.sample(range(len(train_ds)), min(12, len(train_ds))):
        x, y = train_ds[i]
        arr = (x.permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)
        aug.append(Image.fromarray((arr * 255).astype("uint8")))
    images.append((grid(aug, 6, shots / "augment.jpg", cell=150), "ภาพที่โมเดลเห็นตอนเทรน (สุ่มครอป/หมุน/ปรับแสง)"))

    # ---- โมเดล: ReLU6 -> ReLU (ESP-PPQ ทำ layerwise equalization ได้ดีกับ ReLU) + หัวใหม่ตามจำนวนคลาส
    def relu6_to_relu(m):
        for name, child in m.named_children():
            if isinstance(child, nn.ReLU6):
                setattr(m, name, nn.ReLU(inplace=True))
            else:
                relu6_to_relu(child)
        return m

    model = relu6_to_relu(mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1))
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, n_cls))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    @torch.no_grad()
    def evaluate(m, loader):
        m.eval()
        correct = total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (m(x).argmax(1) == y).sum().item()
            total += y.numel()
        return correct / max(total, 1)

    eh, ef = int(cfg["epochs_head"]), int(cfg["epochs_ft"])
    total_steps = max(1, (eh + ef) * len(train_loader))
    state = {"step": 0, "epoch": 0, "stopped": False}

    def run_phase(epochs, lr, train_backbone, label):
        for p in model.features.parameters():
            p.requires_grad = train_backbone
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.15)
        best_acc, best_state = -1, None
        try:
            for ep in range(epochs):
                model.train()
                if not train_backbone:
                    model.features.eval()  # คง BatchNorm ของ backbone ไว้ตอนเทรนเฉพาะหัว
                t0, loss_sum, n = time.time(), 0.0, 0
                for x, y in train_loader:
                    if job.stop_req:
                        raise _Stop
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    loss = criterion(model(x), y)
                    loss.backward()
                    opt.step()
                    sched.step()
                    loss_sum += loss.item() * y.size(0)
                    n += y.size(0)
                    state["step"] += 1
                    job.set(0.03 + 0.75 * state["step"] / total_steps)
                acc = evaluate(model, val_loader)
                state["epoch"] += 1
                job.point(state["epoch"], "val accuracy %", acc * 100)
                job.log(f"{label} ep {ep + 1:2d}/{epochs}  loss {loss_sum / max(n, 1):.4f}  "
                        f"val acc {acc * 100:5.1f}%  ({time.time() - t0:.0f}s)")
                if acc >= best_acc:
                    best_acc, best_state = acc, copy.deepcopy(model.state_dict())
        except _Stop:
            state["stopped"] = True
            job.log("[หยุด] หยุดตามที่สั่ง — ใช้ผลที่ดีที่สุดจนถึงตอนนี้")
        if best_state is not None:
            model.load_state_dict(best_state)
        return best_acc

    job.set(0.03, "ขั้นที่ 1: เทรนหัว classifier")
    acc = run_phase(eh, 1e-3, False, "หัว")
    if ef > 0 and not state["stopped"]:
        job.set(None, "ขั้นที่ 2: fine-tune ทั้งโมเดล")
        acc = run_phase(ef, 3e-4, True, "ทั้งโมเดล")
    float_acc = evaluate(model, val_loader)
    job.log(f"ความแม่นยำ (float32) บนชุด val: {float_acc * 100:.1f}%")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{out_dir}/model_float.pth")

    @torch.no_grad()
    def predict_all(fn, loader):
        ys, ps = [], []
        for x, y in loader:
            ps.append(fn(x).argmax(1).cpu())
            ys.append(y)
        return torch.cat(ys).numpy(), torch.cat(ps).numpy()

    from sklearn.metrics import classification_report

    model.eval()
    y_true, y_pred = predict_all(lambda x: model(x.to(device)), val_loader)
    job.log(classification_report(y_true, y_pred, labels=range(n_cls), target_names=classes, digits=3, zero_division=0))
    images.append((_confusion(y_true, y_pred, classes, "float32 (PC)", "Blues", shots / "cm_float.png"),
                   "ตารางสับสน float32: แถว = คำตอบจริง, คอลัมน์ = ที่โมเดลทาย"))

    # ---- quantize int8 (.espdl)
    # calibration = ภาพชุด train ไม่ augment; ESP32-S3 ใช้ per-tensor int8 (w8a8)
    # export_test_values=True: ฝัง input/output ตัวอย่าง -> firmware รัน self-test ตอนโหลดโมเดล
    job.set(0.8, "quantize เป็น int8 (.espdl)")
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor.torch import TorchExecutor

    calib_ds = Subset(ds_eval_full, rng.sample(train_idx, min(512, len(train_idx))))
    calib_loader = DataLoader(calib_ds, batch_size=32, shuffle=False, collate_fn=lambda b: torch.stack([s[0] for s in b]))
    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = "kl"
    setting.equalization = True
    setting.equalization_setting.iterations = 4
    setting.equalization_setting.value_threshold = 0.1
    setting.equalization_setting.opt_level = 2
    setting.equalization_setting.interested_layers = None
    if cfg["use_tqt"] and device == "cuda":
        setting.tqt_optimization = True
        tqt = setting.tqt_optimization_setting
        tqt.lr, tqt.steps, tqt.block_size = 1e-5, 500, 4
        tqt.is_scale_trainable, tqt.gamma, tqt.int_lambda = True, 0.0, 0.0
        tqt.collecting_device = "cuda"

    espdl_path = f"{out_dir}/model.espdl"
    quant_graph = espdl_quantize_torch(
        model=model, espdl_export_file=espdl_path, calib_dataloader=calib_loader,
        calib_steps=min(32, len(calib_loader)), input_shape=[1, 3, img_size, img_size], target=TARGET,
        quant_type="w8a8", collate_fn=lambda b: b.to(device), setting=setting, device=device,
        error_report=True, export_test_values=True, verbose=1)
    job.log("export แล้ว:", espdl_path, f"({os.path.getsize(espdl_path) / 1e6:.2f} MB)")

    job.set(0.95, "ทดสอบโมเดล int8 (ผลนี้ควรตรงกับบนบอร์ด)")
    executor = TorchExecutor(graph=quant_graph, device=device)
    q_true, q_pred = predict_all(lambda x: executor(x.to(device))[0], val_loader)
    int8_acc = float((q_true == q_pred).mean())
    images.append((_confusion(q_true, q_pred, classes, "int8 (ESP32-S3)", "Greens", shots / "cm_int8.png"),
                   "ตารางสับสน int8 — แบบเดียวกับที่บอร์ดจะทาย"))
    job.log(f"float32: {float_acc * 100:.1f}%   int8 (ESP): {int8_acc * 100:.1f}%")

    tips = []
    if float_acc - int8_acc > 0.05:
        tips.append(f"{WARN} int8 ตกเกิน 5%: ลองติ๊ก **ปรับ quantization ละเอียด (TQT)**, เพิ่มภาพ หรือเพิ่มขนาดภาพ")
    if float_acc < 0.8:
        tips.append(f"{TIP} ความแม่นต่ำ: เพิ่มภาพแต่ละคลาส (หลายมุม/ระยะ/แสง) หรือเพิ่มรอบ fine-tune")
    info = (f"task=classification\nclasses={classes}\nimg_size={img_size}\ntarget={TARGET}\n"
            f"float_acc={float_acc:.4f}\nint8_acc={int8_acc:.4f}\ntrain={len(train_ds)} val={len(val_ds)}\n")
    summary = (f"### จำแนกภาพ — {n_cls} คลาส, ภาพ {img_size}×{img_size}\n"
               f"| | ความแม่นยำบนชุด val |\n|---|---|\n| float32 (PC) | **{float_acc * 100:.1f}%** |\n"
               f"| int8 (บน ESP32-S3) | **{int8_acc * 100:.1f}%** |\n"
               + ("\n" + "\n\n".join(tips) if tips else ""))
    test = {"task": "cls", "model": model, "executor": executor, "eval_tf": eval_tf, "classes": classes, "device": device}
    return dict(kind="cls", classes=classes, info=info, summary=summary, images=images, test=test)


def predict(test, img):
    """ลองกับภาพ: คืน (int8 {คลาส: ความน่าจะเป็น}, ตารางเทียบ float/int8)"""
    import torch

    x = test["eval_tf"](img.convert("RGB")).unsqueeze(0).to(test["device"])
    with torch.no_grad():
        pf = torch.softmax(test["model"](x), 1)[0].cpu()
        pq = torch.softmax(test["executor"](x)[0], 1)[0].cpu()
    cls = test["classes"]
    rows = "\n".join(f"| {cls[i]} | {pf[i] * 100:.1f}% | {pq[i] * 100:.1f}% |" for i in pq.argsort(descending=True)[:5])
    return {c: float(pq[i]) for i, c in enumerate(cls)}, f"| คลาส | float32 | int8 (บอร์ด) |\n|---|---|---|\n{rows}"

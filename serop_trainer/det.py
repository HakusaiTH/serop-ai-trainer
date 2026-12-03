"""ตรวจจับวัตถุ: ESPDet-Pico (esp-detection ของ Espressif) -> ONNX -> quantize int8 (.espdl)

- ใช้ Train() ของ esp-detection (ultralytics + บล็อกที่ออกแบบให้รันเร็วบน ESP)
- ขนาดภาพไม่ใช่จัตุรัส -> เทรนแบบ rect=True ตามคู่มือของ esp-detection
- export ONNX เองแทน deploy/export.py (ตัวนั้นผูกกับไส้ในของ ultralytics รุ่นเก่า) แต่ผลเหมือนกัน:
  output 6 ตัว box0..2 / score0..2 (ชื่อที่ ESP-DL ESPDetPostProcessor ใช้), opset 13, onnxsim
- calibration ทำ letterbox ขอบเทา 114 แบบเดียวกับบนบอร์ด
"""
import os
import random
import sys
from pathlib import Path

from .common import SEED, TARGET, WORK, grid
from .icons import TIP, WARN
from .setup_env import ESPDET_DIR

DEFAULTS = dict(size="224x224", epochs=300, batch=32, patience=60, pretrained=True)
SIZES = ["160x160", "192x192", "224x224", "256x256", "192x256", "224x288"]
RUNS = WORK / "det_runs"


def _letterbox(path, H, W):
    import numpy as np
    import torch
    from PIL import Image

    im = Image.open(path).convert("RGB")
    s = min(W / im.width, H / im.height)
    nw, nh = round(im.width * s), round(im.height * s)
    canvas = Image.new("RGB", (W, H), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), ((W - nw) // 2, (H - nh) // 2))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)  # RGB 0..1 = ภาพ/255 บนบอร์ด


def train(job, ds, cfg, out_dir):
    import numpy as np
    import torch
    from PIL import Image

    cfg = {**DEFAULTS, **cfg}
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    H, W = map(int, str(cfg["size"]).lower().split("x"))
    classes = ds.classes
    shots = WORK / "results"
    images = []

    # โค้ดของ esp-detection import แบบอิงโฟลเดอร์ repo (cfg/, nn/, deploy/)
    os.chdir(ESPDET_DIR)
    if ESPDET_DIR not in sys.path:
        sys.path.insert(0, ESPDET_DIR)
    from nn.esp_tasks import custom_parse_model
    from nn.modules import ESPDetect
    from nn.modules.esp_conv import DSConv
    from train import Train

    # ultralytics 8.4 อ่าน head.cv2[i][0].conv.in_channels ตอนโหลดน้ำหนัก pretrained แต่ DSConv ของ ESPDet
    # มีแค่ depthwise/pointwise -> ให้ .conv ชี้ไปที่ conv ตัวแรก (depthwise: in_channels = ช่องเข้า)
    if not hasattr(DSConv, "conv"):
        DSConv.conv = property(lambda self: next(m for m in self.modules() if isinstance(m, torch.nn.Conv2d)))
    # ultralytics ตรวจ AMP โดยสร้างโมเดล yolo มาตรฐาน แต่ esp-detection แทน parse_model ทั้งระบบด้วยของตัวเอง
    # (สร้าง Detect ธรรมดาไม่ได้ -> TypeError) — GPU T4 ใช้ AMP (fp16) ได้อยู่แล้ว จึงข้ามการตรวจนี้
    import ultralytics.engine.trainer as ul_trainer

    ul_trainer.check_amp = lambda model: torch.cuda.is_available()

    pretrained = None
    if cfg["pretrained"]:
        found = sorted(Path(ESPDET_DIR).rglob("espdet_pico_224_224_*.pt"))
        pretrained = str(found[0]) if found else None
        job.log("เริ่มจากน้ำหนัก:", pretrained or "ไม่พบไฟล์ .pt ใน repo -> เริ่มจากศูนย์")

    # ความคืบหน้า + ปุ่มหยุด ผ่าน callback ของ ultralytics (เพิ่มในชุดเริ่มต้น เพราะ Train() สร้างโมเดลเอง)
    from ultralytics.utils.callbacks import base as cb

    def on_train_epoch_end(trainer):
        if job.stop_req and not trainer.stop:
            trainer.stop = True  # ultralytics ทำ validate + บันทึก best.pt ของ epoch นี้แล้วหยุด
            job.log("[หยุด] หยุดตามที่สั่ง — ใช้ผลที่ดีที่สุดจนถึงตอนนี้")

    def on_fit_epoch_end(trainer):
        ep = trainer.epoch + 1
        m = trainer.metrics or {}
        job.point(ep, "mAP50 %", m.get("metrics/mAP50(B)", 0) * 100)
        job.point(ep, "mAP50-95 %", m.get("metrics/mAP50-95(B)", 0) * 100)
        job.set(0.02 + 0.78 * ep / max(1, trainer.epochs), f"เทรน epoch {ep}/{trainer.epochs}")

    hooks = [("on_train_epoch_end", on_train_epoch_end), ("on_fit_epoch_end", on_fit_epoch_end)]
    for k, f in hooks:
        cb.default_callbacks[k].append(f)

    device = 0 if torch.cuda.is_available() else "cpu"
    kw = dict(epochs=int(cfg["epochs"]), batch=int(cfg["batch"]), device=device, workers=2,
              patience=int(cfg["patience"]), project=str(RUNS), name="espdet", exist_ok=True, seed=SEED, plots=True)
    if H != W:
        kw["rect"] = True
    # สร้างโมเดลจาก cfg/models/espdet_pico.yaml (หัวเป็น [nc] -> ได้จำนวนคลาสตาม data.yaml) แล้วเอาน้ำหนัก .pt ใส่ผ่าน pretrained=
    # ห้าม YOLO(ไฟล์ .pt) ตรง ๆ: yaml ที่ฝังใน .pt ตัวอย่างเขียนหัวเป็น 1 คลาสตายตัว
    # -> label คลาส 1 เกินขนาด -> "CUDA error: device-side assert triggered"
    if pretrained:
        kw["pretrained"] = pretrained
    job.set(0.02, "เทรน ESPDet-Pico")
    try:
        results = Train(None, str(ds.yaml), [H, W] if H != W else H, **kw)
    finally:
        for k, f in hooks:
            if f in cb.default_callbacks[k]:
                cb.default_callbacks[k].remove(f)

    run_dir = Path(getattr(results, "save_dir", RUNS / "espdet"))
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = RUNS / "espdet" / "weights" / "best.pt"
    job.log("best:", best_pt)
    for name, cap in (("results.png", "กราฟการเทรน (loss / mAP ต่อ epoch)"),
                      ("confusion_matrix_normalized.png", "ตารางสับสน (สัดส่วน)"),
                      ("BoxPR_curve.png", "Precision-Recall"), ("PR_curve.png", "Precision-Recall")):
        if (run_dir / name).exists():
            images.append((str(run_dir / name), cap))

    # ---- วัดผล float32 บนชุด val
    job.set(0.82, "วัดผลบนชุด val")
    from ultralytics import YOLO

    val_model = YOLO(str(best_pt))
    metrics = val_model.val(data=str(ds.yaml), imgsz=max(H, W), batch=8, device=device, plots=False, verbose=False)
    map50, map5095 = float(metrics.box.map50), float(metrics.box.map)
    per_cls = []
    for j, ci in enumerate(metrics.box.ap_class_index):  # เฉพาะคลาสที่มีในชุด val
        per_cls.append(f"| {classes[int(ci)]} | {metrics.box.ap50[j] * 100:.1f}% |")
    job.log(f"float32  mAP50 = {map50 * 100:.1f}%   mAP50-95 = {map5095 * 100:.1f}%")

    val_imgs = sorted((ds.det_dir / "images" / "val").iterdir())[:8]
    preds = val_model.predict([str(p) for p in val_imgs], imgsz=max(H, W), conf=0.35, verbose=False)
    images.insert(0, (grid([Image.fromarray(r.plot()[..., ::-1]) for r in preds], 4, shots / "det_val.jpg", cell=300),
                      "ผลบนภาพชุด val (คะแนน ≥ 35%)"))

    # ---- export ONNX
    job.set(0.86, "export ONNX")
    import onnx
    import onnxsim
    from copy import deepcopy

    try:
        from ultralytics.nn.modules import Attention
    except ImportError:
        from ultralytics.nn.modules.block import Attention
    import ultralytics.nn.tasks as tasks

    tasks.parse_model = custom_parse_model
    try:
        from deploy.export import ESP_Attention  # forward ของ Attention ที่ export ได้
    except Exception as e:  # noqa: BLE001
        ESP_Attention = None
        job.log("ไม่ใช้ ESP_Attention:", e)

    net = deepcopy(YOLO(str(best_pt)).model).float().cpu().eval()
    for p in net.parameters():
        p.requires_grad = False
    net = net.fuse()  # รวม BatchNorm เข้า Conv แบบเดียวกับ exporter ของ ultralytics
    for m in net.modules():
        if ESP_Attention is not None and isinstance(m, Attention):
            m.forward = ESP_Attention.forward.__get__(m)
        if isinstance(m, ESPDetect):
            m.export, m.format, m.dynamic = True, "onnx", False
            m.forward = ESPDetect.export_onnx_forward.__get__(m)
    dummy = torch.zeros(1, 3, H, W)
    with torch.no_grad():
        outs = net(dummy)
    assert len(outs) == 6, "หัว ESPDetect ต้องให้ 6 output (box/score x 3 ชั้น)"
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = f"{out_dir}/espdet.onnx"
    names = ["box0", "score0", "box1", "score1", "box2", "score2"]
    export_kw = dict(opset_version=13, do_constant_folding=True, input_names=["images"], output_names=names)
    try:
        torch.onnx.export(net, dummy, onnx_path, dynamo=False, **export_kw)  # torch รุ่นใหม่ default เป็น dynamo
    except TypeError:
        torch.onnx.export(net, dummy, onnx_path, **export_kw)
    m_onnx, ok = onnxsim.simplify(onnx.load(onnx_path))
    assert ok, "onnxsim ตรวจโมเดลไม่ผ่าน"
    onnx.save(onnx.shape_inference.infer_shapes(m_onnx), onnx_path)
    job.log("ONNX:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m_onnx.graph.output])

    # ---- quantize int8 (.espdl) — ตั้งค่าเดียวกับ deploy/quantize.py ของ esp-detection
    job.set(0.9, "quantize เป็น int8 (.espdl)")
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor.torch import TorchExecutor
    from torch.utils.data import DataLoader

    calib_files = sorted((ds.det_dir / "images" / "train").iterdir())
    calib_files = random.Random(SEED).sample(calib_files, min(512, len(calib_files)))
    calib = torch.stack([_letterbox(p, H, W) for p in calib_files])
    calib_loader = DataLoader(calib, batch_size=32, shuffle=False)
    setting = QuantizationSettingFactory.espdl_setting()
    setting.equalization = True
    setting.equalization_setting.iterations = 4
    setting.equalization_setting.value_threshold = 0.4
    setting.equalization_setting.opt_level = 2
    setting.equalization_setting.interested_layers = None
    espdl_path = f"{out_dir}/model.espdl"
    quant_graph = espdl_quantize_onnx(
        onnx_import_file=onnx_path, espdl_export_file=espdl_path, calib_dataloader=calib_loader,
        calib_steps=min(32, len(calib_loader)), input_shape=[1, 3, H, W], target=TARGET, num_of_bits=8,
        collate_fn=lambda b: b.to("cpu"), setting=setting, device="cpu", error_report=True,
        skip_export=False, export_test_values=True, verbose=1)
    job.log("export แล้ว:", espdl_path, f"({os.path.getsize(espdl_path) / 1e6:.2f} MB)")

    # เทียบ output ของ int8 กับ float บนภาพ val: ยิ่งใกล้ 1 ยิ่งดี (< 0.95 = quantize เสียความแม่นเยอะ)
    job.set(0.97, "เทียบ int8 กับ float")
    executor = TorchExecutor(graph=quant_graph, device="cpu")
    x = torch.stack([_letterbox(p, H, W) for p in sorted((ds.det_dir / "images" / "val").iterdir())[:16]])
    with torch.no_grad():
        f_out, q_out = net(x), executor(x)
    cos_rows, worst = [], 1.0
    for n, a, b in zip(names, f_out, q_out):
        cos = torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()
        worst = min(worst, cos)
        cos_rows.append(f"{n} {cos:.3f}")
    job.log("cosine(float, int8):", ", ".join(cos_rows))

    tips = []
    if worst < 0.95:
        tips.append(f"{WARN} int8 ต่างจาก float มาก (cosine < 0.95): ผลบนบอร์ดอาจแย่กว่าบน PC — ลองเพิ่มภาพหลากหลายขึ้น")
    if map50 < 0.5:
        tips.append(f"{TIP} mAP50 ต่ำ: เพิ่มภาพ/กรอบ, ตรวจกรอบให้แนบวัตถุ, เปิด 'เริ่มจากน้ำหนักของ Espressif', หรือเพิ่ม epoch")
    info = (f"task=detection\nclasses={classes}\ninput={H}x{W}\ntarget={TARGET}\n"
            f"map50={map50:.4f}\nmap50_95={map5095:.4f}\npretrained={pretrained}\n")
    summary = (f"### ตรวจจับวัตถุ — {len(classes)} คลาส, ภาพ {H}×{W}\n"
               f"**mAP50 = {map50 * 100:.1f}%** · mAP50-95 = {map5095 * 100:.1f}% (float32 บนชุด val)\n\n"
               f"| คลาส | AP50 |\n|---|---|\n" + "\n".join(per_cls)
               + f"\n\nint8 เทียบ float (cosine, ใกล้ 1 = ดี): {', '.join(cos_rows)}"
               + ("\n\n" + "\n\n".join(tips) if tips else ""))
    test = {"task": "det", "model": val_model, "size": max(H, W)}
    return dict(kind="det", classes=classes, info=info, summary=summary, images=images, test=test)


def predict(test, img, conf=0.35):
    from PIL import Image

    r = test["model"].predict(img.convert("RGB"), imgsz=test["size"], conf=conf, verbose=False)[0]
    found = [f"{r.names[int(c)]} {s * 100:.0f}%" for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return Image.fromarray(r.plot()[..., ::-1]), ("เจอ: " + ", ".join(found)) if found else "ไม่เจอวัตถุ"

"""เตรียม dataset จาก zip ของ SEROP AI Studio

- classification: zip ที่ข้างในเป็นโฟลเดอร์ละคลาส (dataset/<คลาส>/*.png) — ส่งออก → Classification
- detection: zip แบบ YOLO (images/, labels/, classes.txt) — ส่งออก → Detection
หลาย zip รวมกันได้: คลาสชื่อเดียวกันรวมเป็นคลาสเดียว
"""
import glob
import random
import shutil
import tarfile
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .common import SEED, WORK, grid, pil_font
from .icons import OK, TIP, WARN

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BACKGROUND = {"empty", "none", "background", "nothing", "bg"}
DEMO_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


@dataclass
class Dataset:
    task: str  # "cls" | "det"
    classes: list
    root: Path = None  # cls: โฟลเดอร์ที่มีโฟลเดอร์คลาส
    yaml: Path = None  # det: data.yaml
    det_dir: Path = None
    summary: str = ""
    previews: list = field(default_factory=list)  # [(path, caption)]
    demo: bool = False


def collect_zips(uploaded, drive_glob):
    zips = [Path(p) for p in (uploaded or [])]
    if drive_glob:
        found = sorted(glob.glob(drive_glob))
        if not found:
            raise FileNotFoundError(f"ไม่พบไฟล์ {drive_glob} (เปิด Google Drive ใน cell แล้วหรือยัง?)")
        zips += [Path(p) for p in found]
    return [z for z in zips if z.suffix.lower() == ".zip"]


def prepare(task, zips, demo=False, log=print):
    if task == "det" and demo:
        raise ValueError("ตรวจจับวัตถุไม่มีชุดตัวอย่าง: ส่งออก yolo.zip จาก SEROP AI Studio (ส่งออก → Detection) แล้วอัปโหลด")
    if not zips and not demo:
        raise ValueError("ยังไม่ได้เลือก zip")
    return prepare_cls(zips, demo, log) if task == "cls" else prepare_det(zips, log)


# ---------------------------------------------------------------- classification

def _find_root(base: Path) -> Path:
    # หาโฟลเดอร์แรกที่มีโฟลเดอร์ย่อย >= 2 อันซึ่งมีรูปอยู่ข้างใน (รองรับ zip ที่ซ้อนโฟลเดอร์)
    for d in sorted([base] + [p for p in base.rglob("*") if p.is_dir()], key=lambda p: len(p.parts)):
        if d.name.startswith((".", "__MACOSX")):
            continue
        subs = [s for s in d.iterdir() if s.is_dir() and not s.name.startswith((".", "__"))
                and any(f.suffix.lower() in IMG_EXT for f in s.iterdir())]
        if len(subs) >= 2:
            return d
    raise RuntimeError("ไม่พบโฟลเดอร์คลาส: zip ต้องมีโฟลเดอร์ย่อยอย่างน้อย 2 คลาส แต่ละโฟลเดอร์มีรูป "
                       "(ถ้าเป็น yolo.zip ให้เลือกงาน 'ตรวจจับวัตถุ')")


def prepare_cls(zips, demo, log):
    from PIL import Image

    data_dir = WORK / "cls_data"
    shutil.rmtree(data_dir, ignore_errors=True)
    data_dir.mkdir(parents=True)
    if demo:
        log("ดาวน์โหลดชุดดอกไม้ตัวอย่าง ...")
        urllib.request.urlretrieve(DEMO_URL, WORK / "flowers.tgz")
        tarfile.open(WORK / "flowers.tgz").extractall(data_dir)
    for z in zips:
        log("แตก", z.name)
        zipfile.ZipFile(z).extractall(data_dir)
    root = _find_root(data_dir)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "__")))

    rows, previews, warn = [], [], []
    for c in classes:
        files = sorted(f for f in (root / c).iterdir() if f.suffix.lower() in IMG_EXT)
        rows.append(f"| {c} | {len(files)} |")
        if len(files) < 30:
            warn.append(f"{WARN} **{c}** มีแค่ {len(files)} ภาพ — ควรมี 80–200 ภาพ หลายมุม หลายระยะ หลายแสง")
        pick = random.Random(SEED).sample(files, min(6, len(files)))
        previews.append((grid([Image.open(f).convert("RGB") for f in pick], 3, WORK / "preview" / f"cls_{len(previews)}.jpg",
                              cell=160), f"{c} ({len(files)} ภาพ)"))
    if not demo and not any(c.lower() in BACKGROUND for c in classes):
        warn.append(f"{WARN} ไม่มีคลาส **empty** (ไม่มีวัตถุ): ตอนส่องฉากว่าง โมเดลจะเดาเป็นคลาสใดคลาสหนึ่งเสมอ — "
                    "แนะนำเก็บคลาส `empty` 100–200 ภาพ (ฉากว่าง พื้นหลังต่าง ๆ ของอื่นที่ไม่ใช่เป้าหมาย) แล้วอัปโหลด zip นั้นเพิ่ม")
    summary = (f"### {OK} จำแนกภาพ — {len(classes)} คลาส\n| คลาส | ภาพ |\n|---|---|\n" + "\n".join(rows)
               + ("\n\n" + "\n\n".join(warn) if warn else ""))
    log(f"{len(classes)} คลาส: {classes}")
    return Dataset("cls", classes, root=root, summary=summary, previews=previews, demo=demo)


# ---------------------------------------------------------------- detection

def _zip_classes(root: Path):
    import yaml

    t = next(root.rglob("classes.txt"), None)
    if t:
        return [l.strip() for l in t.read_text(encoding="utf-8").splitlines() if l.strip()]
    y = next(root.rglob("data.yaml"), None)
    if y:
        names = yaml.safe_load(y.read_text(encoding="utf-8")).get("names", [])
        return list(names.values()) if isinstance(names, dict) else list(names)
    raise RuntimeError("ไม่พบ classes.txt / data.yaml ใน zip — ใช้ yolo.zip จากหน้า ส่งออก → Detection "
                       "(ถ้าเป็น dataset.zip แบบโฟลเดอร์คลาส ให้เลือกงาน 'จำแนกภาพ')")


COLORS = [(74, 222, 128), (250, 204, 21), (96, 165, 250), (248, 113, 113), (192, 132, 252), (45, 212, 191),
          (251, 146, 60), (244, 114, 182)]


def draw_boxes(img_path, label_path, classes):
    from PIL import Image, ImageDraw

    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    W, H = im.size
    font = pil_font(max(11, W // 28))
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c, cx, cy, w, h = int(float(v[0])), *(float(x) for x in v[1:5])
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            col = COLORS[c % len(COLORS)]
            d.rectangle([x1, y1, x2, y2], outline=col, width=2)
            name = classes[c] if c < len(classes) else str(c)
            tb = d.textbbox((x1, y1), name, font=font)
            d.rectangle([x1, y1 - (tb[3] - tb[1]) - 4, x1 + tb[2] - tb[0] + 6, y1], fill=col)
            d.text((x1 + 3, y1 - (tb[3] - tb[1]) - 3), name, fill=(0, 0, 0), font=font)
    return im


def prepare_det(zips, log):
    import yaml

    det_dir = WORK / "det_data"
    shutil.rmtree(det_dir, ignore_errors=True)
    for s in ("train", "val"):
        (det_dir / "images" / s).mkdir(parents=True)
        (det_dir / "labels" / s).mkdir(parents=True)

    classes = []
    for zi, z in enumerate(zips):
        log("แตก", z.name)
        tmp = WORK / f"unzip_{zi}"
        shutil.rmtree(tmp, ignore_errors=True)
        zipfile.ZipFile(z).extractall(tmp)
        names = _zip_classes(tmp)
        for c in names:
            if c not in classes:
                classes.append(c)
        remap = {i: classes.index(c) for i, c in enumerate(names)}
        for img in tmp.rglob("*"):
            if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
                continue
            parts = list(img.relative_to(tmp).parts)
            split = "val" if "val" in parts or "valid" in parts else "train"
            lab = tmp.joinpath(*[("labels" if p == "images" else p) for p in parts]).with_suffix(".txt")
            lines = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    v = line.split()
                    if len(v) >= 5:
                        lines.append(" ".join([str(remap.get(int(float(v[0])), int(float(v[0]))))] + v[1:5]))
            stem = f"z{zi}_{img.stem}"
            shutil.copy(img, det_dir / "images" / split / (stem + img.suffix.lower()))
            (det_dir / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        shutil.rmtree(tmp, ignore_errors=True)

    # ต้องมีชุด val: ถ้า zip ไม่ได้แบ่งไว้ ย้าย 20% จาก train
    if not any((det_dir / "images" / "val").iterdir()):
        tr = sorted((det_dir / "images" / "train").iterdir())
        random.Random(SEED).shuffle(tr)
        for img in tr[: max(1, len(tr) // 5)]:
            shutil.move(img, det_dir / "images" / "val" / img.name)
            shutil.move(det_dir / "labels" / "train" / (img.stem + ".txt"), det_dir / "labels" / "val" / (img.stem + ".txt"))

    if not classes:
        raise RuntimeError("zip ไม่มีคลาส")
    data_yaml = det_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(det_dir), "train": "images/train", "val": "images/val",
                                         "names": {i: c for i, c in enumerate(classes)}}, allow_unicode=True))

    cnt, empty = Counter(), 0
    for s in ("train", "val"):
        for f in (det_dir / "labels" / s).glob("*.txt"):
            ids = [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]
            cnt.update(ids)
            empty += not ids
    n_train = len(list((det_dir / "images" / "train").iterdir()))
    n_val = len(list((det_dir / "images" / "val").iterdir()))
    warn = []
    if n_train < 60:
        warn.append(f"{WARN} ภาพน้อย: ควรมี 100+ ภาพ หลายมุม หลายระยะ หลายแสง (เปิด 'เริ่มจากน้ำหนักของ Espressif' ไว้)")
    if empty == 0:
        warn.append(f"{TIP} ใส่ภาพที่ไม่มีวัตถุ (ฉากว่าง) ไว้บ้าง ช่วยลดการเจอผิด — ส่งออกแบบติ๊ก 'ใส่ภาพที่ไม่มีกรอบด้วย'")
    rows = "\n".join(f"| {c} | {cnt[i]} |" for i, c in enumerate(classes))
    summary = (f"### {OK} ตรวจจับวัตถุ — {len(classes)} คลาส\nภาพ train **{n_train}** · val **{n_val}** · "
               f"ภาพไม่มีกรอบ (พื้นหลัง) **{empty}**\n\n| คลาส | กรอบ |\n|---|---|\n{rows}"
               + ("\n\n" + "\n\n".join(warn) if warn else ""))
    sample = random.Random(SEED).sample(sorted((det_dir / "images" / "train").iterdir()), min(12, n_train))
    previews = []
    for i, img in enumerate(sample):
        p = WORK / "preview" / f"det_{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        draw_boxes(img, det_dir / "labels" / "train" / (img.stem + ".txt"), classes).save(p)
        previews.append((str(p), img.name))
    log(f"{len(classes)} คลาส: {classes} | train {n_train} val {n_val}")
    return Dataset("det", classes, yaml=data_yaml, det_dir=det_dir, summary=summary, previews=previews)

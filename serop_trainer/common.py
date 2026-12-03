"""งานเบื้องหลัง (เทรน) + log + ภาพ ที่หน้าต่าง GUI อ่านไปแสดง"""
import contextlib
import logging
import os
import re
import threading
import time
import traceback
from pathlib import Path

WORK = Path("/content/serop_work")  # ไฟล์ชั่วคราวทั้งหมด (dataset ที่แตกแล้ว, ภาพผล)
SEED = 42
TARGET = "esp32s3"


class Job:
    """งานยาว 1 งานที่รันใน thread แยก — GUI ถามสถานะทุก 1 วินาที (ปิดหน้าเว็บแล้วเปิดใหม่ งานก็ยังเดินต่อ)"""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.reset("")
        self.status = "idle"

    def reset(self, name):
        self.name = name
        self.lines = []
        self.cur = ""
        self.status = "running"
        self.progress = 0.0
        self.stage = ""
        self.stop_req = False
        self.error = ""
        self.result = None
        self.history = []  # (epoch, ชุด, ค่า)
        self.t0 = time.time()
        self.t1 = None  # เวลาที่งานจบ (หยุดนับเวลา)
        self.version = getattr(self, "version", 0) + 1

    @property
    def running(self):
        return self.status == "running"

    # ---- log (รองรับ \r ของ progress bar: บรรทัดสุดท้ายถูกเขียนทับ)
    def write(self, s):
        with self.lock:
            for part in re.split(r"(\r|\n)", s):
                if part == "\n":
                    self.lines.append(self.cur)
                    self.cur = ""
                elif part == "\r":
                    self.cur = ""
                elif part:
                    self.cur += part
            if len(self.lines) > 3000:
                del self.lines[:1000]

    def log(self, *a):
        with self.lock:
            if self.cur:  # บรรทัด progress bar ค้างอยู่: ขึ้นบรรทัดใหม่ก่อน
                self.lines.append(self.cur)
                self.cur = ""
        self.write(" ".join(str(x) for x in a) + "\n")

    def text(self, n=400):
        with self.lock:
            return "\n".join(self.lines[-n:] + ([self.cur] if self.cur else []))

    def set(self, progress=None, stage=None):
        if progress is not None:
            self.progress = max(0.0, min(1.0, progress))
        if stage is not None:
            self.stage = stage
            self.log(f"── {stage}")

    def point(self, epoch, series, value):
        with self.lock:
            self.history.append((epoch, series, float(value)))

    # ---- รัน
    def start(self, name, fn):
        if self.running:
            raise RuntimeError("มีงานกำลังรันอยู่")
        self.reset(name)

        def target():
            stream = _Stream(self)
            # log ของ ultralytics ส่งเข้า stream ของเรา (ไม่ให้ท่วม output ของ cell)
            ul = logging.getLogger("ultralytics")
            old = ul.handlers[:]
            h = logging.StreamHandler(stream)
            h.setFormatter(logging.Formatter("%(message)s"))
            ul.handlers = [h]
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    self.result = fn(self)
                self.progress = 1.0
                self.status = "done"
                self.log(f"✅ เสร็จ ({elapsed(self.t0)})")
            except Exception as e:  # noqa: BLE001 — แสดงทุกข้อผิดพลาดในหน้าต่าง
                self.error = f"{type(e).__name__}: {e}"
                self.write(traceback.format_exc())
                self.status = "error"
            finally:
                ul.handlers = old
                self.t1 = time.time()
                self.version += 1

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()


class _Stream:
    def __init__(self, job):
        self.job = job
        self.encoding = "utf-8"

    def write(self, s):
        self.job.write(s)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


def elapsed(t0, t1=None):
    s = int((t1 or time.time()) - t0)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


# ---------------------------------------------------------------- ภาพ (ไม่ใช้ pyplot: ปลอดภัยเมื่อวาดจาก thread)

_THAI = None


def thai_font_path():
    """ฟอนต์ไทย (ติดตั้ง fonts-thai-tlwg ตอน setup) — ชื่อคลาสภาษาไทยในกราฟ/ภาพจะได้ไม่เป็นสี่เหลี่ยม"""
    global _THAI
    if _THAI is None:
        _THAI = ""
        for p in ("/usr/share/fonts/truetype/tlwg/Loma.ttf", "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
                  "C:/Windows/Fonts/tahoma.ttf"):
            if os.path.exists(p):
                _THAI = p
                break
    return _THAI


def figure(w=6, h=5):
    import matplotlib
    from matplotlib import font_manager
    from matplotlib.figure import Figure

    f = thai_font_path()
    if f:
        font_manager.fontManager.addfont(f)
        name = font_manager.FontProperties(fname=f).get_name()
        matplotlib.rcParams["font.family"] = ["DejaVu Sans", name]  # ตัวที่ DejaVu ไม่มี (ไทย) ใช้ฟอนต์ไทย
    return Figure(figsize=(w, h), dpi=110)


def save_fig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    return str(path)


def pil_font(size):
    from PIL import ImageFont

    f = thai_font_path()
    try:
        return ImageFont.truetype(f, size) if f else ImageFont.load_default()
    except OSError:
        return ImageFont.load_default()


def grid(images, cols, path, cell=220):
    """รวมภาพ PIL หลายภาพเป็นตาราง"""
    from PIL import Image

    rows = max(1, (len(images) + cols - 1) // cols)
    out = Image.new("RGB", (cols * cell, rows * cell), (24, 24, 24))
    for i, im in enumerate(images):
        im = im.copy()
        im.thumbnail((cell - 6, cell - 6))
        out.paste(im, ((i % cols) * cell + (cell - im.width) // 2, (i // cols) * cell + (cell - im.height) // 2))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    return str(path)

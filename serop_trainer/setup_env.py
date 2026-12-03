"""ติดตั้งทุกอย่างที่ต้องใช้ใน Colab (ครั้งแรก ~3-5 นาที; รัน cell ซ้ำใน session เดิมจะข้ามส่วนที่ติดตั้งแล้ว)

- ESP-PPQ: แปลงโมเดลเป็น int8 ของ ESP — ประกาศว่ารองรับ Python <= 3.12 แต่ใช้กับ Python ใหม่ได้
- esp-detection (ESPDet-Pico) + ultralytics + onnx/onnxsim: สำหรับตรวจจับวัตถุ
  ไม่ใช้ requirements.txt ของ esp-detection เพราะล็อก torch/numpy รุ่นเก่าที่ไม่มีบน Python ของ Colab
- gradio: หน้าต่าง GUI
"""
import importlib
import os
import subprocess
import sys
import time

ESPDET_DIR = "/content/esp-detection"
ESPDET_REF = "main"  # ถ้า repo เปลี่ยนแล้วพัง: ใส่ commit ที่ใช้ได้
# esp-detection (main) แก้ ESPDetect ให้ตรงกับ Detect(nc, reg_max, end2end, ch) ของ ultralytics 8.4 แล้ว
# -> ต้องใช้ 8.4 ขึ้นไป (8.3.x พัง: "Detect.__init__() got an unexpected keyword argument 'reg_max'")
ULTRALYTICS = "ultralytics>=8.4"
GRADIO = "gradio>=5.9,<6"
STAMP = "/content/.serop_trainer_v1"


def _pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise RuntimeError("pip install " + " ".join(args) + " ไม่สำเร็จ (ดูข้อความด้านบน)")


def _step(msg):
    print(f"  • {msg}", flush=True)


def install():
    py = sys.version_info
    t0 = time.time()
    print(f"⏳ ติดตั้ง (Python {py.major}.{py.minor}) ...", flush=True)
    if not os.path.exists(STAMP):
        _step("gradio (หน้าต่าง GUI)")
        _pip(GRADIO)
        _step("esp-ppq (แปลงโมเดลเป็น int8 ของ ESP)")
        _pip(*(["--ignore-requires-python"] if py >= (3, 13) else []), "esp-ppq")
        _step("esp-detection + ultralytics + onnx (ตรวจจับวัตถุ)")
        if not os.path.isdir(ESPDET_DIR):
            subprocess.run(["git", "clone", "-q", "https://github.com/espressif/esp-detection.git", ESPDET_DIR], check=True)
        subprocess.run(["git", "-C", ESPDET_DIR, "checkout", "-q", ESPDET_REF], check=True)
        _pip(ULTRALYTICS, "onnx", "onnxsim>=0.7", "onnxruntime")  # onnxsim 0.4.x ไม่มี wheel ของ Python 3.12
        _step("ฟอนต์ไทยสำหรับกราฟ")
        subprocess.run("apt-get -qq install -y fonts-thai-tlwg > /dev/null 2>&1", shell=True)
        open(STAMP, "w").write("ok")
    else:
        _step("ติดตั้งไว้แล้วใน session นี้ — ข้าม")

    from importlib.metadata import version as pkg_version

    ul_disk = pkg_version("ultralytics")
    ul_mem = getattr(sys.modules.get("ultralytics"), "__version__", None)
    if ul_mem and ul_mem != ul_disk:
        # session เดิมโหลด ultralytics รุ่นอื่นไว้แล้ว: ของเก่ายังค้างในหน่วยความจำ
        raise RuntimeError(f"ติดตั้ง ultralytics {ul_disk} แล้ว แต่ session ยังใช้ {ul_mem} อยู่\n"
                           "วิธีแก้: Runtime → Restart session แล้วรัน cell ใหม่")
    if ESPDET_DIR not in sys.path:
        sys.path.insert(0, ESPDET_DIR)

    importlib.invalidate_caches()
    try:
        import esp_ppq  # noqa: F401
        from esp_ppq.api import espdl_quantize_onnx, espdl_quantize_torch  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            f"import esp_ppq ไม่ได้: {e!r}\n"
            "วิธีแก้: Runtime → Change runtime type → Runtime version เลือกรุ่นที่ใช้ Python 3.12 "
            "แล้ว Runtime → Restart session และรัน cell ใหม่") from e

    import gradio
    import torch
    import torchvision

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    env = {
        "python": f"{py.major}.{py.minor}.{py.micro}",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "esp_ppq": getattr(esp_ppq, "__version__", "?"),
        "ultralytics": ul_disk,
        "gradio": gradio.__version__,
        "espdet": subprocess.run(["git", "-C", ESPDET_DIR, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
        "gpu": gpu,
    }
    print(f"✅ พร้อม ({time.time() - t0:.0f} วินาที) — torch {env['torch']} | esp-ppq {env['esp_ppq']} | "
          f"ultralytics {env['ultralytics']} | gradio {env['gradio']} | GPU: {gpu or 'ไม่มี ⚠️'}", flush=True)
    return env

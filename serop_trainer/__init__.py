"""SEROP AI Trainer — เทรนโมเดลสำหรับ SEROP ESP-AI (ESP32-S3 CAM) ใน Google Colab ผ่านหน้าต่าง GUI

ใช้ใน Colab (cell เดียว):
    from serop_trainer import launch
    launch()
"""
__version__ = "1.0.0"


def launch(share=False, mount_drive=False, height=1100):
    """ติดตั้งทุกอย่าง -> เปิดหน้าต่าง GUI ใต้ cell

    share=True      ได้ลิงก์สาธารณะ *.gradio.live (เปิดจากเครื่อง/มือถืออื่นได้ — ใครมีลิงก์ก็ใช้ได้ 1 สัปดาห์)
    mount_drive=True เปิด Google Drive (อ่าน zip จาก Drive + เก็บสำเนาโมเดลไว้ใน MyDrive/serop_models/)
    """
    from .setup_env import install

    env = install()
    if mount_drive:
        from google.colab import drive

        drive.mount("/content/drive")

    import gradio as gr

    from .ui import build

    gr.close_all()  # รัน cell ซ้ำ: ปิดหน้าต่างเก่าก่อน
    demo = build(env)
    demo.queue(default_concurrency_limit=4).launch(
        share=share, inline=True, height=height, quiet=True, show_error=True, allowed_paths=["/content"],
        max_file_size="4gb")
    if not share:
        try:
            from google.colab import output

            print("👇 หน้าต่างเล็กไป? กดลิงก์นี้เปิดเต็มแท็บ (ใช้ได้เฉพาะบัญชีนี้)")
            output.serve_kernel_port_as_window(demo.server_port, anchor_text="เปิด SEROP AI Trainer ในแท็บใหม่")
        except Exception:  # noqa: BLE001 — ไม่ได้อยู่ใน Colab
            pass
    return demo

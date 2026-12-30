# -*- coding: utf-8 -*-
"""
web_server.py — Mở website báo cáo trên localhost (đa luồng).
"""

import http.server
import os
import socketserver

PORT = 8000
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsp_output")
REPORT_FILE = "dsp_visual_report.html"


class ReportHandler(http.server.SimpleHTTPRequestHandler):
    """Phục vụ các file tĩnh (HTML + WAV) nằm trong dsp_output/."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    report_full = os.path.join(WEB_DIR, REPORT_FILE)
    if not os.path.exists(report_full):
        print("[Lỗi] Chưa thấy dsp_output/dsp_visual_report.html.")
        print("Hãy chạy 'python run_report.py' trước.")
        return

    url = f"http://127.0.0.1:{PORT}/{REPORT_FILE}"
    with ThreadingHTTPServer(("127.0.0.1", PORT), ReportHandler) as httpd:
        print("=" * 60)
        print("  WEBSITE ĐÃ SẴN SÀNG!")
        print(f"  Mở địa chỉ này trên trình duyệt:\n\n  {url}\n")
        print("  (Giữ Terminal mở khi trình chiếu. Nhấn Ctrl + C để tắt)")
        print("=" * 60)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nĐã tắt server.")


if __name__ == "__main__":
    main()

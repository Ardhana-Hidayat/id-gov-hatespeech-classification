"""Render laporan Markdown menjadi PDF memakai Chrome/Edge headless.

Contoh:
    python src/build_report_pdf.py
    python src/build_report_pdf.py --input EAS_Laporan_Proyek_ML_LMOP.md --output EAS_Laporan_Proyek_ML_LMOP.pdf
"""

import argparse
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.45;
  color: #1f2328;
}
h1, h2, h3, h4 { color: #0b3d6e; line-height: 1.25; }
h1 { font-size: 22pt; border-bottom: 2px solid #0b3d6e; padding-bottom: 6px; }
h2 { font-size: 16pt; margin-top: 22px; border-bottom: 1px solid #c9d6e2; padding-bottom: 3px; }
h3 { font-size: 13pt; margin-top: 18px; }
p, li { text-align: justify; }
table { width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 8.8pt; }
th, td { border: 1px solid #b8c4cf; padding: 4px 6px; vertical-align: top; }
th { background: #eaf1f7; text-align: left; }
tr { page-break-inside: avoid; }
img { max-width: 100%; height: auto; display: block; margin: 10px auto; page-break-inside: avoid; }
blockquote {
  border-left: 4px solid #0b3d6e;
  background: #f4f8fb;
  margin: 12px 0;
  padding: 8px 12px;
}
code { background: #f2f4f6; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }
pre { background: #f2f4f6; padding: 10px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 1px solid #d0d7de; margin: 18px 0; }
a { color: #0b5cad; text-decoration: none; }
"""


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for name in ("chrome", "msedge", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError("Chrome/Edge tidak ditemukan. Pasang Chrome atau Edge.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "EAS_Laporan_Proyek_ML_LMOP.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "EAS_Laporan_Proyek_ML_LMOP.pdf",
    )
    args = parser.parse_args()

    source = args.input.resolve()
    output = args.output.resolve()
    body = markdown.markdown(
        source.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
    )
    title = html.escape(source.stem)
    document = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>{title}</title>
<base href="{source.parent.as_uri()}/">
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""

    with tempfile.TemporaryDirectory(prefix="report-pdf-") as temp_dir:
        html_path = Path(temp_dir) / "report.html"
        html_path.write_text(document, encoding="utf-8")
        browser = find_browser()
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--print-to-pdf={output}",
            "--print-to-pdf-no-header",
            html_path.as_uri(),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(
                f"Gagal membuat PDF (exit {result.returncode}).\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

    if not output.exists() or output.stat().st_size == 0:
        raise SystemExit(f"PDF tidak terbentuk: {output}")
    print(f"PDF tersimpan: {output} ({output.stat().st_size / 1024**2:.2f} MB)")


if __name__ == "__main__":
    main()

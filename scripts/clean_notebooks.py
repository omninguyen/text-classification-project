"""Dọn notebook trước khi commit: bỏ metadata thời gian chạy, giữ nguyên output.

Cũng bỏ các dòng cảnh báo phụ thuộc môi trường chạy (xem ``ENV_NOISE``), ví dụ cảnh báo của HuggingFace Hub
khi máy không đặt ``HF_TOKEN``, và các thanh tiến trình dạng widget (không hiển thị được khi mở lại notebook).
Các cảnh báo khác được giữ nguyên.

    python scripts/clean_notebooks.py notebooks/*.ipynb            # giữ output
    python scripts/clean_notebooks.py --clear-outputs notebooks/*.ipynb
"""

import argparse

import nbformat

ENV_NOISE = ("Warning: You are sending unauthenticated requests to the HF Hub",)
WIDGET_MIME = "application/vnd.jupyter.widget-view+json"


def _strip_env_noise(outputs: list) -> list:
    kept = []
    for out in outputs:
        if WIDGET_MIME in out.get("data", {}):  # thanh tiến trình tqdm
            continue
        if out.get("output_type") == "stream" and out.get("name") == "stderr":
            lines = [ln for ln in out["text"].splitlines(keepends=True)
                     if ln.strip() and not ln.startswith(ENV_NOISE)]
            if not lines:
                continue
            out["text"] = "".join(lines)
        kept.append(out)
    return kept


def clean(path: str, clear_outputs: bool) -> None:
    nb = nbformat.read(path, as_version=4)
    nb.metadata.pop("widgets", None)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, cell in enumerate(nb.cells):
        cell.metadata = {}
        cell.id = f"cell-{i:02d}"
        if cell.cell_type != "code":
            continue
        if clear_outputs:
            cell.outputs = []
            cell.execution_count = None
        else:
            cell.outputs = _strip_env_noise(cell.outputs)
    nbformat.write(nb, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+")
    parser.add_argument("--clear-outputs", action="store_true")
    args = parser.parse_args()
    for nb_path in args.notebooks:
        clean(nb_path, args.clear_outputs)
        print("cleaned", nb_path)

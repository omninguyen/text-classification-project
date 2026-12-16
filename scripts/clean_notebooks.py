"""Dọn notebook trước khi commit: bỏ metadata thời gian chạy, giữ nguyên output.

    python scripts/clean_notebooks.py notebooks/*.ipynb            # giữ output
    python scripts/clean_notebooks.py --clear-outputs notebooks/*.ipynb
"""

import argparse

import nbformat


def clean(path: str, clear_outputs: bool) -> None:
    nb = nbformat.read(path, as_version=4)
    nb.metadata.pop("widgets", None)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, cell in enumerate(nb.cells):
        cell.metadata = {}
        cell.id = f"cell-{i:02d}"
        if cell.cell_type == "code" and clear_outputs:
            cell.outputs = []
            cell.execution_count = None
    nbformat.write(nb, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+")
    parser.add_argument("--clear-outputs", action="store_true")
    args = parser.parse_args()
    for nb_path in args.notebooks:
        clean(nb_path, args.clear_outputs)
        print("cleaned", nb_path)

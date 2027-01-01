"""Shared validation of tabular source assets."""
import csv
from pathlib import Path


def csv_rows(path: Path, header: list[str], optional: tuple[str, ...] = ()):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        if next(reader, None) != header:
            raise ValueError(f"{path}: 列名应为 {','.join(header)}")
        for row in reader:
            if not row:
                continue
            where = f"{path}:{reader.line_num}"
            row = [value.strip() for value in row]
            if len(row) != len(header) or any(not value and key not in optional for key, value in zip(header, row)):
                raise ValueError(f"{where}: 字段缺失或列数不符")
            yield where, row


def catalog_rows(path: Path, header: list[str], optional: tuple[str, ...] = ()):
    seen = set()
    for where, row in csv_rows(path, header, optional):
        key = row[0].casefold()
        if key in seen:
            raise ValueError(f"{where}: {header[0]} 重复")
        seen.add(key)
        yield where, row
    if not seen:
        raise ValueError(f"{path}: 没有记录")

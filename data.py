"""Deterministic, synthetic sales facts. No production connectors."""
import csv
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sqlite3

DEMO_DATE = "2026-07-01"
SOURCE = "合成营业数据 sales_demo@v1"
METRIC_VERSION = "metrics@v1"


def month(text: str) -> str | None:
    relative = {"上个月": "2026-06", "上月": "2026-06", "这个月": "2026-07", "本月": "2026-07"}
    if text in relative:
        return relative[text]
    match = re.fullmatch(r"(\d{4})(?:-|年)(\d{1,2})月?", text)
    if match and 1 <= int(match[2]) <= 12:
        return f"{match[1]}-{int(match[2]):02d}"
    return None


def comparison_month(text: str, current: str) -> str | None:
    year, number = map(int, current.split("-"))
    if text in ("同比", "去年同期", "去年同月"):
        return f"{year - 1:04}-{number:02}"
    if text in ("环比", "上月", "上个月"):
        return f"{year - (number == 1):04}-{number - 1 or 12:02}"
    return month(text)


@dataclass(frozen=True)
class Product:
    name: str
    aliases: tuple[str, ...]
    launch_month: str


@dataclass(frozen=True)
class Sales:
    status: str
    period: str
    units: int = 0
    cents: int = 0
    by_region: tuple[tuple[str, int, int], ...] = ()
    stores: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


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


class DemoData:
    def __init__(self, data_dir: Path | None = None):
        root = data_dir if data_dir is not None else Path(__file__).resolve().with_name("data")
        self.db = sqlite3.connect(":memory:")
        self.periods: set[str] = set()
        try:
            self.products: dict[str, Product] = {}
            for where, (sku, name, aliases, launch) in catalog_rows(
                    root / "products.csv", ["sku", "name", "aliases", "launch_month"], ("aliases",)):
                if month(launch) != launch:
                    raise ValueError(f"{where}: 上市月份应为 YYYY-MM")
                self.products[sku] = Product(name, tuple(a.strip() for a in aliases.split("|") if a.strip()), launch)
            self.regions = tuple(region for _, (region,) in catalog_rows(root / "regions.csv", ["region"]))
            self.definitions = {term: definition for _, (term, definition) in
                                catalog_rows(root / "definitions.csv", ["term", "definition"])}
            self.db.executescript("""
                CREATE TABLE store(id TEXT PRIMARY KEY, region TEXT NOT NULL);
                CREATE TABLE sales(sku TEXT, period TEXT, store_id TEXT, listed INTEGER NOT NULL,
                                   units INTEGER NOT NULL, cents INTEGER NOT NULL,
                                   PRIMARY KEY(sku, period, store_id));
            """)
            stores = {}
            for where, (store, region) in catalog_rows(root / "stores.csv", ["store_id", "region"]):
                if region not in self.regions:
                    raise ValueError(f"{where}: 地区未登记在 regions.csv")
                stores[store] = region
            self.db.executemany("INSERT INTO store VALUES (?, ?)", stores.items())
            for file in sorted((root / "sales").glob("*.csv")):
                self._load_month(file, stores)
            self.db.commit()
        except (OSError, ValueError, csv.Error, sqlite3.Error):
            self.db.close()
            raise

    def _load_month(self, file: Path, stores: dict[str, str]) -> None:
        period = file.stem
        if month(period) != period or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", period):
            raise ValueError(f"{file}: 月度销售文件名应为 YYYY-MM.csv")
        for where, (sku, store, listed, raw_units, raw_cents) in csv_rows(
                file, ["sku", "store_id", "listed", "units", "cents"]):
            if (sku not in self.products or store not in stores or listed not in ("0", "1")
                    or period < self.products[sku].launch_month):
                raise ValueError(f"{where}: SKU、门店、铺货状态或上市月份无效")
            try:
                units, cents = int(raw_units), int(raw_cents)
            except ValueError as exc:
                raise ValueError(f"{where}: 销量和金额（分）必须是整数") from exc
            if listed == "0" and (units or cents):
                raise ValueError(f"{where}: 未铺货不能有销量或销售额")
            try:
                self.db.execute("INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?)",
                                (sku, period, store, int(listed), units, cents))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{where}: 同一个月的 SKU 和门店组合重复") from exc
        self.periods.add(period)

    def products_matching(self, text: str) -> list[str]:
        key = text.casefold()
        return [sku for sku, product in self.products.items()
                if any(key == label.casefold() for label in (sku, product.name, *product.aliases))]

    def sales(self, sku: str, period: str, region: str | None) -> Sales:
        if period < self.products[sku].launch_month:
            return Sales("not_launched", period)
        rows = self.db.execute("""
            SELECT s.id, s.region, a.listed, a.units, a.cents
              FROM store s LEFT JOIN sales a
                ON a.store_id=s.id AND a.sku=? AND a.period=?
             WHERE (? IS NULL OR s.region=?) ORDER BY s.id
        """, (sku, period, region, region)).fetchall()
        missing = tuple(store for store, _, listed, _, _ in rows if listed is None)
        if missing:
            return Sales("missing", period, missing=missing)
        active = [(store, area, units, cents) for store, area, listed, units, cents in rows if listed]
        if not active:
            return Sales("not_listed", period)
        return Sales("ok", period, sum(r[2] for r in active), sum(r[3] for r in active), tuple(
            (area, sum(r[2] for r in active if r[1] == area), sum(r[3] for r in active if r[1] == area))
            for area in sorted({r[1] for r in active})
        ), tuple(r[0] for r in active))


def amount(cents: int) -> str:
    return f"{Decimal(cents) / 100:,.2f}"


def delta(current: int, base: int, metric: str) -> str:
    diff = current - base
    if not base:
        rate = "基期为 0，不计算百分比"
    else:
        p = (Decimal(diff) * 100 / base).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        rate = f"{p:+.2f}%" if p else "0.00%"
    direction = "增长" if diff > 0 else "下降" if diff < 0 else "持平"
    value = f"{abs(diff):,} 件" if metric == "净销量" else f"{amount(abs(diff))} 元"
    return f"{metric}{direction}{value}（{rate}）" if diff else f"{metric}持平（{rate}）"

"""Deterministic, synthetic sales facts. No production connectors."""
import csv
from dataclasses import dataclass
from hashlib import sha256
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sqlite3

DEFAULT_DATA = Path(__file__).resolve().with_name("data")
DEMO_DATE = "2026-07-01"
SOURCE = "合成营业数据 sales_demo@v1"
METRIC_VERSION = "metrics@v1"


def month(text: str) -> str | None:
    if text in ("本月", "这个月"):
        return DEMO_DATE[:7]
    if text in ("上月", "上个月"):
        return comparison_month("环比", DEMO_DATE[:7])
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
class Metric:
    name: str
    measure: str
    unit: str
    definition: str

    def value(self, sales: "Sales") -> int:
        return getattr(sales, self.measure)

    def format(self, value: int, *, signed: bool = False) -> str:
        if self.measure == "cents":
            return amount(value, signed=signed)
        return f"{value:+,}" if signed else f"{value:,}"


@dataclass(frozen=True)
class Sales:
    status: str
    period: str
    units: int = 0
    cents: int = 0
    by_region: tuple[tuple[str, int, int], ...] = ()
    footprint: tuple[tuple[str, str], ...] = ()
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


def split_labels(text: str) -> tuple[str, ...]:
    return tuple(label.strip() for label in text.split("|") if label.strip())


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
        root = self.root = data_dir if data_dir is not None else DEFAULT_DATA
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
            self.definitions = {term: (definition, "data/definitions.csv") for _, (term, definition) in
                                catalog_rows(root / "definitions.csv", ["term", "definition"])}
            self._load_knowledge(root)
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
            self.store_ids = tuple(stores)
            self.db.executemany("INSERT INTO store VALUES (?, ?)", stores.items())
            for file in sorted((root / "sales").glob("*.csv")):
                self._load_month(file, stores)
            self.db.commit()
        except (OSError, ValueError, csv.Error, sqlite3.Error):
            self.db.close()
            raise

    def _load_knowledge(self, root: Path) -> None:
        self.metrics: dict[str, Metric] = {}
        self.metric_names: dict[str, Metric] = {}
        for where, (_, name, aliases, measure, unit, definition) in catalog_rows(
                root / "metrics.csv" if (root / "metrics.csv").exists() else DEFAULT_DATA / "metrics.csv",
                ["metric_id", "name", "aliases", "measure", "unit", "definition"], ("aliases",)):
            if (measure, unit) not in {("units", "件"), ("cents", "元")}:
                raise ValueError(f"{where}: 指标必须引用支持的可加度量及单位")
            metric = Metric(name, measure, unit, definition)
            for label in (name, *split_labels(aliases)):
                if label in self.metric_names:
                    raise ValueError(f"{where}: 指标名称或别名重复")
                self.metric_names[label] = metric
                text = definition if label == name else f"本 Demo 用{name}口径：{definition}"
                self.definitions[label] = (text, "data/metrics.csv")
            self.metrics[name] = metric

        self.categories: dict[str, tuple[str, ...]] = {}
        self.subjects: dict[str, set[str]] = {}
        for sku, product in self.products.items():
            for label in (sku, product.name, *product.aliases):
                self.subjects.setdefault(label.casefold(), set()).add(sku)
        assigned = set()
        if (root / "categories.csv").exists():
            for where, (name, aliases, skus) in catalog_rows(root / "categories.csv", ["category", "aliases", "skus"], ("aliases",)):
                members = split_labels(skus)
                if (name.casefold() in {sku.casefold() for sku in self.products}
                        or not members or len(set(members)) != len(members)
                        or any(sku not in self.products or sku in assigned for sku in members)):
                    raise ValueError(f"{where}: 品类名称与 SKU 冲突，或品类成员未知或重复")
                self.categories[name] = members
                assigned.update(members)
                for label in (name, *split_labels(aliases)):
                    self.subjects.setdefault(label.casefold(), set()).add(name)

        self.business_terms: dict[str, str] = {}
        self.event_names: dict[str, str] = {}
        if (root / "business_terms.csv").exists():
            for where, (term, aliases, kind, definition) in catalog_rows(
                    root / "business_terms.csv", ["term", "aliases", "kind", "definition"], ("aliases",)):
                if kind not in ("event", "term"):
                    raise ValueError(f"{where}: 未知术语类别")
                self.business_terms[term] = definition
                for label in (term, *split_labels(aliases)):
                    if label in self.definitions:
                        raise ValueError(f"{where}: 术语名称或别名重复")
                    self.definitions[label] = (definition, "data/business_terms.csv")
                    if kind == "event":
                        self.event_names[label.casefold()] = term

        self.tables = {asset: (grain, keys, coverage, limits) for _, (asset, grain, keys, coverage, limits) in
                       catalog_rows(root / "table_guide.csv", ["asset", "grain", "keys", "coverage", "limits"])} if (root / "table_guide.csv").exists() else {}
        frameworks = root / "analysis_frameworks.csv"
        self.frameworks = {kind: (name, steps, limits) for _, (kind, name, steps, limits) in
                           catalog_rows(frameworks if frameworks.exists() else DEFAULT_DATA / frameworks.name,
                                        ["kind", "name", "steps", "limits"])}
        if self.frameworks.keys() != {"definition", "actuals", "why"}:
            raise ValueError(f"{frameworks}: 缺少或含有未知的分析框架")

    def revision(self) -> str:
        digest = sha256()
        for path in sorted(self.root.rglob("*.csv")):
            digest.update(str(path.relative_to(self.root)).encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        return digest.hexdigest()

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

    def subject_matches(self, text: str) -> set[str]:
        return self.subjects.get(text.casefold(), set())

    def sales(self, sku: str, period: str, region: str | None) -> Sales:
        return self.sales_for((sku,), period, region)

    def sales_for(self, skus: tuple[str, ...], period: str, region: str | None) -> Sales:
        launched = [sku for sku in skus if period >= self.products[sku].launch_month]
        if not launched:
            return Sales("not_launched", period)
        missing = []
        active = []
        for sku in launched:
            rows = self.db.execute("""
                SELECT s.id, s.region, a.listed, a.units, a.cents
                  FROM store s LEFT JOIN sales a
                    ON a.store_id=s.id AND a.sku=? AND a.period=?
                 WHERE (? IS NULL OR s.region=?) ORDER BY s.id
            """, (sku, period, region, region))
            for store, area, listed, units, cents in rows:
                if listed is None:
                    missing.append(store if len(skus) == 1 else f"{sku}/{store}")
                elif listed:
                    active.append((sku, store, area, units, cents))
        if missing:
            return Sales("missing", period, missing=tuple(missing))
        if not active:
            return Sales("not_listed", period)
        totals: dict[str, tuple[int, int]] = {}
        for _, _, area, units, cents in active:
            old_units, old_cents = totals.get(area, (0, 0))
            totals[area] = (old_units + units, old_cents + cents)
        return Sales("ok", period, sum(r[3] for r in active), sum(r[4] for r in active),
                     tuple((area, *totals[area]) for area in sorted(totals)),
                     tuple(sorted((sku, store) for sku, store, *_ in active)))


def amount(cents: int, *, signed: bool = False) -> str:
    value = Decimal(cents) / 100
    return f"{value:+,.2f}" if signed else f"{value:,.2f}"


def delta(current: int, base: int, metric: Metric) -> str:
    diff = current - base
    if not base:
        rate = "基期为 0，不计算百分比"
    else:
        p = (Decimal(diff) * 100 / base).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        rate = f"{p:+.2f}%" if p else "0.00%"
    direction = "增长" if diff > 0 else "下降" if diff < 0 else "持平"
    value = f"{metric.format(abs(diff))} {metric.unit}"
    return f"{metric.name}{direction}{value}（{rate}）" if diff else f"{metric.name}持平（{rate}）"

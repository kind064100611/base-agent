"""Deterministic, synthetic sales facts. No production connectors."""
from copy import deepcopy
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sqlite3

from .assets import asset_ref, asset_summary, describe_asset
from .csv_io import catalog_rows, csv_rows
from .layout import DEFAULT_DATA
from .query_scope import is_month
DAILY_CHANNELS = ("store", "delivery")
DAILY_COLUMNS = ["sku", "product_name", "region", "delivery", "net_sales_qty", "cents"]

# Registered readers are static. The catalog can narrow, but cannot invent, their capabilities.
SOURCE_READERS = {
    "monthly_sql": {"monthly": "sales", "category": "sales_for"},
    "daily_csv": {"channels": "daily_by_channel", "daily": "daily_sales", "delivery": "delivery_sales"},
}
SOURCE_SUPPORT = {
    "monthly_sql": ("month", "month", "net_sales_qty|cents", "sku|region|store", "region", "month"),
    "daily_csv": ("day", "day|campaign|fiscal_week|fiscal_quarter", "net_sales_qty|cents", "sku|region|channel", "channel",
                  "campaign|fiscal_week|fiscal_quarter"),
}
SOURCE_FIELDS = ("periods", "measures", "filters", "groups", "comparisons")


class SourceCapabilityError(ValueError):
    """No unambiguous data source supports the complete query."""


@dataclass(frozen=True)
class SalesSource:
    id: str
    executor: str
    grain: str
    periods: tuple[str, ...]
    measures: tuple[str, ...]
    filters: tuple[str, ...]
    groups: tuple[str, ...]
    comparisons: tuple[str, ...]

    def describe(self) -> dict:
        return {"id": self.id, "executor": self.executor, "grain": self.grain,
                **{field: list(getattr(self, field)) for field in SOURCE_FIELDS}}


@dataclass(frozen=True)
class Product:
    name: str
    aliases: tuple[str, ...]
    launch_month: str


@dataclass(frozen=True)
class Metric:
    id: str
    name: str
    measure: str
    unit: str
    definition: str
    aliases: tuple[str, ...] = ()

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
    net_sales_qty: int = 0
    cents: int = 0
    by_region: tuple[tuple[str, int, int], ...] = ()
    footprint: tuple[tuple[str, str], ...] = ()
    missing: tuple[str, ...] = ()


def split_labels(text: str) -> tuple[str, ...]:
    return tuple(label.strip() for label in text.split("|") if label.strip())


class BusinessData:
    def __init__(self, data_dir: Path | None = None):
        self.root = data_dir if data_dir is not None else DEFAULT_DATA
        self.facts_root, self.semantics_root = self.root / "facts", self.root / "semantics"
        # The synchronous CLI waits for its one serialized ToolNode batch before using this connection again.
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.periods: set[str] = set()
        try:
            self.products: dict[str, Product] = {}
            for where, (sku, name, aliases, launch) in catalog_rows(
                    self.facts_root / "products.csv", ["sku", "name", "aliases", "launch_month"], ("aliases",)):
                if not is_month(launch):
                    raise ValueError(f"{where}: 上市月份应为 YYYY-MM")
                self.products[sku] = Product(name, tuple(a.strip() for a in aliases.split("|") if a.strip()), launch)
            self.regions = tuple(region for _, (region,) in catalog_rows(self.facts_root / "regions.csv", ["region"]))
            self.definitions = {term: (definition, "data/semantics/definitions.csv") for _, (term, definition) in
                                catalog_rows(self.semantics_root / "definitions.csv", ["term", "definition"])}
            self._load_knowledge(self.semantics_root)
            self.sales_sources = self._load_sales_sources(self.semantics_root / "sales_sources.csv")
            self._assets = self._metadata_assets()
            self.db.executescript("""
                CREATE TABLE store(id TEXT PRIMARY KEY, region TEXT NOT NULL);
                CREATE TABLE sales(sku TEXT, period TEXT, store_id TEXT, listed INTEGER NOT NULL,
                                   net_sales_qty INTEGER NOT NULL, cents INTEGER NOT NULL,
                                   PRIMARY KEY(sku, period, store_id));
            """)
            stores = {}
            for where, (store, region) in catalog_rows(self.facts_root / "stores.csv", ["store_id", "region"]):
                if region not in self.regions:
                    raise ValueError(f"{where}: 地区未登记在 regions.csv")
                stores[store] = region
            self.stores = stores
            self.db.executemany("INSERT INTO store VALUES (?, ?)", stores.items())
            for file in sorted((self.facts_root / "sales").glob("*.csv")):
                self._load_month(file, stores)
            self.db.commit()
        except (OSError, ValueError, csv.Error, sqlite3.Error):
            self.db.close()
            raise

    def _load_knowledge(self, root: Path) -> None:
        self.metrics: dict[str, Metric] = {}
        self.metric_names: dict[str, Metric] = {}
        for where, (metric_id, name, aliases, measure, unit, definition) in catalog_rows(
                root / "metrics.csv",
                ["metric_id", "name", "aliases", "measure", "unit", "definition"], ("aliases",)):
            if (measure, unit) not in {("net_sales_qty", "件"), ("cents", "元")}:
                raise ValueError(f"{where}: 指标必须引用支持的可加度量及单位")
            metric = Metric(metric_id, name, measure, unit, definition, split_labels(aliases))
            for label in (metric_id, name, *metric.aliases):
                if label in self.metric_names:
                    raise ValueError(f"{where}: 指标名称或别名重复")
                self.metric_names[label] = metric
                text = definition if label == name else f"当前采用{name}口径：{definition}"
                self.definitions[label] = (text, "data/semantics/metrics.csv")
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
                    self.definitions[label] = (definition, "data/semantics/business_terms.csv")
                    if kind == "event":
                        key = label.casefold()
                        if key in self.event_names and self.event_names[key] != term:
                            raise ValueError(f"{where}: 活动别名 {label!r} 与另一活动冲突（不区分大小写）")
                        self.event_names[key] = term

        self.tables = {asset: (grain, keys, coverage, limits) for _, (asset, grain, keys, coverage, limits) in
                       catalog_rows(root / "table_guide.csv", ["asset", "grain", "keys", "coverage", "limits"])} if (root / "table_guide.csv").exists() else {}
        frameworks = root / "analysis_frameworks.csv"
        self.frameworks = {kind: (name, steps, limits) for _, (kind, name, steps, limits) in
                           catalog_rows(frameworks, ["kind", "name", "steps", "limits"])}
        if self.frameworks.keys() != {"definition", "actuals", "why"}:
            raise ValueError(f"{frameworks}: 缺少或含有未知的分析框架")

    def _load_sales_sources(self, path: Path) -> tuple[SalesSource, ...]:
        sources = []
        for where, (source, executor, grain, *fields) in catalog_rows(
                path, ["source", "executor", "grain", *SOURCE_FIELDS], ("filters", "groups", "comparisons")):
            support = SOURCE_SUPPORT.get(executor)
            capabilities = tuple(split_labels(value) for value in fields)
            if (not support or grain != support[0] or not capabilities[0] or not capabilities[1]
                    or any(len(set(values)) != len(values) or set(values) - set(split_labels(allowed))
                           for values, allowed in zip(capabilities, support[1:]))
                    or set(capabilities[-1]) - set(capabilities[0])):
                raise ValueError(f"{where}: 数据源能力超出已登记执行器的支持范围。")
            sources.append(SalesSource(source, executor, grain, *capabilities))
        return tuple(sources)

    def _metadata_assets(self) -> dict[str, dict]:
        assets = [describe_asset("metric", m.id, m.name, f"data/semantics/metrics.csv#{m.id}",
                                 {"measure": m.measure, "unit": m.unit, "definition": m.definition}, m.aliases)
                  for m in self.metrics.values()]
        assets.extend(describe_asset("source", source.id, source.id, f"data/semantics/sales_sources.csv#{source.id}", source.describe())
                      for source in self.sales_sources)
        assets.extend(describe_asset("table", name, name, f"data/semantics/table_guide.csv#{name}",
                                     {"grain": grain, "keys": keys, "coverage": coverage, "limits": limits})
                      for name, (grain, keys, coverage, limits) in self.tables.items())
        assets.extend(describe_asset("analysis", kind, name, f"data/semantics/analysis_frameworks.csv#{kind}", {"limits": limits})
                      for kind, (name, _, limits) in self.frameworks.items())
        return {asset["asset_id"]: asset for asset in assets}

    def asset_catalog(self) -> list[dict]:
        return [asset_summary(asset) for asset in self._assets.values()]

    def personal_alias(self, label: str, aliases: dict[str, str]) -> dict | None:
        key = label.strip().casefold()
        target = aliases.get(key)
        if target in self.products:
            target_type = "sku"
        elif target in self.categories:
            target_type = "category"
        else:
            return None
        return describe_asset("alias", key, key, f"个人词典#{key}", {"target": target, "target_type": target_type})

    def resolve_subject(self, label: str, aliases: dict[str, str]) -> tuple[set[str], dict | None]:
        alias = self.personal_alias(label, aliases)
        return ({alias["details"]["target"]} if alias else self.subject_matches(label)), alias

    def get_asset(self, asset_id: str, *, aliases: dict[str, str] | None = None) -> dict:
        if asset_id.startswith("alias:"):
            if aliases is not None and (asset := self.personal_alias(asset_id.removeprefix("alias:"), aliases)):
                return asset
            raise ValueError("当前个人词典中未找到该别名。")
        if asset_id not in self._assets:
            raise ValueError("未找到该元数据资产；请使用目录中的准确 asset_id。")
        return deepcopy(self._assets[asset_id])

    def validate_asset_refs(self, refs: list[dict], *, aliases: dict[str, str] | None = None) -> None:
        for ref in refs:
            if ref != asset_ref(self.get_asset(ref["asset_id"], aliases=aliases)):
                raise ValueError(f"{ref['asset_id']} 的元数据已变更，请重新查证。")

    def select_sales_source(self, period: str, metrics: tuple[Metric, ...], *, filters: tuple[str, ...] = (),
                            groups: tuple[str, ...] = (), compare: bool = False,
                            subject_alias: dict | None = None) -> dict:
        required = {"periods": [period], "measures": sorted({metric.measure for metric in metrics}),
                    "filters": list(filters), "groups": list(groups), "comparisons": [period] if compare else []}
        matches = [source for source in self.sales_sources
                   if all(set(values) <= set(getattr(source, field)) for field, values in required.items())]
        if not matches:
            dimensions = "、".join((*filters, *groups)) or "无"
            raise SourceCapabilityError(f"没有数据源同时支持 {period} 时段、所选指标和维度（{dimensions}）"
                                        + ("及两期比较" if compare else "") + "；不改用其他粒度或扩大范围。")
        if len(matches) > 1:
            raise SourceCapabilityError("有多个兼容来源，目录未指定唯一数据源：" + "、".join(source.id for source in matches))
        source = matches[0]
        asset_ids = [f"source:{source.id}", *(f"metric:{metric.id}" for metric in metrics)]
        refs = [asset_ref(self._assets[key]) for key in asset_ids]
        if subject_alias is not None:
            refs.append(asset_ref(subject_alias))
        return {"id": source.id, "executor": source.executor, "grain": source.grain, "required": required, "assets": refs}

    def sales_reader(self, selection: dict, view: str):
        return getattr(self, SOURCE_READERS[selection["executor"]][view])

    def intent_catalog(self) -> dict:
        """Public sales metadata for interpretation; no sales rows or personal aliases."""
        return {
            "monthly_files": sorted(self.periods),
            "daily_files": sorted(file.stem for file in (self.facts_root / "daily_sales").glob("*.csv")),
            "daily_channels": DAILY_CHANNELS,
            "asset_catalog": self.asset_catalog(),
            "subjects": {label: sorted(targets) for label, targets in self.subjects.items()},
            "sku_launch_months": {sku: product.launch_month for sku, product in self.products.items()},
            "regions": self.regions,
            "stores": self.stores,
            "definitions": {label: definition for label, (definition, _) in self.definitions.items()
                            if label not in self.metric_names},
            "events": self.event_names,
        }

    def campaign_window(self, event: str, year: int) -> tuple[date, date] | None:
        path = self.facts_root / "campaign_windows.csv"
        matches = [(where, start, end) for where, (name, season, start, end) in
                   csv_rows(path, ["event", "year", "start_date", "end_date"])
                   if (name, season) == (event, f"{year:04d}")]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("活动日历中同一活动场次重复。")
        where, start, end = matches[0]
        try:
            first, last = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError as exc:
            raise ValueError(f"{where}: 活动日期无效") from exc
        if (first.isoformat(), last.isoformat()) != (start, end) or first > last:
            raise ValueError(f"{where}: 活动窗口应为两个有序的 YYYY-MM-DD 日期")
        return first, last

    def previous_campaign_year(self, event: str, year: int) -> int | None:
        """Return the last registered occurrence before the selected campaign year."""
        previous = None
        for where, (name, season, _, _) in csv_rows(
            self.facts_root / "campaign_windows.csv", ["event", "year", "start_date", "end_date"]
        ):
            if name != event:
                continue
            if not is_month(f"{season}-01"):
                raise ValueError(f"{where}: 活动年份无效。")
            candidate = int(season)
            if candidate < year and (previous is None or candidate > previous):
                previous = candidate
        return previous

    def delivery_products(self) -> tuple[str, ...]:
        path = self.facts_root / "delivery_products.csv"
        skus = []
        for where, (sku,) in catalog_rows(path, ["sku"]):
            if sku not in self.products:
                raise ValueError(f"{where}: 外卖商品不在商品目录中")
            skus.append(sku)
        return tuple(skus)

    def daily_by_channel(self, start: date, end: date, skus: tuple[str, ...], *,
                         region: str | None = None) -> tuple[dict[str, Sales], tuple[str, ...]]:
        """Read each day once and require explicit values for every expected SKU/region/channel."""
        if start > end or (region is not None and region not in self.regions):
            raise ValueError("无效的日销售日期或地区")
        scope, paths = set(skus), []
        totals = dict.fromkeys(DAILY_CHANNELS, (0, 0))
        for offset in range((end - start).days + 1):
            day = start + timedelta(days=offset)
            path = self.facts_root / "daily_sales" / f"{day}.csv"
            expected = {(sku, area, channel) for sku, item in self.products.items()
                        if item.launch_month <= day.isoformat()[:7]
                        for area in self.regions for channel in DAILY_CHANNELS}
            seen = set()
            for where, (sku, product_name, area, delivery, raw_units, raw_cents) in csv_rows(path, DAILY_COLUMNS):
                if delivery not in ("true", "false"):
                    raise ValueError(f"{where}: delivery 必须为 true（外卖）或 false（门店）")
                channel = "delivery" if delivery == "true" else "store"
                key = sku, area, channel
                if key not in expected or key in seen:
                    raise ValueError(f"{where}: SKU/地区/渠道不在当日覆盖范围或记录重复")
                if product_name != self.products[sku].name:
                    raise ValueError(f"{where}: 商品名与商品目录中的 SKU 不一致")
                seen.add(key)
                try:
                    day_units, day_cents = int(raw_units), int(raw_cents)
                except ValueError as exc:
                    raise ValueError(f"{where}: 销量和金额（分）必须是整数") from exc
                if sku in scope and (region is None or region == area):
                    net_sales_qty, cents = totals[channel]
                    totals[channel] = net_sales_qty + day_units, cents + day_cents
            if missing := expected - seen:
                raise ValueError(f"{path}: 日销售缺记录（{'/'.join(min(missing))}），不能按零处理")
            paths.append(f"data/facts/daily_sales/{day}.csv")
        return {key: Sales("ok", f"{start} 至 {end}", *totals[key]) for key in DAILY_CHANNELS}, tuple(paths)

    def daily_sales(self, start: date, end: date, skus: tuple[str, ...], *,
                    channel: str | None = None, region: str | None = None) -> tuple[Sales, tuple[str, ...]]:
        if channel not in (None, *DAILY_CHANNELS):
            raise ValueError("无效的日销售渠道")
        channels, paths = self.daily_by_channel(start, end, skus, region=region)
        if channel is not None:
            return channels[channel], paths
        return Sales("ok", f"{start} 至 {end}", sum(sale.net_sales_qty for sale in channels.values()),
                     sum(sale.cents for sale in channels.values())), paths

    def delivery_sales(self, start: date, end: date, skus: tuple[str, ...]) -> tuple[Sales, tuple[str, ...]]:
        return self.daily_sales(start, end, skus, channel="delivery")

    def _load_month(self, file: Path, stores: dict[str, str]) -> None:
        period = file.stem
        if not is_month(period):
            raise ValueError(f"{file}: 月度销售文件名应为 YYYY-MM.csv")
        for where, (sku, store, listed, raw_units, raw_cents) in csv_rows(
                file, ["sku", "store_id", "listed", "net_sales_qty", "cents"]):
            if (sku not in self.products or store not in stores or listed not in ("0", "1")
                    or period < self.products[sku].launch_month):
                raise ValueError(f"{where}: SKU、门店、铺货状态或上市月份无效")
            try:
                net_sales_qty, cents = int(raw_units), int(raw_cents)
            except ValueError as exc:
                raise ValueError(f"{where}: 销量和金额（分）必须是整数") from exc
            if listed == "0" and (net_sales_qty or cents):
                raise ValueError(f"{where}: 未铺货不能有销量或销售额")
            try:
                self.db.execute("INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?)",
                                (sku, period, store, int(listed), net_sales_qty, cents))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{where}: 同一个月的 SKU 和门店组合重复") from exc
        self.periods.add(period)

    def subject_matches(self, text: str) -> set[str]:
        return self.subjects.get(text.casefold(), set())

    def store_id(self, label: str) -> str | None:
        return next((store for store in self.stores if store.casefold() == label.casefold()), None)

    def sales(self, sku: str, period: str, region: str | None, *, store: str | None = None) -> Sales:
        return self.sales_for((sku,), period, region, store=store)

    def sales_for(self, skus: tuple[str, ...], period: str, region: str | None, *, store: str | None = None) -> Sales:
        launched = [sku for sku in skus if period >= self.products[sku].launch_month]
        if not launched:
            return Sales("not_launched", period)
        missing = []
        active = []
        for sku in launched:
            rows = self.db.execute("""
                SELECT s.id, s.region, a.listed, a.net_sales_qty, a.cents
                  FROM store s LEFT JOIN sales a
                    ON a.store_id=s.id AND a.sku=? AND a.period=?
                 WHERE (? IS NULL OR s.region=?) AND (? IS NULL OR s.id=?)
                 ORDER BY s.id
            """, (sku, period, region, region, store, store))
            for store_id, area, listed, net_sales_qty, cents in rows:
                if listed is None:
                    missing.append(store_id if len(skus) == 1 else f"{sku}/{store_id}")
                elif listed:
                    active.append((sku, store_id, area, net_sales_qty, cents))
        if missing:
            return Sales("missing", period, missing=tuple(missing))
        if not active:
            return Sales("not_listed", period)
        totals: dict[str, tuple[int, int]] = {}
        for _, _, area, net_sales_qty, cents in active:
            old_units, old_cents = totals.get(area, (0, 0))
            totals[area] = (old_units + net_sales_qty, old_cents + cents)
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

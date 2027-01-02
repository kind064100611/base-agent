from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_tool.layout import DEFAULT_HELP_ROOT
from wiki_tool import PolicyWiki, ROOT, read
from wiki_tool.compiler import SOURCE_ROOT, compile_release, manifest_bytes, prepare_draft
from wiki_tool.schema import parse_page

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 7, 1)
SCOPE = dict(customer=None, tenant_id="logistics")
WIKI_IDS = {
    "address_change", "claim_review", "delay_claim", "domestic_parcel_exception",
    "parcel_damage", "pickup_packaging_damage", "signed_dispute", "suspected_loss",
}


def original_text(receipt):
    return "\n\n".join(section["text"] for section in receipt["sections"])


class PolicyWikiTests(unittest.TestCase):
    def setUp(self):
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.help_root = Path(fixture.name) / "help"
        self.source_root = Path(fixture.name) / "policy"
        self.root = self.source_root / "wiki"
        shutil.copytree(ROOT, self.root)
        for name in ("policy.md", "publication.csv"):
            shutil.copyfile(SOURCE_ROOT / name, self.source_root / name)
        self.store = self.load()

    def load(self, **options):
        return PolicyWiki(self.root, source_root=self.source_root, **options)

    def replace(self, path, before, after):
        text = path.read_text(encoding="utf-8")
        self.assertIn(before, text)
        path.write_text(text.replace(before, after), encoding="utf-8")

    def page(self, name):
        return self.root / "pages" / f"{name}.md"

    def build(self):
        return compile_release(self.root, self.source_root).manifest

    def test_prepare_draft_preserves_source_sections_and_changes_no_release(self):
        approved = (self.root / "release.json").read_bytes()
        draft = prepare_draft(self.source_root, ["damage-v2"])
        article, = draft["articles"]
        self.assertEqual(article["publication"]["id"], "damage-v2")
        self.assertEqual([row["heading"] for row in article["sections"]], [["破损申报材料与处理边界"], ["保价与金额"]])
        for row in article["sections"]:
            self.assertEqual(sha256(row["text"].encode()).hexdigest(), row["checksum"])
        self.assertEqual((self.root / "release.json").read_bytes(), approved)
        with self.assertRaisesRegex(ValueError, "发布 ID"):
            prepare_draft(self.source_root, ["not-published"])

    def test_lookup_returns_published_original_without_reading_source_again(self):
        article, = prepare_draft(self.source_root, ["signed"])["articles"]
        expected, = article["sections"]
        with patch("wiki_tool.read", side_effect=AssertionError("unexpected read during lookup")):
            receipt = self.store.lookup("signed_dispute", DAY, **SCOPE)
            self.store.validate_receipt(receipt, **SCOPE)
        section, = receipt["sections"]
        self.assertEqual((section["text"], section["checksum"]), (expected["text"], expected["checksum"]))
        self.assertEqual(section["version"], article["publication"]["version"])
        self.assertNotIn("summary", receipt)
        self.assertNotIn("text", receipt)
        with self.assertRaisesRegex(ValueError, "无权访问"):
            self.store.validate_receipt(receipt, customer=None, tenant_id="another-tenant")

    def test_open_rejects_published_original_that_does_not_match_its_section_hash(self):
        path = self.root / "release.json"
        manifest = json.loads(path.read_bytes())
        manifest["catalog"]["pages/signed_dispute.v1.md"]["originals"][0]["text"] += "修改原文。"
        path.write_bytes(manifest_bytes(manifest))
        with self.assertRaisesRegex(ValueError, "发布快照"):
            self.load()

    def test_every_published_policy_section_has_a_complete_cited_wiki_body(self):
        draft = prepare_draft(self.source_root, [])
        originals = {}
        for article in draft["articles"]:
            published = article["publication"]
            for section in article["sections"]:
                heading = " > ".join((published["heading"], *section["heading"]))
                originals[f"data/knowledge/policy/policy.md#{published['id']}", heading] = section
        self.assertIn("按核查当天有效的条款处理", draft["introduction"])
        complete = set()
        for day, wiki_id in [(DAY, wiki_id) for wiki_id in WIKI_IDS] + [(date(2026, 6, 30), "parcel_damage")]:
            receipt = self.store.lookup(wiki_id, day, **SCOPE)
            self.store.validate_receipt(receipt, **SCOPE)
            _, body = parse_page(self.page(f"{wiki_id}.{receipt['version']}").read_text(encoding="utf-8"))
            self.assertIn(draft["introduction"], body)
            for source in receipt["sections"]:
                key = (source["source_uri"], source["heading"])
                original = originals[key]
                self.assertEqual((source["checksum"], source["text"]), (original["checksum"], original["text"]))
                if set(body.strip().split("\n\n")).issuperset(original["text"].split("\n\n")):
                    complete.add(key)
        self.assertEqual(complete, originals.keys())

    def test_build_rejects_missing_sections_and_nonquoted_conditions(self):
        self.replace(self.page("signed_dispute.v1"), "；资料不齐时请人工复核", "")
        with self.assertRaisesRegex(ValueError, "未完整保留已发布政策正文.*签收争议"):
            self.build()
        shutil.copyfile(ROOT / "pages/signed_dispute.v1.md", self.page("signed_dispute.v1"))
        self.replace(self.source_root / "policy.md", "## 理赔复核\n\n", "## 理赔复核\n\n未被引用的文章正文。\n\n")
        with self.assertRaisesRegex(ValueError, "未完整保留已发布政策正文：理赔复核"):
            self.build()

    def test_secondary_citation_cannot_outlast_or_outscope_its_source(self):
        publication = self.source_root / "publication.csv"
        pages = [self.page("domestic_parcel_exception.v1"), self.page("pickup_packaging_damage.v1")]
        original = {path: path.read_bytes() for path in [publication, *pages]}
        for before, after in (("acl: public", "acl: customer-alice"), ("2026-01-01", "2026-07-02")):
            with self.subTest(change=after):
                if before.startswith("acl:"):
                    self.replace(publication, "cursor-policy,parcel,v1,2026-01-01,,logistics,public",
                                 "cursor-policy,parcel,v1,2026-01-01,,logistics,customer-alice")
                else:
                    self.replace(publication, f"cursor-policy,parcel,v1,{before}", f"cursor-policy,parcel,v1,{after}")
                for page in pages:
                    self.replace(page, before, after)
                with self.assertRaisesRegex(ValueError, r"parcel_damage\.v2.*引用来源不适用.*自提与国内寄递异常处理规则"):
                    self.build()
                for path, content in original.items():
                    path.write_bytes(content)

    def test_date_intervals_and_canonical_receipt(self):
        versions = (
            (date(2026, 1, 1), "v1", "DEPRECATED"),
            (date(2026, 6, 30), "v1", "DEPRECATED"),
            (DAY, "v2", "ACTIVE"),
            (date.max, "v2", "ACTIVE"),
        )
        for day, version, status in versions:
            with self.subTest(day=day):
                result = self.store.lookup("parcel_damage", day, **SCOPE)
                self.assertEqual((result["version"], result["status"]), (version, status))
                self.assertEqual(result["as_of"], day.isoformat())
                self.assertEqual(result["page_hash"], sha256(self.page(f"parcel_damage.{version}").read_bytes()).hexdigest())
                self.assertEqual(result["source_uri"], f"data/knowledge/policy/wiki/pages/parcel_damage.{version}.md")
                self.assertEqual(set(result["sections"][0]), {"source_uri", "heading", "checksum", "version", "text"})
                self.assertEqual(result["sections"][0]["source_uri"], f"data/knowledge/policy/policy.md#damage-{version}")
                links = ["pickup_packaging_damage"]
                if version == "v2":
                    links.append("domestic_parcel_exception")
                self.assertEqual(result["links"], links)
                self.store.validate_receipt(result, **SCOPE)
        self.assertEqual(self.store.list_index(date(2025, 12, 31), **SCOPE), [])
        self.assertIsNone(self.store.lookup("../policy", DAY, **SCOPE))

    def test_pilot_pages_retain_distinct_complete_decisions(self):
        current = original_text(self.store.lookup("parcel_damage", DAY, **SCOPE))
        historical = original_text(self.store.lookup("parcel_damage", date(2026, 6, 30), **SCOPE))
        pickup = original_text(self.store.lookup("pickup_packaging_damage", DAY, **SCOPE))
        for phrase in ("开箱录像有则提供，并非必填", "不代表一定赔付", "不能直接按保价金额承诺全额赔偿", "没有真实赔偿金额或到账时限"):
            self.assertIn(phrase, current)
        self.assertIn("要求外包装照片与原始开箱录像", historical)
        self.assertNotIn("开箱录像有则提供", historical)
        for phrase in ("仅涵盖签收前", "按核验后的包装修复费用计，不超过三十元", "正常搬运磨损且不影响使用",
                       "在客户拆包后才发生", "收到通知后七个自然日内", "预留的联系方式发送", "按季度独立编号"):
            self.assertIn(phrase, pickup)
        self.assertNotIn("三十元", current)
        self.assertNotIn("三十元", historical)

    def test_current_damage_cites_domestic_general_limits_without_changing_historical_scope(self):
        receipt = self.store.lookup("parcel_damage", DAY, **SCOPE)
        body = original_text(receipt)
        for phrase in ("寄件人授权或可供核验的订单关系证明", "若主张修理费用", "对应到该物品的维修报价或票据",
                       "且没有证据表明寄递环节造成该部分损失", "不得仅凭其中一项自动拒绝申请"):
            self.assertIn(phrase, body)
        self.assertEqual({source["source_uri"] for source in receipt["sections"]},
                         {"data/knowledge/policy/policy.md#damage-v2", "data/knowledge/policy/policy.md#cursor-policy"})
        historical = self.store.lookup("parcel_damage", date(2026, 6, 30), **SCOPE)
        self.assertEqual({source["source_uri"] for source in historical["sections"]}, {"data/knowledge/policy/policy.md#damage-v1"})
        self.assertNotIn("维修报价", original_text(historical))

    def test_migrated_decisions_retain_scenario_conditions(self):
        scenarios = {
            "signed_dispute": ("不能用扫描代替收件确认", "本人接收、获授权代收或站点交付", "资料不齐时请人工复核",
                               "缺记录不能单独认定快递员违规、包裹遗失或应予赔付"),
            "suspected_loss": ("先确认最后一条运输扫描及中转节点", "人工核查确认遗失并认定责任后", "保价记录和货值凭证"),
            "claim_review": ("原受理编号、异议说明和能说明问题的新证据", "不改变原先的资料授权范围",
                             "请求已记录", "人工已经作出复核结论", "同一份材料无需反复提供"),
            "delay_claim": ("揽收时间、预计送达时间和异常记录", "网络上的平均运输时长替代本单约定",
                            "结合本单协议及责任认定"),
            "address_change": ("运单尚未发出且已确认寄件方同意", "运输中、已投递、退回或确认遗失不适用",
                               "阶段未核实不能视为未发出", "不得在对话中收集真实住址", "申请资格不等于改址已执行"),
            "domestic_parcel_exception": ("不能仅据面单创建记录认定运输途中遗失", "说明是否已排查代收人及代收地点",
                                          "发货清单和实际收到的物品清单", "预计送达时间用于安排收件，不等同于承诺送达时限",
                                          "先确认是否交付、退回或转到站点", "同一运单先申请短少、后发现损坏，可在原工单补充",
                                          "只核验尚未补偿的部分", "应告知申请人具体原因", "申请期限和送达方式按适用服务条款及通知执行"),
        }
        for wiki_id, conditions in scenarios.items():
            with self.subTest(wiki_id=wiki_id):
                receipt = self.store.lookup(wiki_id, date(2026, 1, 1), **SCOPE)
                body = original_text(receipt)
                for condition in conditions:
                    self.assertIn(condition, body)

    def test_index_and_receipts_are_filtered_by_tenant_and_customer(self):
        self.assertEqual(self.store.list_index(DAY, customer=None, tenant_id="other"), [])
        self.assertEqual({row["wiki_id"] for row in self.store.list_index(DAY, **SCOPE)}, WIKI_IDS)
        self.assertTrue(all(set(row) == {"wiki_id", "title", "category", "summary"}
                            for row in self.store.list_index(DAY, **SCOPE)))
        old_receipt = self.store.lookup("suspected_loss", DAY, **SCOPE)
        self.replace(self.source_root / "publication.csv", "lost,lost,v1,2026-01-01,,logistics,public",
                     "lost,lost,v1,2026-01-01,,logistics,customer-alice")
        self.replace(self.page("suspected_loss.v1"), "acl: public", "acl: customer-alice")
        with self.assertRaisesRegex(ValueError, "关联词条不可"):
            self.build()
        self.replace(self.page("signed_dispute.v1"), " [[suspected_loss]]", "")
        (self.root / "release.json").write_bytes(self.build())
        with self.assertRaisesRegex(ValueError, "已变更"):
            self.store.validate_receipt(old_receipt, **SCOPE)
        self.assertTrue(self.store.refresh_if_changed())
        with self.assertRaisesRegex(ValueError, "回执已失效"):
            self.store.validate_receipt(old_receipt, **SCOPE)
        store = self.store
        bob = dict(SCOPE, customer="customer-bob")
        alice = dict(SCOPE, customer="customer-alice")
        self.assertEqual({row["wiki_id"] for row in store.list_index(DAY, **bob)}, WIKI_IDS - {"suspected_loss"})
        self.assertIsNone(store.lookup("suspected_loss", DAY, **SCOPE))
        receipt = store.lookup("suspected_loss", DAY, **alice)
        self.assertEqual(receipt["links"], ["domestic_parcel_exception"])
        store.validate_receipt(receipt, **alice)
        with self.assertRaises(ValueError):
            store.validate_receipt(receipt, **bob)

    def test_forged_receipts_are_rejected(self):
        receipt = self.store.lookup("parcel_damage", DAY, **SCOPE)
        for key, val in (("text", "不同的正文"), ("as_of", "2026-06-30"), ("status", "DEPRECATED"),
                         ("page_hash", "a" * 64), ("sections", []), ("acl", "customer-alice"), ("links", []),
                         ("as_of", "20260701"), ("unexpected", "extra")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                candidate = deepcopy(receipt)
                candidate[key] = val
                self.store.validate_receipt(candidate, **SCOPE)

    def test_cold_open_uses_catalog_and_warm_requests_only_check_signatures(self):
        cache = self.source_root / "wiki-verified.json"
        cache.write_text("invalid marker", encoding="utf-8")
        with (patch("wiki_tool.compiler.compile_release", side_effect=AssertionError("compiled at runtime")),
              patch("wiki_tool.compiler._sections", side_effect=AssertionError("parsed source policy")),
              patch("wiki_tool.schema.parse_page", side_effect=AssertionError("parsed Markdown metadata")),
              patch("wiki_tool.read", wraps=read) as cold_reads):
            store = self.load(verification_cache=cache)
            paths = [self.root / "release.json", self.source_root / "policy.md", self.source_root / "publication.csv",
                     *self.root.glob("pages/*.md")]
            self.assertCountEqual([call.args[0] for call in cold_reads.call_args_list], paths)
            with (patch("wiki_tool.read", side_effect=AssertionError("read on hot path")),
                  patch("wiki_tool.digest", side_effect=AssertionError("hashed on hot path")),
                  patch("wiki_tool.publication_digest", side_effect=AssertionError("parsed publication on hot path"))):
                for _ in range(2):
                    self.assertTrue(store.refresh_if_changed())
                    self.assertEqual(len(store.list_index(DAY, **SCOPE)), len(WIKI_IDS))
                    receipt = store.lookup("signed_dispute", DAY, **SCOPE)
                    store.validate_receipt(receipt, **SCOPE)

    def test_verified_restart_reads_only_release_and_checks_exact_changed_sources(self):
        cache = self.source_root / "state" / "wiki-verified.json"
        manifest = self.root / "release.json"
        approved = manifest.read_bytes()
        store = self.load(verification_cache=cache)
        self.assertTrue(cache.is_file())
        receipt = store.lookup("pickup_packaging_damage", DAY, **SCOPE)
        with (patch("wiki_tool.read", wraps=read) as reads,
              patch("wiki_tool.digest", side_effect=AssertionError("hashed unchanged input on restart")),
              patch("wiki_tool.publication_digest", side_effect=AssertionError("parsed publication on restart")),
              patch("wiki_tool.compiler.compile_release", side_effect=AssertionError("compiled on restart"))):
            reopened = self.load(verification_cache=cache)
            self.assertTrue(reopened.refresh_if_changed())
            reopened.validate_receipt(receipt, **SCOPE)
            reads.assert_called_once_with(manifest)
        policy = self.source_root / "policy.md"
        timestamps = policy.stat()
        self.replace(policy, "不超过三十元", "不超过二十元")
        os.utime(policy, ns=(timestamps.st_atime_ns, timestamps.st_mtime_ns))
        with (patch("wiki_tool.read", wraps=read) as reads,
              patch("wiki_tool.compiler.compile_release", wraps=compile_release) as compile_candidate):
            reopened = self.load(verification_cache=cache, allow_unavailable=True)
            self.assertFalse(reopened.ready)
            self.assertEqual([call.args[0] for call in reads.call_args_list], [manifest, policy])
            compile_candidate.assert_not_called()
            self.assertFalse(reopened.refresh_if_changed())
            self.assertFalse(reopened.refresh_if_changed())
            compile_candidate.assert_called_once_with(self.root, self.source_root)
            self.assertIn("引用来源已变更", reopened.unavailable_reason)
            self.assertEqual(manifest.read_bytes(), approved)
            with self.assertRaises(ValueError):
                reopened.validate_receipt(receipt, **SCOPE)

    def test_help_edits_do_not_change_wiki_release(self):
        shutil.copytree(DEFAULT_HELP_ROOT, self.help_root)
        manifest = self.root / "release.json"
        cache = self.source_root / "state" / "wiki-verified.json"
        approved = manifest.read_bytes()
        receipt = self.store.lookup("signed_dispute", DAY, **SCOPE)
        self.load(verification_cache=cache)
        (self.help_root / "help.md").write_text("updated help wording", encoding="utf-8")
        publication = self.help_root / "publication.csv"
        self.replace(publication, "help-tracking,tracking,v1", "help-tracking,tracking,v2")
        with patch("wiki_tool.compiler.compile_release", side_effect=AssertionError("compiled on help edit")):
            self.store.validate_receipt(receipt, **SCOPE)
            self.assertTrue(self.store.refresh_if_changed())
            with patch("wiki_tool.read", wraps=read) as reads:
                self.assertEqual(self.load(verification_cache=cache).lookup("signed_dispute", DAY, **SCOPE), receipt)
                reads.assert_called_once_with(manifest)
        self.assertEqual(self.build(), approved)

    def test_build_emits_candidate_and_only_reviewed_replacement_reopens_store(self):
        manifest = self.root / "release.json"
        approved = manifest.read_bytes()
        receipt = self.store.lookup("parcel_damage", DAY, **SCOPE)
        self.replace(self.page("parcel_damage.v2"), "## 关联词条", "## 关联政策")
        with patch("wiki_tool.compiler.compile_release", wraps=compile_release) as compile_candidate:
            with self.assertRaisesRegex(ValueError, "已变更"):
                self.store.validate_receipt(receipt, **SCOPE)
            compile_candidate.assert_not_called()
            self.assertFalse(self.store.refresh_if_changed())
            self.assertFalse(self.store.refresh_if_changed())
            self.assertFalse(self.store.ready)
            compile_candidate.assert_called_once_with(self.root, self.source_root)
            candidate = subprocess.check_output([sys.executable, "-B", "-m", "wiki_tool", "build",
                                                 "--source-root", str(self.source_root)], cwd=PROJECT_ROOT)
            self.assertNotEqual(candidate, approved)
            self.assertEqual(manifest.read_bytes(), approved)
            reviewed = manifest.with_suffix(".candidate")
            reviewed.write_bytes(candidate)
            reviewed.replace(manifest)
            with self.assertRaisesRegex(ValueError, "已变更"):
                self.store.lookup("parcel_damage", DAY, **SCOPE)
            self.assertTrue(self.store.refresh_if_changed())
            compile_candidate.assert_called_once_with(self.root, self.source_root)
        with self.assertRaisesRegex(ValueError, "回执已失效"):
            self.store.validate_receipt(receipt, **SCOPE)
        updated = self.store.lookup("parcel_damage", DAY, **SCOPE)
        self.assertNotEqual(updated["page_hash"], receipt["page_hash"])
        self.assertEqual(updated["sections"], receipt["sections"])

    def test_unavailable_handle_recovers_after_publication(self):
        manifest = self.root / "release.json"
        approved = manifest.read_bytes()
        manifest.unlink()
        with patch("wiki_tool.compiler.compile_release", side_effect=AssertionError("compiled without input change")):
            store = PolicyWiki(self.root, source_root=self.source_root, allow_unavailable=True)
            self.assertFalse(store.ready)
            self.assertFalse(store.refresh_if_changed())
            with self.assertRaisesRegex(ValueError, "release.json"):
                store.list_index(DAY, **SCOPE)
            manifest.write_bytes(approved)
            self.assertTrue(store.refresh_if_changed())
            self.assertIn("signed_dispute", {row["wiki_id"] for row in store.list_index(DAY, **SCOPE)})

    def test_unapproved_page_changes_fail_closed_in_live_and_new_store(self):
        receipt = self.store.lookup("parcel_damage", DAY, **SCOPE)
        page = self.page("parcel_damage.v2")
        self.replace(page, "## 关联词条", "## 关联政策")
        self.assertNotEqual(self.build(), (self.root / "release.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "发布快照"):
            self.load()
        with self.assertRaisesRegex(ValueError, "已变更"):
            self.store.list_index(DAY, **SCOPE)
        with self.assertRaises(ValueError):
            self.store.validate_receipt(receipt, **SCOPE)

    def test_changed_authoritative_section_or_missing_publication_fails_closed(self):
        receipt = self.store.lookup("pickup_packaging_damage", DAY, **SCOPE)
        self.replace(self.source_root / "policy.md", "不超过三十元", "不超过二十元")
        with self.assertRaisesRegex(ValueError, "引用来源已变更"):
            self.build()
        with self.assertRaises(ValueError):
            self.store.validate_receipt(receipt, **SCOPE)
        shutil.copyfile(SOURCE_ROOT / "policy.md", self.source_root / "policy.md")
        (self.source_root / "publication.csv").unlink()
        with self.assertRaisesRegex(ValueError, "publication.csv"):
            self.store.lookup("parcel_damage", DAY, **SCOPE)

    def test_manifest_is_deterministic_and_running_store_remains_pinned(self):
        manifest = self.root / "release.json"
        self.assertEqual(self.build(), manifest.read_bytes())
        self.assertEqual(self.build(), self.build())
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "发布快照"):
            self.store.lookup("parcel_damage", DAY, **SCOPE)
        with self.assertRaisesRegex(ValueError, "发布快照"):
            self.load()

    def test_lint_validates_yaml_status_quotes_and_novel_quantities(self):
        page = self.page("pickup_packaging_damage.v1")
        original = page.read_bytes()
        replacements = (
            ("status: ACTIVE", "status: PREVIEW", "status"),
            ("status: ACTIVE", "status: DEPRECATED", "截止日期"),
            ("status: ACTIVE", "status: DEPRECATED\nstatus: ACTIVE", "唯一"),
            ("status: ACTIVE", "status: !!python/object/apply:builtins.str [ACTIVE]", "YAML 头无效"),
            ('effective_to: "9999-12-31"', 'effective_to: "2025-12-31"', "区间无效"),
            ("\n【赔偿计算】按核验后的包装修复费用计，不超过三十元。", "\n可获赔六十元。", "未忠实保留"),
            ("## 关联词条", "额外赔偿可达六百元。\n\n## 关联词条", "金额、比例和时限"),
        )
        for before, after, message in replacements:
            with self.subTest(after=after):
                page.write_bytes(original)
                self.replace(page, before, after)
                with self.assertRaisesRegex(ValueError, message):
                    self.build()

    def test_lint_rejects_publication_version_mismatch_and_overlapping_versions(self):
        historic = self.page("parcel_damage.v1")
        self.replace(historic, "2026-06-30", "2026-07-01")
        with self.assertRaisesRegex(ValueError, "与发布表不符"):
            self.build()
        self.replace(self.source_root / "publication.csv", "2026-06-30", "2026-07-01")
        with self.assertRaisesRegex(ValueError, "生效区间重叠"):
            self.build()

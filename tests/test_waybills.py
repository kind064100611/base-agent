import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_tool.waybills import WAYBILLS_FILENAME, Waybill, read_waybills, waybill_revision


class WaybillCSVTests(unittest.TestCase):
    row = {"id": "WB-2001", "owner": "customer-alice", "status": "已投递, 待核验",
           "scanned_at": "2026-12-29T09:30:00+08:00", "stage": "delivered", "delivered_on": "2026-12-29",
           "declared_value": "true", "value_cents": "12800", "recipient_confirmed": "false"}

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def write_rows(self, *rows):
        with (self.root / WAYBILLS_FILENAME).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(Waybill.model_fields))
            writer.writeheader()
            writer.writerows(rows)

    def test_csv_preserves_false_empty_and_typed_evidence(self):
        self.write_rows(self.row, {**self.row, "id": "WB-2002", "recipient_confirmed": ""})
        records = read_waybills(self.root)
        item = records["WB-2001"]
        self.assertIs(item.recipient_confirmed, False)
        self.assertIs(records["WB-2002"].recipient_confirmed, None)
        self.assertIs(item.declared_value, True)
        self.assertEqual((item.status, item.delivered_on, item.value_cents), ("已投递, 待核验", date(2026, 12, 29), 12800))
        typed = Waybill.model_validate({**self.row, "declared_value": True, "recipient_confirmed": False, "value_cents": 12800})
        self.assertEqual(waybill_revision(item), waybill_revision(typed))

    def test_rejects_unrecognized_boolean_values(self):
        self.write_rows({**self.row, "recipient_confirmed": "no"})
        with self.assertRaisesRegex(ValueError, "recipient_confirmed.*true、false"):
            read_waybills(self.root)

    def test_rejects_duplicate_waybill_ids(self):
        self.write_rows(self.row, self.row)
        with self.assertRaisesRegex(ValueError, "运单号重复"):
            read_waybills(self.root)

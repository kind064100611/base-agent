"""仅供 RAG 索引的合成示例；不由 Agent 执行。"""


class ScanHelp:
    def scan_public_label(self, code: str) -> str:
        """演示扫码遇到无效标签时的处理示例，不查询真实物流。"""
        if not code.startswith("WB-"):
            return "标签格式不能确认，请核对样例编号；不要按丢件处理"
        return "已识别样例编号，下一步由查询接口验证状态"

"""标注工具领域服务：为意图分类模型提供训练数据标注，支持人工标注和反馈回流标注。"""
from __future__ import annotations

from datetime import date
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class LabelToolService(BaseModuleService):
    MODULE = "label_tool"
    ENTITY = "标注数据"
    OPERATION_TERM = "提交标注"
    ACTION_HOLD = None
    LIST_FIELDS = ["原始文本", "标注类别", "标注人员", "标注日期", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["原始文本", "标注类别", "标注人员"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"提交标注": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["标注日期"] = entry.get("标注日期") or date.today().strftime("%Y-%m-%d")
        entry["登记编号"] = entry.get("登记编号") or f"LABE-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, []

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """分离本模块修改和跨模块关键词同步。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
        if entry and action == "提交标注":
            self._sync_to_keywords(entry)
        return entry, msg

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        return self._run_action_core(entry_id, action)

    def _run_action_core(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "提交标注":
            entry["标注日期"] = date.today().strftime("%Y-%m-%d")
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}已提交标注"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _sync_to_keywords(self, label: dict[str, Any]) -> None:
        """已确认的标注数据自动同步生成关键词条目。"""
        category = label.get("标注类别", "")
        text = label.get("原始文本", "")
        if not category or not text:
            return
        with store.edit("keyword_lib"):
            kw_rows = store.rows("keyword_lib")
            kw_id = max((int(row.get("id", 0)) for row in kw_rows), default=0) + 1
            kw_rows.append({
                "id": kw_id,
                "关键词": text[:50],
                "所属类别": category,
                "匹配权重": "1.0",
                "添加日期": date.today().strftime("%Y-%m-%d"),
                "导入批次": f"标注同步 LABE-{label['id']:04d}",
                "权重调整记录": [],
                "登记编号": f"KEYW-{kw_id:04d}",
                "负责人": label.get("标注人员", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"从标注数据自动生成 LABE-{label['id']:04d}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })

    def get_training_dataset(self) -> list[dict[str, str]]:
        dataset: list[dict[str, str]] = []
        for row in store.rows(self.MODULE):
            if row.get("status") == "已确认":
                dataset.append({
                    "text": row.get("原始文本", ""),
                    "label": row.get("标注类别", ""),
                })
        for row in store.rows("human_review"):
            if row.get("status") == "已确认":
                orig = row.get("原预测分类", "")
                human = row.get("人工判定", "")
                if orig != human:
                    dataset.append({"text": row.get("修正原因", ""), "label": human})
        return dataset

    def get_label_distribution(self) -> dict[str, int]:
        distribution: dict[str, int] = {}
        for row in store.rows(self.MODULE):
            cat = row.get("标注类别", "未分类")
            distribution[cat] = distribution.get(cat, 0) + 1
        return distribution
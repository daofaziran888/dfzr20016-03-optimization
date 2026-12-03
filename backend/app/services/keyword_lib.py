"""关键词库领域服务：为每个意图类别建立带权关键词，驱动意图预测的加权关键词通道。

规则口径：
- 只有「已确认」记录进入词库快照参与意图打分，草稿/待确认/已撤回一律不参与；
- 匹配权重必须落在管理员通过阈值配置设定的 [keyword_weight_min, keyword_weight_max] 内；
- 同类别同关键词的词库记录视为同一份词条，重复导入（含重复登记）只允许保留一条生效权重；
- 调权只影响新词库快照生效之后的预测，已落库预测的命中回执保持冻结；
- 撤回只改变记录自身状态，不影响同文的独立人工标注样本资格。
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.services.keyword_snapshot import weight_bounds
from app.store import store


class KeywordLibService(BaseModuleService):
    MODULE = "keyword_lib"
    ENTITY = "关键词"
    OPERATION_TERM = "添加关键词"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "关键词", "所属类别", "匹配权重", "添加日期", "导入批次", "权重调整记录",
        "登记编号", "负责人", "生效版本", "备注说明",
    ]
    REQUIRED_FIELDS = ["关键词", "所属类别", "匹配权重"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {
        "添加关键词": "已确认", "提交确认": "待确认",
        "撤回记录": "已撤回", "调整权重": "已确认",
    }
    NEGATIVE_ACTIONS = ["撤回记录"]
    # 非撤回状态的同文记录视为同一份词条，重复导入只能增加一次匹配权重。
    ACTIVE_STATUSES = ("草稿", "待确认", "已确认")

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        try:
            weight = float(values.get("匹配权重", 0))
        except (ValueError, TypeError):
            return None, ["匹配权重需为数值"]
        weight_min, weight_max = weight_bounds()
        if not (weight_min <= weight <= weight_max):
            return None, [
                f"匹配权重需在管理员设定的评分范围[{weight_min}, {weight_max}]内"
            ]
        keyword = str(values.get("关键词", "")).strip()
        category = str(values.get("所属类别", "")).strip()
        rows = store.rows(self.MODULE)
        duplicate = next(
            (row for row in rows
             if row.get("关键词") == keyword
             and row.get("所属类别") == category
             and row.get("status") in self.ACTIVE_STATUSES),
            None,
        )
        if duplicate is not None:
            return None, [
                f"同文词条已存在（登记编号{duplicate.get('登记编号')}，状态{duplicate.get('status')}），"
                "重复导入只能增加一次匹配权重，请在原记录上调整权重"
            ]
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["匹配权重"] = str(weight)
        entry["添加日期"] = entry.get("添加日期") or date.today().strftime("%Y-%m-%d")
        entry["导入批次"] = entry.get("导入批次") or "手工登记"
        entry["权重调整记录"] = entry.get("权重调整记录") or []
        entry["登记编号"] = entry.get("登记编号") or f"KEYW-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, []

    def adjust_weight(
        self, entry_id: int, new_weight: float, reason: str = ""
    ) -> tuple[dict[str, Any] | None, str]:
        """管理员调整已确认词条权重；产生新快照版本，旧预测回执不变。"""
        try:
            new_weight = float(new_weight)
        except (ValueError, TypeError):
            return None, "匹配权重需为数值"
        weight_min, weight_max = weight_bounds()
        if not (weight_min <= new_weight <= weight_max):
            return None, f"匹配权重需在管理员设定的评分范围[{weight_min}, {weight_max}]内"
        with store.edit(self.MODULE):
            entry = store.find(self.MODULE, entry_id)
            if entry is None:
                return None, f"{self.ENTITY} {entry_id} 不存在或已归档"
            if entry.get("status") != "已确认":
                return None, f"仅已确认的关键词可调整权重，当前状态为{entry.get('status')}"
            old_weight = entry.get("匹配权重")
            entry["匹配权重"] = str(new_weight)
            history = entry.get("权重调整记录") or []
            history.append({
                "时间": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "原权重": old_weight,
                "新权重": new_weight,
                "调整原因": reason or "管理员调权",
            })
            entry["权重调整记录"] = history
            entry["pending"] = False
            return entry, (
                f"关键词「{entry.get('关键词')}」权重已由{old_weight}调整为{new_weight}，"
                "仅影响新词库生效后的预测"
            )

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        # 调权需要携带新权重，走 adjust_weight 专用入口；动作接口给出口径提示。
        if action == "调整权重":
            return None, "请通过权重调整入口提交新的匹配权重"
        return super()._run_action(entry_id, action)

    def get_category_keywords(self, category_name: str) -> list[str]:
        """获取指定类别的所有已确认关键词。"""
        return [
            row.get("关键词", "")
            for row in store.rows(self.MODULE)
            if row.get("status") == "已确认"
            and row.get("所属类别") == category_name
            and row.get("关键词")
        ]

    def get_all_keywords_map(self) -> dict[str, list[str]]:
        """获取所有类别→关键词列表的映射。"""
        mapping: dict[str, list[str]] = {}
        for row in store.rows(self.MODULE):
            if row.get("status") == "已确认":
                cat = row.get("所属类别", "")
                kw = row.get("关键词", "")
                if cat and kw:
                    mapping.setdefault(cat, []).append(kw)
        return mapping

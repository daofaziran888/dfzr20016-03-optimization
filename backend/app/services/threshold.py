"""阈值配置领域服务：管理意图预测置信度阈值、SLA时效限制等动态可调参数，配置变更影响分类精度和流程路由。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class ThresholdService(BaseModuleService):
    MODULE = "threshold"
    ENTITY = "配置参数"
    OPERATION_TERM = "更新阈值"
    ACTION_HOLD = None
    LIST_FIELDS = ["参数名称", "当前阈值", "生效时间", "调整原因", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["参数名称", "当前阈值", "生效时间"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"更新阈值": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    VALID_PARAMS = ["min_confidence", "confidence_margin", "sla_first_response", "sla_resolution",
                    "max_batch_size", "quality_sample_rate",
                    "keyword_weight_min", "keyword_weight_max"]

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing

        param_name = str(values.get("参数名称", ""))
        if param_name not in self.VALID_PARAMS:
            return None, [f"参数名称需为: {', '.join(self.VALID_PARAMS)}"]

        try:
            float(values.get("当前阈值", 0))
        except (ValueError, TypeError):
            return None, ["当前阈值需为数值"]

        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["生效时间"] = entry.get("生效时间") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry["登记编号"] = entry.get("登记编号") or f"THRE-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, []

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "更新阈值":
            # 先撤回同参数名的其他已确认配置
            param_name = entry.get("参数名称", "")
            for row in store.rows(self.MODULE):
                if (row.get("id") != entry_id
                        and row.get("参数名称") == param_name
                        and row.get("status") == "已确认"):
                    row["status"] = "已撤回"
                    row["pending"] = False

            entry["生效时间"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}「{param_name}」已更新为{entry.get('当前阈值')}"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def get_effective_threshold(self, param_name: str) -> float | None:
        """获取当前已确认参数的有效阈值值。"""
        for row in store.rows(self.MODULE):
            if row.get("参数名称") == param_name and row.get("status") == "已确认":
                try:
                    return float(row.get("当前阈值", 0))
                except (ValueError, TypeError):
                    return None
        return None

    def get_all_thresholds(self) -> dict[str, Any]:
        """获取所有当前有效的参数阈值。"""
        thresholds: dict[str, Any] = {}
        for param in self.VALID_PARAMS:
            value = self.get_effective_threshold(param)
            if value is not None:
                thresholds[param] = value
        return thresholds
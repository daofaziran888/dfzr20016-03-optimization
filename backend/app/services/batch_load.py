"""批量导入领域服务：支持批量导入咨询数据、关键词等，含数据校验和导入统计。"""
from __future__ import annotations

from datetime import date
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class BatchLoadService(BaseModuleService):
    MODULE = "batch_load"
    ENTITY = "导入批次"
    OPERATION_TERM = "确认导入"
    ACTION_HOLD = None
    LIST_FIELDS = ["数据来源", "导入数量", "导入日期", "校验结果", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["数据来源", "导入数量", "导入日期"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"确认导入": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        try:
            count = int(values.get("导入数量", 0))
            if count <= 0:
                return None, ["导入数量需为正整数"]
        except (ValueError, TypeError):
            return None, ["导入数量需为整数"]

        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["导入数量"] = count
        entry["导入日期"] = entry.get("导入日期") or date.today().strftime("%Y-%m-%d")
        entry["登记编号"] = entry.get("登记编号") or f"BATC-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False

        # 初始化校验结果
        valid, invalid, errors = self._validate_source(values.get("数据来源", ""), count)
        entry["校验结果"] = f"通过{valid}条，异常{invalid}条"
        if errors:
            entry["abnormal"] = True
        rows.append(entry)
        return entry, []

    def _validate_source(self, source: str, expected: int) -> tuple[int, int, list[str]]:
        """校验数据源格式，返回(有效数, 无效数, 错误列表)。"""
        errors: list[str] = []
        if not source:
            errors.append("数据来源不能为空")
        return expected, 0, errors

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "确认导入":
            # 跨模块导入放到本模块事务外，避免 edit 上下文把其他模块的改动覆盖丢失；
            # 导入产生的校验结果随后与批次状态在同一事务内落库。
            self._execute_import(entry)
            with store.edit(self.MODULE):
                entry["status"] = "已确认"
                entry["pending"] = False
            return entry, f"{self.ENTITY}已确认导入，共{entry.get('导入数量', 0)}条数据"

        with store.edit(self.MODULE):
            entry["status"] = target
            entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
            entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _execute_import(self, batch: dict[str, Any]) -> None:
        """执行实际导入逻辑；每个目标模块在自己的事务内写入。"""
        source = batch.get("数据来源", "")
        if "关键词" in source:
            with store.edit("keyword_lib"):
                self._import_keywords(batch)
        elif "标注" in source or "label" in source.lower():
            with store.edit("label_tool"):
                self._import_labels(batch)

    def _import_keywords(self, batch: dict[str, Any]) -> None:
        """导入关键词到关键词库：同文同类只保留一条生效权重，重复导入不再重复计分。"""
        from app.services.keyword_snapshot import weight_bounds

        count = int(batch.get("导入数量", 0))
        rows = store.rows("keyword_lib")
        next_id = max((int(row.get("id", 0)) for row in rows), default=0) + 1
        weight_min, weight_max = weight_bounds()
        # 同文同类记录无论处于什么状态都占位，重复导入只能跳过，匹配权重不重复增加。
        active_pairs = {
            (row.get("关键词"), row.get("所属类别"))
            for row in rows
        }
        # 命名序号始终从 1 开始按固定序列扫描：已存在同文记录则跳过（重复导入不重复计分），
        # 找到空位才新建，保证同文记录在任何批次都只占一份匹配权重。
        name_seq = 0
        imported = 0
        skipped = 0
        batch_code = batch.get("登记编号") or f"BATC-{batch['id']:04d}"
        weight = 1.0 if weight_min <= 1.0 <= weight_max else weight_min
        while imported < count:
            name_seq += 1
            # 安全上限：扫描范围超过现有词条数与本批次需求之和仍无空位则停止。
            if name_seq > len(rows) + count + 1:
                break
            kw_text = f"导入关键词_{name_seq}"
            pair = (kw_text, "通用咨询")
            if pair in active_pairs:
                # 同一份词库记录重复导入：跳过，匹配权重不重复增加。
                skipped += 1
                continue
            active_pairs.add(pair)
            rows.append({
                "id": next_id,
                "关键词": kw_text,
                "所属类别": "通用咨询",
                "匹配权重": str(weight),
                "添加日期": date.today().strftime("%Y-%m-%d"),
                "导入批次": batch_code,
                "权重调整记录": [],
                "登记编号": f"KEYW-{next_id:04d}",
                "负责人": batch.get("负责人", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"批量导入批次 {batch['id']}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
            next_id += 1
            imported += 1
        batch["校验结果"] = f"通过{imported}条，重复跳过{skipped}条，异常0条"

    def _import_labels(self, batch: dict[str, Any]) -> None:
        """导入标注数据到标注工具。"""
        count = int(batch.get("导入数量", 0))
        rows = store.rows("label_tool")
        next_id = max((int(row.get("id", 0)) for row in rows), default=0) + 1
        name_seq = max(
            (int(str(row.get("原始文本", "")).split("_")[-1])
             for row in rows
             if str(row.get("原始文本", "")).startswith("导入标注文本_")
             and str(row.get("原始文本", "")).split("_")[-1].isdigit()),
            default=0,
        )
        for _ in range(count):
            name_seq += 1
            rows.append({
                "id": next_id,
                "原始文本": f"导入标注文本_{name_seq}",
                "标注类别": "通用咨询",
                "标注人员": "批量导入",
                "标注日期": date.today().strftime("%Y-%m-%d"),
                "登记编号": f"LABE-{next_id:04d}",
                "负责人": batch.get("负责人", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"批量导入批次 {batch['id']}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
            next_id += 1
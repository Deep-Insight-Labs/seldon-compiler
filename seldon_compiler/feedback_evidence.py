"""Idempotent numeric feedback evidence; async persistence is supplied by the worker."""

from .constraint_feedback import binding_records, target_block
from .selection import role_matched_best
from .task_metrics import metric_spec


class FeedbackEvidence:
    def __init__(self, spec, preferences, reference, history, section, persist):
        self.spec, self.preferences = spec, preferences
        self.reference, self.history = reference, history
        self.section, self.persist = section, persist
        self.parents = {}

    async def parent_measured(self, parent, training, development, round_index, parent_index):
        key = f"{round_index}:{parent_index}"
        self.parents[key] = (training, development)
        self.section["records"][key + ":parent"] = binding_records(
            training, development, None, self.reference, self.preferences, self.spec.evaluation
        )
        await self.persist(self.section)

    async def child_measured(self, parent, child, measurement, round_index, parent_index):
        key = f"{round_index}:{parent_index}"
        training, development = self.parents[key]
        reference_development = role_matched_best(
            m
            for m in self.history
            if m.key == self.reference.key
            and (m.task_evaluation or {}).get("role") == "development"
        ).get(self.reference.key)
        self.section["records"][key + ":" + child.digest] = binding_records(
            training,
            development,
            measurement,
            self.reference,
            self.preferences,
            self.spec.evaluation,
            reference_development=reference_development,
        )
        await self.persist(self.section)

    def guidance(self, round_index, parent_index):
        training, _ = self.parents[f"{round_index}:{parent_index}"]
        return {
            "target": target_block(
                training, self.reference, self.preferences, self.spec.evaluation
            ),
            "round_index": round_index,
            "parent_index": parent_index,
        }


def new_section(evaluation):
    return {"objective_family": metric_spec(evaluation.metric).family, "records": {}}


def binding_summary(section):
    records = [r for entries in section["records"].values() for r in entries]
    return {
        "objective_family": section["objective_family"],
        "binding": any(r["binding"] for r in records),
        "parents": sum(
            any(r["kind"] == "parent" for r in entries) for entries in section["records"].values()
        ),
        "children": sum(
            any(r["kind"] == "child" for r in entries) for entries in section["records"].values()
        ),
    }

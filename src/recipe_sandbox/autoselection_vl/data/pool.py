from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from recipe_sandbox.schema.io import sample_from_dict

from .records import load_records


@dataclass
class FixedPool:
    records: dict
    samples: list

    @classmethod
    def from_config(cls, config):
        """Build ordered canonical views without changing the source records."""
        records, samples = {}, []
        for source, record in load_records(config):
            sample_id = record["id"]
            if (
                not isinstance(sample_id, str)
                or not sample_id.strip()
                or sample_id != sample_id.strip()
            ):
                raise ValueError("Expected a nonempty, trimmed sample ID")
            if sample_id in records:
                raise ValueError(f"Duplicate ID: {sample_id}")
            records[sample_id] = record
            samples.append(
                sample_from_dict(
                    {
                        "sample_id": sample_id,
                        "source_name": source,
                        "messages": deepcopy(record["messages"]),
                        "target": {
                            "text": record.get("solution") or "",
                            "structured": {
                                k: deepcopy(record[k])
                                for k in ("solution", "verifier_type", "choice_options")
                                if k in record
                            },
                        },
                    }
                )
            )
        return cls(records, samples)

    def retain(self, sample_ids):
        """Restrict both sample views to the same set of valid IDs."""
        wanted = set(sample_ids)
        self.samples = [s for s in self.samples if s.sample_id in wanted]
        self.records = {s.sample_id: self.records[s.sample_id] for s in self.samples}

    def materialize(self, ids, destination):
        """Write original records in the requested order without duplicate IDs."""
        ids = list(ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate IDs")
        records = [self.records[sample_id] for sample_id in ids]
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join((json.dumps(r, ensure_ascii=False) + "\n" for r in records)), encoding="utf-8"
        )
        return path

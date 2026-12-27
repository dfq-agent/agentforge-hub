from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


NodeKind = Literal[
    "pii_guard",
    "rag_lookup",
    "case_cluster",
    "prompt_transform",
    "eval_gate",
    "feishu_notify",
    "sql_aggregate",
    "custom_tool",
]


class WorkflowNodeSpec(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    kind: NodeKind
    name: str = Field(..., min_length=1, max_length=120)
    depends_on: List[str] = Field(default_factory=list)
    config: Dict[str, Any] = Field(default_factory=dict)
    max_retries: int = Field(default=2, ge=0, le=5)
    timeout_ms: int = Field(default=5000, ge=100, le=60000)


class WorkflowSpec(BaseModel):
    """Coze / Dify compatible declarative YAML/JSON workflow specification."""

    name: str = Field(..., min_length=1, max_length=80)
    version: str = Field(default="1.0.0")
    description: str = Field(default="")
    domain: str = Field(default="general")
    max_steps: int = Field(default=12, ge=1, le=50)
    nodes: List[WorkflowNodeSpec] = Field(..., min_length=1)

    @field_validator("nodes")
    @classmethod
    def validate_unique_ids(cls, nodes: List[WorkflowNodeSpec]) -> List[WorkflowNodeSpec]:
        seen = set()
        for n in nodes:
            if n.id in seen:
                raise ValueError(f"Duplicate node id detected: {n.id}")
            seen.add(n.id)
        return nodes

    def topological_order(self) -> List[WorkflowNodeSpec]:
        """Validate DAG references and compute topological execution order via Kahn's algorithm."""
        node_map = {n.id: n for n in self.nodes}
        in_degree: Dict[str, int] = {n.id: 0 for n in self.nodes}
        adj: Dict[str, List[str]] = {n.id: [] for n in self.nodes}

        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in node_map:
                    raise ValueError(f"Node '{node.id}' depends on unknown node '{dep}'")
                adj[dep].append(node.id)
                in_degree[node.id] += 1

        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        ordered: List[WorkflowNodeSpec] = []

        while queue:
            curr = queue.popleft()
            ordered.append(node_map[curr])
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(self.nodes):
            raise ValueError(f"Workflow '{self.name}' contains a cyclic dependency (DAG violation)")

        return ordered


def load_workflow_yaml(file_path: str | Path) -> WorkflowSpec:
    raw = yaml.safe_load(Path(file_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Workflow YAML root must be a mapping")
    spec = WorkflowSpec.model_validate(raw)
    spec.topological_order()
    return spec

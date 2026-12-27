export interface WorkflowNode {
  id: string;
  kind: string;
  name: string;
  depends_on: string[];
}

export interface WorkflowInfo {
  name: string;
  version: string;
  domain: string;
  description: string;
  node_count: number;
  nodes: WorkflowNode[];
}

export interface EvalRunRecord {
  eval_id: string;
  suite_name: string;
  version_tag: string;
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  p50_ms: number;
  p95_ms: number;
}

export interface DashboardResponse {
  summary: {
    workflows_count: number;
    total_runs: number;
    succeeded_runs: number;
    blocked_runs: number;
    audit_events: number;
    cache: {
      backend: string;
      hits: number;
      misses: number;
      hit_rate: number;
      entries: number;
    };
  };
  recent_runs: Array<{
    run_id: string;
    workflow_name: string;
    status: string;
    duration_ms: number;
    created_at: string;
  }>;
  recent_evals: EvalRunRecord[];
  recent_audits: Array<{
    id: number;
    event_type: string;
    target: string;
    pii_redacted_count: number;
    blocked: boolean;
    created_at: string;
  }>;
}

const API_BASE = '';

export async function fetchWorkflows(): Promise<WorkflowInfo[]> {
  const res = await fetch(`${API_BASE}/api/workflows`);
  if (!res.ok) throw new Error('Failed to load workflows');
  const data = await res.json();
  return data.workflows || [];
}

export async function fetchDashboard(): Promise<DashboardResponse> {
  const res = await fetch(`${API_BASE}/api/metrics/dashboard`);
  if (!res.ok) throw new Error('Failed to load dashboard metrics');
  return res.json();
}

export async function triggerDemoEval(): Promise<{
  baseline: EvalRunRecord;
  candidate: EvalRunRecord;
  comparison: {
    pass_rate_delta: number;
    gained_cases: string[];
    regressed_cases: string[];
    release_gate_passed: boolean;
  };
}> {
  const res = await fetch(`${API_BASE}/api/evals/demo-run`, { method: 'POST' });
  if (!res.ok) throw new Error('Failed to trigger eval run');
  return res.json();
}

export async function runWorkflowApi(
  workflowName: string,
  input: Record<string, unknown>
): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/api/workflows/${workflowName}/run`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ input }),
  });
  if (!res.ok) throw new Error('Workflow execution failed');
  return res.json();
}

import React, { useEffect, useState } from 'react';
import {
  fetchDashboard,
  fetchWorkflows,
  runWorkflowApi,
  triggerDemoEval,
  type DashboardResponse,
  type WorkflowInfo,
} from './api';
import { EvalCharts } from './components/EvalCharts';

type TabKey = 'workflows' | 'evals' | 'audits';

export default function App() {
  const [tab, setTab] = useState<TabKey>('workflows');
  const [workflows, setWorkflows] = useState<WorkflowInfo[]>([]);
  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [selectedWf, setSelectedWf] = useState<string>('apa_case_triage');
  const [queryText, setQueryText] = useState<string>('地库反光车位线漏检怎么回流，联系手机 13800001234');
  const [runOutput, setRunOutput] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string>('');

  const reloadAll = async () => {
    try {
      const [wfs, dash] = await Promise.all([fetchWorkflows(), fetchDashboard()]);
      setWorkflows(wfs);
      setDashboard(dash);
    } catch {
      setStatusMsg('提示：当前未连接后端 FastAPI（http://127.0.0.1:8000），已展示离线演示视图。');
    }
  };

  useEffect(() => {
    reloadAll();
  }, []);

  const handleRunWorkflow = async () => {
    setLoading(true);
    setStatusMsg('');
    try {
      const payload =
        selectedWf === 'apa_case_triage'
          ? {
              query: queryText,
              cases: [
                {
                  case_id: 'APA-01',
                  title: '地库强反光车位线漏检',
                  description: '环氧地坪反光导致视觉车位线检测漂移',
                  severity: 'P1',
                  module: 'apa',
                },
                {
                  case_id: 'APA-02',
                  title: '窄车位揉库超过 4 次',
                  description: '垂直窄车位泊入轨迹规划来回揉库',
                  severity: 'P0',
                  module: 'apa',
                },
              ],
            }
          : selectedWf === 'finance_feishu_sync'
            ? {
                text: queryText,
                rows: [
                  { department: 'APA研发', amount: 4200 },
                  { department: '平台工程', amount: 3150 },
                ],
              }
            : { query: queryText };

      const res = await runWorkflowApi(selectedWf, payload);
      setRunOutput(JSON.stringify(res, null, 2));
      setStatusMsg(`工作流 ${selectedWf} 执行完成（状态：${String(res.status || 'ok')}）`);
      await reloadAll();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : '执行失败');
    } finally {
      setLoading(false);
    }
  };

  const handleRunEval = async () => {
    setLoading(true);
    try {
      const res = await triggerDemoEval();
      setStatusMsg(
        `版本回归对比完成：Pass Rate Delta = ${(res.comparison.pass_rate_delta * 100).toFixed(1)}%，发布门禁：${
          res.comparison.release_gate_passed ? 'PASS' : 'BLOCKED'
        }`
      );
      await reloadAll();
    } catch {
      setStatusMsg('请先启动 FastAPI 后端：uvicorn agentforge.main:app --reload');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>AgentForge-Hub</h1>
          <p>Multi-Agent DAG Workflow · Hybrid RAG · Regression Eval & Feishu Compliance Gateway</p>
        </div>
        <div className="tabs">
          <button
            className={tab === 'workflows' ? 'tab active' : 'tab'}
            onClick={() => setTab('workflows')}
          >
            DAG 工作流运行台
          </button>
          <button
            className={tab === 'evals' ? 'tab active' : 'tab'}
            onClick={() => setTab('evals')}
          >
            回归评测与 ECharts 看板
          </button>
          <button
            className={tab === 'audits' ? 'tab active' : 'tab'}
            onClick={() => setTab('audits')}
          >
            脱敏与合规审计日志
          </button>
        </div>
      </header>

      <section className="metrics">
        <div className="card">
          <span>已加载工作流</span>
          <strong>{dashboard?.summary.workflows_count ?? 3}</strong>
        </div>
        <div className="card">
          <span>累计执行次数</span>
          <strong>{dashboard?.summary.total_runs ?? 0}</strong>
        </div>
        <div className="card">
          <span>缓存后端 / 命中率</span>
          <strong>
            {dashboard?.summary.cache.backend ?? 'memory_lru_ttl'} ·{' '}
            {((dashboard?.summary.cache.hit_rate ?? 0) * 100).toFixed(0)}%
          </strong>
        </div>
        <div className="card">
          <span>安全拦截 / 审计条数</span>
          <strong>
            {dashboard?.summary.blocked_runs ?? 0} / {dashboard?.summary.audit_events ?? 0}
          </strong>
        </div>
      </section>

      {statusMsg && <div className="banner">{statusMsg}</div>}

      {tab === 'workflows' && (
        <main className="panel">
          <div className="controls">
            <select value={selectedWf} onChange={(e) => setSelectedWf(e.target.value)}>
              {(workflows.length > 0
                ? workflows
                : [
                    { name: 'apa_case_triage', description: 'APA 问题聚类与周报汇总', version: '1.0', domain: 'apa', node_count: 5, nodes: [] },
                    { name: 'finance_feishu_sync', description: '财务脱敏与飞书审批流', version: '1.0', domain: 'finance', node_count: 5, nodes: [] },
                    { name: 'otp_regression_gate', description: 'OTF-OTP 回归门禁', version: '1.0', domain: 'testing', node_count: 4, nodes: [] },
                  ]
              ).map((wf) => (
                <option key={wf.name} value={wf.name}>
                  {wf.name} — {wf.description}
                </option>
              ))}
            </select>
            <input
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="输入业务查询、日志或测试提示..."
            />
            <button disabled={loading} onClick={handleRunWorkflow} className="primary">
              {loading ? '执行中...' : '运行工作流'}
            </button>
          </div>
          {runOutput && <pre className="output">{runOutput}</pre>}
        </main>
      )}

      {tab === 'evals' && (
        <main className="panel">
          <div className="panel-head">
            <h2>版本对照回归评测（Pass Rate & P95 Latency）</h2>
            <button disabled={loading} onClick={handleRunEval} className="primary">
              {loading ? '评测中...' : '执行 v1 vs v2 回归对比'}
            </button>
          </div>
          <EvalCharts evals={dashboard?.recent_evals || []} />
        </main>
      )}

      {tab === 'audits' && (
        <main className="panel">
          <h2>PII 脱敏与提示注入拦截审计记录</h2>
          <table className="audit-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>事件类型</th>
                <th>目标</th>
                <th>脱敏字段数</th>
                <th>是否阻断</th>
                <th>时间</th>
              </tr>
            </thead>
            <tbody>
              {(dashboard?.recent_audits || []).map((a) => (
                <tr key={a.id}>
                  <td>{a.id}</td>
                  <td>{a.event_type}</td>
                  <td>{a.target}</td>
                  <td>{a.pii_redacted_count}</td>
                  <td>{a.blocked ? 'BLOCKED' : 'ALLOW'}</td>
                  <td>{a.created_at}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </main>
      )}
    </div>
  );
}

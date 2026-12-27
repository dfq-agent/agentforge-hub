import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
import type { EvalRunRecord } from '../api';

interface EvalChartsProps {
  evals: EvalRunRecord[];
}

export const EvalCharts: React.FC<EvalChartsProps> = ({ evals }) => {
  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!chartRef.current) return;
    const chart = echarts.init(chartRef.current);

    const rows =
      evals.length > 0
        ? evals.slice(0, 6).reverse()
        : [
            {
              eval_id: 'demo-1',
              suite_name: 'core_rag_regression',
              version_tag: 'v1-vector-only',
              total_cases: 60,
              passed_cases: 51,
              pass_rate: 0.85,
              p50_ms: 1.4,
              p95_ms: 2.8,
            },
            {
              eval_id: 'demo-2',
              suite_name: 'core_rag_regression',
              version_tag: 'v2-hybrid-rrf',
              total_cases: 60,
              passed_cases: 58,
              pass_rate: 0.967,
              p50_ms: 1.1,
              p95_ms: 2.1,
            },
          ];

    chart.setOption({
      tooltip: { trigger: 'axis' },
      legend: { data: ['Pass Rate (%)', 'P95 Latency (ms)'], bottom: 0 },
      grid: { left: 48, right: 48, top: 28, bottom: 42 },
      xAxis: {
        type: 'category',
        data: rows.map((r) => r.version_tag),
      },
      yAxis: [
        { type: 'value', name: 'Pass Rate %', min: 0, max: 100 },
        { type: 'value', name: 'P95 (ms)', min: 0 },
      ],
      series: [
        {
          name: 'Pass Rate (%)',
          type: 'bar',
          barMaxWidth: 36,
          itemStyle: { color: '#0f766e', borderRadius: [6, 6, 0, 0] },
          data: rows.map((r) => Number((r.pass_rate * 100).toFixed(1))),
        },
        {
          name: 'P95 Latency (ms)',
          type: 'line',
          yAxisIndex: 1,
          smooth: true,
          itemStyle: { color: '#d97706' },
          data: rows.map((r) => r.p95_ms),
        },
      ],
    });

    const handleResize = () => chart.resize();
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      chart.dispose();
    };
  }, [evals]);

  return <div ref={chartRef} style={{ width: '100%', height: 280 }} />;
};

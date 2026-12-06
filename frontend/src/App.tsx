import { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { motion } from 'motion/react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Globe,
  Layers,
  Play,
  ShieldCheck,
  Sparkles,
  Target,
  Upload,
  XCircle,
} from 'lucide-react';
import { HeroSection } from '@/components/ui/hero-section';
import { SpotlightCard } from '@/components/ui/spotlight-card';

type TabId = 'overview' | 'studio' | 'boundary' | 'pilot' | 'probe';

interface SummaryRow {
  model_id: string;
  scope: string;
  n_families: number;
  baseline_acc: number;
  intervention_sensitivity: number;
  nuisance_invariance: number;
  twin_consistency_score: number;
  causal_perception_reliability: number;
  prior_bias_rate: number;
  cpr_ci95: [number, number];
}

const SUBTASKS: Record<string, string[]> = {
  topology: ['gap_vs_connected', 'intersection_vs_nearmiss', 'enclosure_check'],
  charts: ['legend_swap', 'truncated_axis', 'close_bars'],
};

export default function App() {
  const workspaceRef = useRef<HTMLElement | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [modelId, setModelId] = useState<string>('gemini-3.5-flash-lite');
  const [customModel, setCustomModel] = useState<string>('');
  const [apiKey, setApiKey] = useState<string>('');
  const [health, setHealth] = useState<any>(null);
  const [overview, setOverview] = useState<any>(null);
  const [scopeFilter, setScopeFilter] = useState<string>('all');
  const [selectedFamilyId, setSelectedFamilyId] = useState<string>('');

  // Studio state
  const [domain, setDomain] = useState<'topology' | 'charts'>('topology');
  const [subtask, setSubtask] = useState<string>('gap_vs_connected');
  const [seed, setSeed] = useState<number>(101);
  const [connected, setConnected] = useState<boolean>(false);
  const [gapPx, setGapPx] = useState<number>(5.0);
  const [clearancePx, setClearancePx] = useState<number>(4.5);
  const [closedRing, setClosedRing] = useState<boolean>(false);
  const [gapDeg, setGapDeg] = useState<number>(20);
  const [distractors, setDistractors] = useState<number>(2);
  const [barGapDelta, setBarGapDelta] = useState<number>(8.0);
  const [clutter, setClutter] = useState<number>(0.4);
  const [yMin, setYMin] = useState<number>(72);
  const [isDouble, setIsDouble] = useState<boolean>(false);
  const [barDelta, setBarDelta] = useState<number>(5.0);
  const [studioData, setStudioData] = useState<any>(null);
  const [studioLoading, setStudioLoading] = useState<boolean>(false);
  const [evalLoading, setEvalLoading] = useState<boolean>(false);
  const [evidenceLoading, setEvidenceLoading] = useState<boolean>(false);
  const [showGtOverlay, setShowGtOverlay] = useState<boolean>(true);
  const [evalError, setEvalError] = useState<string>('');

  // 1D Hunt state
  const [huntDomain, setHuntDomain] = useState<'topology' | 'charts'>('topology');
  const [huntTau, setHuntTau] = useState<number>(0.8);
  const [huntRes, setHuntRes] = useState<any>(null);
  const [huntLoading, setHuntLoading] = useState<boolean>(false);

  // Pilot filter
  const [pilotFilterModel, setPilotFilterModel] = useState<string>('All');
  const [pilotFilterOutcome, setPilotFilterOutcome] = useState<string>('All');

  // Custom probe
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPreview, setUploadPreview] = useState<string>('');
  const [probeQuestion, setProbeQuestion] = useState<string>(
    'Looking carefully at the image, answer strictly using one of the allowed choices.',
  );
  const [probeChoices, setProbeChoices] = useState<string>('Yes, No');
  const [probeGt, setProbeGt] = useState<string>('');
  const [probeRes, setProbeRes] = useState<any>(null);
  const [probeLoading, setProbeLoading] = useState<boolean>(false);

  const effectiveModel = modelId === '__custom__' ? customModel.trim() || 'gemini-3.5-flash-lite' : modelId;

  useEffect(() => {
    fetch('/api/health').then((r) => r.json()).then(setHealth).catch(() => {});
    fetch('/api/overview')
      .then((r) => r.json())
      .then((d) => {
        setOverview(d);
        const fams = d?.manifest?.families || [];
        if (fams.length > 0) setSelectedFamilyId(fams[0].family_id);
      })
      .catch(() => {});
  }, []);

  const currentStudioParams = () => {
    if (subtask === 'gap_vs_connected') {
      return { connected, gap_px: gapPx, distractor_count: distractors };
    }
    if (subtask === 'intersection_vs_nearmiss') {
      return { intersect: connected, clearance_px: clearancePx, distractor_count: distractors };
    }
    if (subtask === 'enclosure_check') {
      return { closed: closedRing, gap_deg: gapDeg };
    }
    if (subtask === 'legend_swap') {
      return { bar_gap_delta: barGapDelta, clutter_level: clutter, target_cat: 'Q3' };
    }
    if (subtask === 'truncated_axis') {
      return { is_double_or_more: isDouble, y_min: yMin };
    }
    return { delta: barDelta, clutter_level: clutter };
  };

  const generateLiveTriplet = async () => {
    setStudioLoading(true);
    setEvalError('');
    try {
      const resp = await fetch('/api/live-triplet', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ domain, subtask, seed, params: currentStudioParams() }),
      });
      const data = await resp.json();
      setStudioData(data);
    } catch (e: any) {
      setEvalError(String(e));
    } finally {
      setStudioLoading(false);
    }
  };

  useEffect(() => {
    const t = setTimeout(() => {
      generateLiveTriplet();
    }, 180);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [domain, subtask, seed, connected, gapPx, clearancePx, closedRing, gapDeg, distractors, barGapDelta, clutter, yMin, isDouble, barDelta]);

  const queryLiveTriplet = async () => {
    setEvalLoading(true);
    setEvalError('');
    try {
      const resp = await fetch('/api/eval-triplet', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain,
          subtask,
          seed,
          params: currentStudioParams(),
          model_id: effectiveModel,
          api_key: apiKey || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Evaluation failed');
      setStudioData(data);
    } catch (e: any) {
      setEvalError(e.message || String(e));
    } finally {
      setEvalLoading(false);
    }
  };

  const verifyVisualEvidence = async () => {
    setEvidenceLoading(true);
    setEvalError('');
    try {
      const resp = await fetch('/api/eval-evidence', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain,
          subtask,
          seed,
          params: currentStudioParams(),
          model_id: effectiveModel,
          api_key: apiKey || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Evidence verification failed');
      setStudioData(data);
    } catch (e: any) {
      setEvalError(e.message || String(e));
    } finally {
      setEvidenceLoading(false);
    }
  };

  const run1DHunt = async () => {
    setHuntLoading(true);
    try {
      const resp = await fetch('/api/hunt-1d', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain: huntDomain,
          subtask: huntDomain === 'topology' ? 'gap_vs_connected' : 'close_bars',
          tau: huntTau,
          max_steps: 5,
          model_id: effectiveModel,
          api_key: apiKey || null,
        }),
      });
      const data = await resp.json();
      setHuntRes(data);
    } finally {
      setHuntLoading(false);
    }
  };

  const runCustomProbe = async () => {
    if (!uploadFile) return;
    setProbeLoading(true);
    try {
      const fd = new FormData();
      fd.append('file', uploadFile);
      fd.append('question', probeQuestion);
      fd.append('choices', probeChoices);
      fd.append('expected_gt', probeGt);
      fd.append('model_id', effectiveModel);
      fd.append('api_key', apiKey);
      const resp = await fetch('/api/probe-upload', { method: 'POST', body: fd });
      const data = await resp.json();
      setProbeRes(data);
    } finally {
      setProbeLoading(false);
    }
  };

  const handleHeroNav = (href: string) => {
    if (href === '#studio') setActiveTab('studio');
    else if (href === '#boundary') setActiveTab('boundary');
    else if (href === '#pilot') setActiveTab('pilot');
    else if (href === '#dashboard') setActiveTab('overview');
    const el = document.getElementById('lab-workspace');
    if (el) el.scrollIntoView({ behavior: 'smooth' });
  };

  const manifest = overview?.manifest || {};
  const evals = overview?.evals || {};
  const boundaries = overview?.boundaries || {};
  const heldout = overview?.heldout || [];
  const pilot = overview?.pilot || {};
  const evidenceOverview = overview?.evidence || {};
  const pilotEntries = overview?.pilot_manifest?.entries || [];

  const summaries: SummaryRow[] = evals?.summaries || [];
  const filteredSummaries = summaries.filter((s) =>
    scopeFilter === 'all' ? ['overall', 'topology', 'charts'].includes(s.scope) : s.scope === scopeFilter,
  );
  const families = manifest?.families || [];
  const selectedFam = families.find((f: any) => f.family_id === selectedFamilyId);
  const famPreds = (evals?.predictions || []).filter((p: any) => p.family_id === selectedFamilyId);

  const heroStats = [
    {
      value: `${manifest?.accepted_count ?? 23}`,
      label: `Causal Families (${(manifest?.accepted_count ?? 23) * 3} Tasks)`,
      icon: <Layers className="h-4 w-4" />,
    },
    {
      value: `${Math.round((manifest?.diversity_audit?.unique_image_ratio ?? 1) * 100)}%`,
      label: 'Unique SHA-256 Ground Truth',
      icon: <ShieldCheck className="h-4 w-4" />,
    },
    {
      value: `${pilot?.evaluated_charts ?? 15} / 15`,
      label: 'CC-BY Real OWID Charts',
      icon: <Globe className="h-4 w-4" />,
    },
  ];

  useGSAP(
    () => {
      if (typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        return;
      }
      gsap.fromTo(
        '.lab-stagger',
        { opacity: 0, y: 14 },
        { opacity: 1, y: 0, duration: 0.45, stagger: 0.06, ease: 'power3.out', clearProps: 'transform' },
      );
    },
    { scope: workspaceRef, dependencies: [activeTab] },
  );

  return (
    <div className="min-h-screen bg-slate-950 text-white">
      <HeroSection
        onNavClick={handleHeroNav}
        stats={heroStats}
      />

      {/* Main Forensics Workspace */}
      <main ref={workspaceRef} id="lab-workspace" className="mx-auto max-w-7xl px-6 py-14 sm:px-10">
        {/* Global Control Bar */}
        <div className="mb-8 flex flex-col justify-between gap-4 rounded-2xl border border-white/10 bg-white/[0.04] p-5 backdrop-blur-md lg:flex-row lg:items-center">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2 rounded-xl border border-amber-800/40 bg-amber-950/30 px-3 py-1.5 text-xs font-medium text-amber-300">
              <Cpu className="h-3.5 w-3.5" />
              Target VLM
            </div>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="rounded-xl border border-white/15 bg-slate-900 px-3.5 py-2 text-sm text-white outline-none focus:border-amber-500"
            >
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite (Live)</option>
              <option value="gemini-3.1-flash-lite">gemini-3.1-flash-lite (Live)</option>
              <option value="sim-prior-heavy">sim-prior-heavy (Offline Sim)</option>
              <option value="sim-high-res">sim-high-res (Offline Sim)</option>
              <option value="__custom__">Custom Model ID...</option>
            </select>
            {modelId === '__custom__' && (
              <input
                value={customModel}
                onChange={(e) => setCustomModel(e.target.value)}
                placeholder="e.g. gpt-4o-mini"
                className="rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm text-white outline-none focus:border-amber-500"
              />
            )}
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Optional API key override"
              className="w-56 rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm text-zinc-200 placeholder:text-zinc-500 outline-none focus:border-amber-500"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-300">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              {health?.has_env_gemini_key ? 'Live Gemini Key Active' : 'Offline/Override Mode'}
            </span>
            <span className="rounded-full border border-white/10 bg-white/5 px-3 py-1">
              Cache: {health?.cache_kb ?? 0} KB
            </span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mb-8 flex flex-wrap gap-2 border-b border-white/10 pb-4">
          {[
            { id: 'overview', label: '1. Atlas Overview (Exp 1–5)', icon: Activity },
            { id: 'studio', label: '2. Live Causal Triplet Studio', icon: FlaskConical },
            { id: 'boundary', label: '3. Adaptive Boundary & 1D Hunt', icon: Target },
            { id: 'pilot', label: '4. Real-World 15-Chart Pilot', icon: Globe },
            { id: 'probe', label: '5. Custom Image Probe', icon: Upload },
          ].map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => setActiveTab(t.id as TabId)}
                className={
                  active
                    ? 'inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-4 py-2.5 text-sm font-medium text-white shadow-lg shadow-orange-500/15'
                    : 'inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-4 py-2.5 text-sm text-zinc-300 transition hover:bg-white/[0.08] hover:text-white'
                }
              >
                <Icon className="h-4 w-4" />
                {t.label}
              </button>
            );
          })}
        </div>

        {/* TAB 1: ATLAS OVERVIEW */}
        {activeTab === 'overview' && (
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-8">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: 'Accepted Causal Families', value: manifest?.accepted_count ?? 0, sub: `${(manifest?.accepted_count ?? 0) * 3} Total Tasks` },
                { label: 'Unique SHA-256 Ratio', value: `${Math.round((manifest?.diversity_audit?.unique_image_ratio ?? 1) * 100)}%`, sub: 'Zero Duplicate Images' },
                { label: 'Validator Rejections (Exp 1)', value: (manifest?.rejected_candidates || []).length, sub: `Acceptance ${(manifest?.acceptance_rate * 100 || 0).toFixed(1)}%` },
                { label: 'Real CC-BY Pilot Charts', value: `${pilot?.evaluated_charts ?? 0} / 15`, sub: 'Verified via OWID CSV' },
              ].map((k) => (
                <SpotlightCard key={k.label} className="lab-stagger p-5">
                  <div className="text-xs font-medium tracking-wide text-zinc-400 uppercase">{k.label}</div>
                  <div className="mt-2 bg-gradient-to-r from-amber-300 via-orange-300 to-rose-300 bg-clip-text text-3xl font-light text-transparent">
                    {k.value}
                  </div>
                  <div className="mt-1 text-xs text-zinc-400">{k.sub}</div>
                </SpotlightCard>
              ))}
            </div>

            {/* Exp 2 Table */}
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-medium text-white">Experiment 2 — Causal Perception Forensics</h2>
                  <p className="text-xs text-zinc-400">TCS = Baseline A &amp; Meaningful B | CPR = Full Causal Triplet (A &amp; B &amp; C) with 95% Wilson CI</p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {['all', 'overall', 'topology', 'charts'].map((sc) => (
                    <button
                      key={sc}
                      onClick={() => setScopeFilter(sc)}
                      className={`rounded-lg px-3 py-1 text-xs capitalize ${
                        scopeFilter === sc ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'border border-white/10 text-zinc-400 hover:text-white'
                      }`}
                    >
                      {sc}
                    </button>
                  ))}
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-white/10 text-xs text-zinc-400 uppercase">
                    <tr>
                      <th className="py-3 pr-4">Model</th>
                      <th className="py-3 pr-4">Scope</th>
                      <th className="py-3 pr-4">Families</th>
                      <th className="py-3 pr-4">Baseline (A)</th>
                      <th className="py-3 pr-4">IS (B)</th>
                      <th className="py-3 pr-4">NI (C)</th>
                      <th className="py-3 pr-4">TCS (A&amp;B)</th>
                      <th className="py-3 pr-4">CPR (A&amp;B&amp;C)</th>
                      <th className="py-3">Prior Bias</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {filteredSummaries.map((s) => (
                      <tr key={`${s.model_id}-${s.scope}`} className="hover:bg-white/[0.02]">
                        <td className="py-3 pr-4 font-medium text-amber-300">{s.model_id}</td>
                        <td className="py-3 pr-4 capitalize text-zinc-300">{s.scope}</td>
                        <td className="py-3 pr-4 text-zinc-300">{s.n_families}</td>
                        <td className="py-3 pr-4">{(s.baseline_acc * 100).toFixed(1)}%</td>
                        <td className="py-3 pr-4">{(s.intervention_sensitivity * 100).toFixed(1)}%</td>
                        <td className="py-3 pr-4">{(s.nuisance_invariance * 100).toFixed(1)}%</td>
                        <td className="py-3 pr-4">{(s.twin_consistency_score * 100).toFixed(1)}%</td>
                        <td className="py-3 pr-4 font-semibold text-white">
                          {(s.causal_perception_reliability * 100).toFixed(1)}%{' '}
                          <span className="text-xs font-normal text-zinc-400">
                            [{(s.cpr_ci95[0] * 100).toFixed(0)}–{(s.cpr_ci95[1] * 100).toFixed(0)}%]
                          </span>
                        </td>
                        <td className="py-3 text-rose-300">{(s.prior_bias_rate * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-6 grid gap-6 lg:grid-cols-2">
                <img src="/outputs/atlas/causal_metrics_comparison.png" alt="Causal Metrics" className="w-full rounded-xl border border-white/10 bg-white p-1" />
                <img src="/outputs/atlas/failure_taxonomy.png" alt="Failure Taxonomy" className="w-full rounded-xl border border-white/10 bg-white p-1" />
              </div>
            </div>

            {/* Evidence Verification & Self-Reported Confidence Calibration */}
            {(evidenceOverview?.summaries || []).length > 0 && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-lg font-medium text-white">Visual Evidence Verification (EVS / EAS) &amp; Self-Reported Confidence (ECE)</h3>
                    <p className="text-xs text-zinc-400">
                      Checks whether models ground answers in the deterministic feature box rather than guessing right from wrong regions (Demo C).
                    </p>
                  </div>
                  <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] text-emerald-300">
                    {evidenceOverview.n_families} Families · {evidenceOverview.n_tasks_per_model} Tasks / Model
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="border-b border-white/10 text-xs text-zinc-400 uppercase">
                      <tr>
                        <th className="py-2 pr-4">Model</th>
                        <th className="py-2 pr-4">Answer Acc</th>
                        <th className="py-2 pr-4">EVS (Valid Region)</th>
                        <th className="py-2 pr-4">EAS (Agreed)</th>
                        <th className="py-2 pr-4">Demo C (Right/WrongEv)</th>
                        <th className="py-2 pr-4">Coverage</th>
                        <th className="py-2 pr-4">Self-Conf ECE</th>
                        <th className="py-2">Brier</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5">
                      {evidenceOverview.summaries.map((ev: any) => (
                        <tr key={ev.model_id}>
                          <td className="py-2.5 pr-4 font-medium text-amber-300">{ev.model_id}</td>
                          <td className="py-2.5 pr-4">{(ev.answer_accuracy * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 text-emerald-300">{(ev.evs * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 font-semibold text-white">{(ev.eas * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 text-rose-300">{ev.right_answer_wrong_evidence_count} ({(ev.right_answer_wrong_evidence_rate * 100).toFixed(1)}%)</td>
                          <td className="py-2.5 pr-4">{(ev.coverage * 100).toFixed(0)}%</td>
                          <td className="py-2.5 pr-4">{ev.ece !== null ? ev.ece.toFixed(3) : 'N/A'}</td>
                          <td className="py-2.5">{ev.brier_score !== null ? ev.brier_score.toFixed(3) : 'N/A'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* 4-Way Root-Cause Mechanism Separation */}
                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                  {evidenceOverview.summaries.map((ev: any) => {
                    const db = ev.diagnostic_breakdown || {};
                    return (
                      <div key={`${ev.model_id}-diag`} className="rounded-xl border border-white/10 bg-slate-900/60 p-3.5 text-xs">
                        <div className="mb-2 font-medium text-amber-300">{ev.model_id} — 4-Way Failure Separation</div>
                        <div className="flex flex-wrap gap-2 text-[11px]">
                          <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">Grounded: {db.grounded_perception ?? 0}</span>
                          <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-200">Ungrounded Guess (Demo C): {db.ungrounded_correct_guess ?? 0}</span>
                          <span className="rounded bg-violet-500/15 px-2 py-0.5 text-violet-300">Reasoning Failure: {db.reasoning_failure ?? 0}</span>
                          <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">Visual Perception: {db.visual_perception_failure ?? 0}</span>
                          <span className="rounded bg-orange-500/15 px-2 py-0.5 text-orange-300">Nuisance Drift: {db.nuisance_sensitivity ?? 0}</span>
                          <span className="rounded bg-white/10 px-2 py-0.5 text-zinc-300">Instruction/Parse: {db.instruction_following_failure ?? 0}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Exp 1 Rejections */}
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <h3 className="mb-3 text-lg font-medium">Experiment 1 — Independent Validator Rejection Audit</h3>
              <div className="space-y-2">
                {(manifest?.rejected_candidates || []).map((rc: any) => (
                  <div key={rc.family_id} className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                    <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    <div>
                      <span className="font-mono font-semibold text-rose-300">{rc.family_id}</span>: {rc.notes.join('; ')}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Saved Triplet Browser */}
            {families.length > 0 && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
                  <h3 className="text-lg font-medium">Saved Causal Triplet Browser</h3>
                  <select
                    value={selectedFamilyId}
                    onChange={(e) => setSelectedFamilyId(e.target.value)}
                    className="rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm text-white"
                  >
                    {families.map((f: any) => (
                      <option key={f.family_id} value={f.family_id}>
                        {f.family_id} ({f.domain}/{f.subtask})
                      </option>
                    ))}
                  </select>
                </div>
                {selectedFam && (
                  <>
                    <p className="mb-4 text-sm text-zinc-300">{selectedFam.baseline.question}</p>
                    <div className="grid gap-4 md:grid-cols-3">
                      {(['baseline', 'meaningful', 'nuisance'] as const).map((role) => {
                        const task = selectedFam[role];
                        const rel = '/' + task.image_path.replace(/^.*?(outputs\/)/, '$1');
                        return (
                          <div key={role} className="rounded-xl border border-white/10 bg-slate-900/70 p-3">
                            <img src={rel} alt={role} className="w-full rounded-lg bg-white" />
                            <div className="mt-2 flex items-center justify-between text-xs">
                              <span className="font-semibold capitalize text-amber-300">{role}</span>
                              <span className="rounded bg-white/10 px-2 py-0.5 font-mono">GT: {task.ground_truth}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    {famPreds.length > 0 && (
                      <div className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                        {famPreds.map((p: any) => (
                          <div key={`${p.model_id}-${p.condition}`} className="flex items-center justify-between rounded-xl border border-white/10 bg-slate-900/70 px-3 py-2 text-xs">
                            <span className="text-zinc-300">
                              <b>{p.model_id}</b> · {p.condition}
                            </span>
                            <span className={p.is_correct ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                              {p.parsed_answer} ({p.is_correct ? 'OK' : `FAIL vs ${p.ground_truth}`})
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </motion.div>
        )}

        {/* TAB 2: LIVE CAUSAL TRIPLET STUDIO */}
        {activeTab === 'studio' && (
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <div className="mb-5 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-xl font-medium">Live Causal Triplet Studio</h2>
                  <p className="text-xs text-zinc-400">
                    Drag sliders below legibility thresholds (&lt;2px gap or &lt;2.5 delta) to watch Module 3 Validator reject ambiguous specs live.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <label className="flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs text-zinc-300">
                    <input
                      type="checkbox"
                      checked={showGtOverlay}
                      onChange={(e) => setShowGtOverlay(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    GT Region Overlay
                  </label>
                  <button
                    onClick={queryLiveTriplet}
                    disabled={evalLoading || evidenceLoading || !studioData}
                    className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-white/10 disabled:opacity-50"
                  >
                    <Sparkles className="h-4 w-4 text-amber-300" />
                    {evalLoading ? `Querying ${effectiveModel}...` : `Query ${effectiveModel} (A, B, C)`}
                  </button>
                  <button
                    onClick={verifyVisualEvidence}
                    disabled={evalLoading || evidenceLoading || !studioData}
                    className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-5 py-2.5 text-sm font-medium text-white shadow-lg transition hover:brightness-110 disabled:opacity-50"
                  >
                    <Target className="h-4 w-4" />
                    {evidenceLoading ? `Verifying Evidence...` : `Verify Evidence + Confidence`}
                  </button>
                </div>
              </div>

              <div className="grid gap-4 md:grid-cols-3">
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">Domain</label>
                  <select
                    value={domain}
                    onChange={(e) => {
                      const d = e.target.value as 'topology' | 'charts';
                      setDomain(d);
                      setSubtask(SUBTASKS[d][0]);
                    }}
                    className="w-full rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm"
                  >
                    <option value="topology">Visual Topology</option>
                    <option value="charts">Chart Understanding</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">Subtask</label>
                  <select
                    value={subtask}
                    onChange={(e) => setSubtask(e.target.value)}
                    className="w-full rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm"
                  >
                    {SUBTASKS[domain].map((st) => (
                      <option key={st} value={st}>{st}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs text-zinc-400">Deterministic Seed ({seed})</label>
                  <input
                    type="range"
                    min={1}
                    max={500}
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value))}
                    className="w-full accent-orange-500"
                  />
                </div>
              </div>

              {/* Dynamic Controls */}
              <div className="mt-5 grid gap-4 rounded-xl border border-white/10 bg-slate-900/60 p-4 md:grid-cols-3">
                {subtask === 'gap_vs_connected' && (
                  <>
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={connected} onChange={(e) => setConnected(e.target.checked)} className="accent-orange-500" />
                      Baseline Connected?
                    </label>
                    <div>
                      <div className="text-xs text-zinc-300">Gap Size: <b>{gapPx.toFixed(1)} px</b> (&lt;2.0px rejected)</div>
                      <input type="range" min={0.4} max={24} step={0.2} value={gapPx} onChange={(e) => setGapPx(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                    <div>
                      <div className="text-xs text-zinc-300">Distractor Lines: <b>{distractors}</b></div>
                      <input type="range" min={0} max={6} step={1} value={distractors} onChange={(e) => setDistractors(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
                {subtask === 'intersection_vs_nearmiss' && (
                  <>
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={connected} onChange={(e) => setConnected(e.target.checked)} className="accent-orange-500" />
                      Baseline Intersects?
                    </label>
                    <div>
                      <div className="text-xs text-zinc-300">Clearance: <b>{clearancePx.toFixed(1)} px</b> (&lt;2.0px rejected)</div>
                      <input type="range" min={0.4} max={22} step={0.2} value={clearancePx} onChange={(e) => setClearancePx(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                    <div>
                      <div className="text-xs text-zinc-300">Distractors: <b>{distractors}</b></div>
                      <input type="range" min={0} max={5} step={1} value={distractors} onChange={(e) => setDistractors(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
                {subtask === 'enclosure_check' && (
                  <>
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={closedRing} onChange={(e) => setClosedRing(e.target.checked)} className="accent-orange-500" />
                      Baseline Closed?
                    </label>
                    <div>
                      <div className="text-xs text-zinc-300">Opening Angle: <b>{gapDeg}°</b></div>
                      <input type="range" min={2} max={45} step={1} value={gapDeg} onChange={(e) => setGapDeg(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
                {subtask === 'legend_swap' && (
                  <>
                    <div>
                      <div className="text-xs text-zinc-300">Bar Gap Delta: <b>{barGapDelta.toFixed(1)}</b> (&lt;3.0 rejected)</div>
                      <input type="range" min={1} max={24} step={0.5} value={barGapDelta} onChange={(e) => setBarGapDelta(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                    <div>
                      <div className="text-xs text-zinc-300">Clutter: <b>{clutter.toFixed(2)}</b></div>
                      <input type="range" min={0} max={0.9} step={0.05} value={clutter} onChange={(e) => setClutter(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
                {subtask === 'truncated_axis' && (
                  <>
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={isDouble} onChange={(e) => setIsDouble(e.target.checked)} className="accent-orange-500" />
                      Baseline True Ratio &ge; 2x?
                    </label>
                    <div>
                      <div className="text-xs text-zinc-300">Y-Axis Min (Truncation): <b>{yMin}</b></div>
                      <input type="range" min={0} max={78} step={2} value={yMin} onChange={(e) => setYMin(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
                {subtask === 'close_bars' && (
                  <>
                    <div>
                      <div className="text-xs text-zinc-300">Top-2 Bar Delta: <b>{barDelta.toFixed(1)}</b> (&lt;2.5 rejected)</div>
                      <input type="range" min={0.5} max={20} step={0.5} value={barDelta} onChange={(e) => setBarDelta(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                    <div>
                      <div className="text-xs text-zinc-300">Grid Clutter: <b>{clutter.toFixed(2)}</b></div>
                      <input type="range" min={0} max={0.9} step={0.05} value={clutter} onChange={(e) => setClutter(Number(e.target.value))} className="w-full accent-orange-500" />
                    </div>
                  </>
                )}
              </div>

              {evalError && (
                <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">{evalError}</div>
              )}

              {studioData && (
                <div className="mt-5 space-y-4">
                  {studioData.family.intervention_valid ? (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                      Independent Validator (Module 3): PASSED all legibility, WCAG contrast, and causal invariants.
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
                      <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                      Independent Validator (Module 3): REJECTED — {studioData.family.validation_notes.join('; ')}
                    </div>
                  )}

                  <p className="text-sm text-zinc-300">
                    {studioLoading ? 'Rendering deterministic PNGs...' : studioData.family.baseline.question}
                  </p>

                  <div className="grid gap-4 md:grid-cols-3">
                    {(['baseline', 'meaningful', 'nuisance'] as const).map((role) => {
                      const task = studioData.family[role];
                      const pred = studioData.predictions?.[role];
                      const evRec = studioData.evidence_records?.[role];
                      const gtRegion = task?.metadata?.evidence_region;
                      const gtBox = gtRegion?.bbox as [number, number, number, number] | undefined;
                      const citedBox = evRec?.cited_bbox as [number, number, number, number] | undefined;
                      const citedPt = evRec?.cited_point as [number, number] | undefined;
                      return (
                        <div key={role} className="rounded-xl border border-white/10 bg-slate-900/70 p-3">
                          <div className="relative overflow-hidden rounded-lg bg-white">
                            <img src={`${studioData.image_urls[role]}?t=${seed}-${gapPx}-${barDelta}`} alt={role} className="block w-full" />
                            {(showGtOverlay || evRec) && (
                              <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
                                {showGtOverlay && gtBox && (
                                  <rect
                                    x={gtBox[0] * 100}
                                    y={gtBox[1] * 100}
                                    width={(gtBox[2] - gtBox[0]) * 100}
                                    height={(gtBox[3] - gtBox[1]) * 100}
                                    fill="rgba(16, 185, 129, 0.12)"
                                    stroke="#10B981"
                                    strokeWidth="1.2"
                                    strokeDasharray="3 2"
                                  />
                                )}
                                {citedBox && (
                                  <rect
                                    x={citedBox[0] * 100}
                                    y={citedBox[1] * 100}
                                    width={(citedBox[2] - citedBox[0]) * 100}
                                    height={(citedBox[3] - citedBox[1]) * 100}
                                    fill="rgba(245, 158, 11, 0.14)"
                                    stroke="#F59E0B"
                                    strokeWidth="1.4"
                                  />
                                )}
                                {citedPt && (
                                  <circle
                                    cx={citedPt[0] * 100}
                                    cy={citedPt[1] * 100}
                                    r="2.2"
                                    fill="#F59E0B"
                                    stroke="#0F172A"
                                    strokeWidth="0.6"
                                  />
                                )}
                              </svg>
                            )}
                          </div>
                          <div className="mt-3 flex items-center justify-between text-xs">
                            <span className="font-semibold capitalize text-amber-300">{role}</span>
                            <span className="rounded bg-white/10 px-2 py-0.5 font-mono">GT: {task.ground_truth}</span>
                          </div>
                          {showGtOverlay && gtBox && (
                            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-zinc-400">
                              <span className="inline-flex items-center gap-1 text-emerald-300">
                                <span className="h-2 w-2 rounded-xs border border-emerald-400 bg-emerald-400/20" />
                                GT: {gtRegion?.evidence_type}
                              </span>
                              {evRec && (
                                <span className="inline-flex items-center gap-1 text-amber-300">
                                  <span className="h-2 w-2 rounded-xs border border-amber-400 bg-amber-400/20" />
                                  Model Cited
                                </span>
                              )}
                            </div>
                          )}
                          {pred && (
                            <div className={`mt-2 rounded-lg px-2.5 py-1.5 text-xs font-medium ${pred.is_correct ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'}`}>
                              {pred.model_id}: <b>{pred.parsed_answer}</b> ({pred.is_correct ? 'PASS' : 'FAIL'} · {pred.latency_ms}ms)
                            </div>
                          )}
                          {evRec && (
                            <div className="mt-2 space-y-1.5 rounded-lg border border-white/10 bg-slate-950/70 p-2.5 text-[11px]">
                              <div className="flex flex-wrap items-center justify-between gap-1">
                                <span className={evRec.is_correct ? 'font-semibold text-emerald-300' : 'font-semibold text-rose-300'}>
                                  Ans: {evRec.parsed_answer} ({evRec.is_correct ? 'OK' : 'FAIL'})
                                </span>
                                <span className="text-zinc-300">
                                  Self-Conf: <b>{evRec.self_reported_confidence !== null ? `${Math.round(evRec.self_reported_confidence * 100)}%` : 'N/A'}</b>
                                </span>
                              </div>
                              <div className="flex flex-wrap items-center justify-between gap-1">
                                <span className={evRec.evidence_valid ? 'text-emerald-300' : 'text-rose-300'}>
                                  EVS: <b>{evRec.evidence_valid ? 'VALID' : 'INVALID'}</b> (IoU {evRec.evidence_iou.toFixed(2)})
                                </span>
                                <span className={evRec.evidence_answer_agreement ? 'text-emerald-300' : 'text-amber-300'}>
                                  EAS: <b>{evRec.evidence_answer_agreement ? 'AGREED' : 'MISMATCH'}</b>
                                </span>
                              </div>
                              {evRec.right_answer_wrong_evidence && (
                                <div className="rounded bg-amber-500/20 px-2 py-1 font-medium text-amber-200">
                                  Demo C: Right Answer, Wrong Visual Region
                                </div>
                              )}
                              {evRec.diagnostic_class && (
                                <div className="text-[10px] uppercase tracking-wide text-zinc-400">
                                  Diagnosis: <span className="font-semibold text-zinc-200">{String(evRec.diagnostic_class).replace(/_/g, ' ')}</span>
                                </div>
                              )}
                              {evRec.visual_observation && (
                                <p className="text-zinc-400">{evRec.visual_observation}</p>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {studioData.summary && (
                    <div className="grid gap-3 sm:grid-cols-4">
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Evidence Validity (EVS)</div>
                        <div className="mt-1 text-lg font-semibold text-emerald-300">
                          {(studioData.summary.evs * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Evidence–Answer (EAS)</div>
                        <div className="mt-1 text-lg font-semibold text-white">
                          {(studioData.summary.eas * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Demo C (Right/WrongEv)</div>
                        <div className="mt-1 text-lg font-semibold text-amber-300">
                          {studioData.summary.right_answer_wrong_evidence_count} / {studioData.summary.n_tasks}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Self-Reported ECE</div>
                        <div className="mt-1 text-lg font-semibold text-cyan-300">
                          {studioData.summary.ece !== null ? studioData.summary.ece.toFixed(3) : 'N/A'}
                        </div>
                      </div>
                    </div>
                  )}

                  {studioData.predictions && (
                    <div className="grid gap-3 sm:grid-cols-4">
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">TCS (A&amp;B)</div>
                        <div className={`mt-1 text-lg font-semibold ${studioData.tcs_pass ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {studioData.tcs_pass ? 'PASS' : 'FAIL'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">CPR (A&amp;B&amp;C)</div>
                        <div className={`mt-1 text-lg font-semibold ${studioData.cpr_pass ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {studioData.cpr_pass ? 'PASS' : 'FAIL'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Prior Bias</div>
                        <div className="mt-1 text-lg font-semibold text-amber-300">
                          {studioData.prior_bias_detected ? 'DETECTED' : 'None'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/10 bg-white/5 p-3 text-center">
                        <div className="text-xs text-zinc-400">Nuisance Drift</div>
                        <div className="mt-1 text-lg font-semibold text-amber-300">
                          {studioData.nuisance_drift_detected ? 'DETECTED' : 'None'}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </motion.div>
        )}

        {/* TAB 3: ADAPTIVE BOUNDARY & 1D HUNT */}
        {activeTab === 'boundary' && (
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <h2 className="mb-4 text-xl font-medium">Experiment 3 — Multi-Seed Adaptive Search Efficiency (AU-BEQC)</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-white/10 text-xs text-zinc-400 uppercase">
                    <tr>
                      <th className="py-2 pr-4">Model</th>
                      <th className="py-2 pr-4">Domain / Subtask</th>
                      <th className="py-2 pr-4">Grid AU-BEQC</th>
                      <th className="py-2 pr-4">Random AU-BEQC</th>
                      <th className="py-2 pr-4">Adaptive Straddle</th>
                      <th className="py-2">Seeds</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {(boundaries?.multi_seed_summaries || []).map((m: any) => (
                      <tr key={`${m.model_id}-${m.domain}-${m.subtask}`}>
                        <td className="py-2.5 pr-4 font-medium text-amber-300">{m.model_id}</td>
                        <td className="py-2.5 pr-4">{m.domain}/{m.subtask}</td>
                        <td className="py-2.5 pr-4">{m.au_beqc_stats.grid.mean.toFixed(3)} ± {m.au_beqc_stats.grid.std.toFixed(3)}</td>
                        <td className="py-2.5 pr-4">{m.au_beqc_stats.random.mean.toFixed(3)} ± {m.au_beqc_stats.random.std.toFixed(3)}</td>
                        <td className="py-2.5 pr-4 font-semibold text-white">{m.au_beqc_stats.adaptive.mean.toFixed(3)} ± {m.au_beqc_stats.adaptive.std.toFixed(3)}</td>
                        <td className="py-2.5 text-zinc-400">[{m.seeds.join(', ')}]</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-6 grid gap-6 lg:grid-cols-2">
                {(boundaries?.primary_runs || []).map((exp: any, idx: number) => (
                  <div key={`${exp.model_id}-${exp.subtask}`} className="rounded-xl border border-white/10 bg-slate-900/70 p-4">
                    <div className="mb-2 text-sm font-medium text-amber-300">
                      {exp.model_id} — {exp.domain}/{exp.subtask}
                    </div>
                    <p className="mb-3 text-xs text-zinc-400">{exp.discovered_cliff_summary}</p>
                    <img src={`/outputs/atlas/adaptive_boundary_${idx}.png`} alt="Adaptive boundary" className="w-full rounded-lg bg-white" />
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <h3 className="mb-3 text-lg font-medium">Experiment 5 — Held-Out Generalization</h3>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {heldout.map((h: any) => (
                  <div key={`${h.model_id}-${h.domain}-${h.subtask}`} className="rounded-xl border border-white/10 bg-slate-900/70 p-4">
                    <div className="text-xs font-medium text-amber-300">{h.model_id}</div>
                    <div className="text-xs text-zinc-400">{h.domain}/{h.subtask}</div>
                    <div className="mt-2 text-2xl font-light text-white">{(h.failure_region_accuracy * 100).toFixed(0)}%</div>
                    <div className="text-xs text-zinc-400">MAE: {h.calibration_mae} · Brier: {h.brier_score}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Live 1D Hunt */}
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-lg font-medium">Live 1D Monotonic Breaking-Point Hunt</h3>
                  <p className="text-xs text-zinc-400">Runs live endpoint monotonicity check + binary search on {effectiveModel}.</p>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <select value={huntDomain} onChange={(e) => setHuntDomain(e.target.value as 'topology' | 'charts')} className="rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm">
                    <option value="topology">Topology (gap_px)</option>
                    <option value="charts">Charts (close_bars delta)</option>
                  </select>
                  <label className="text-xs text-zinc-300">
                    τ={huntTau.toFixed(2)}
                    <input type="range" min={0.5} max={0.95} step={0.05} value={huntTau} onChange={(e) => setHuntTau(Number(e.target.value))} className="ml-2 accent-orange-500" />
                  </label>
                  <button
                    onClick={run1DHunt}
                    disabled={huntLoading}
                    className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-4 py-2 text-sm font-medium text-white"
                  >
                    <Play className="h-3.5 w-3.5" />
                    {huntLoading ? 'Hunting...' : 'Run Live 1D Hunt'}
                  </button>
                </div>
              </div>

              {huntRes && (
                <div className="rounded-xl border border-white/10 bg-slate-900/80 p-4 text-sm">
                  <div className="mb-2 flex flex-wrap gap-4 text-xs">
                    <span>Monotonic Verified: <b className="text-amber-300">{String(huntRes.monotonic_verified)}</b></span>
                    <span>Estimated Threshold: <b className="text-emerald-300">{huntRes.estimated_threshold ?? 'N/A'}</b></span>
                  </div>
                  <div className="grid gap-2 sm:grid-cols-4 md:grid-cols-7">
                    {(huntRes.trace || []).map((pt: any) => (
                      <div key={pt.step} className="rounded-lg border border-white/10 bg-white/5 p-2 text-center text-xs">
                        <div className="text-zinc-400">Step {pt.step}</div>
                        <div className="font-mono text-white">x={pt.param0}</div>
                        <div className={pt.accuracy >= huntTau ? 'text-emerald-400' : 'text-rose-400'}>acc={pt.accuracy}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </motion.div>
        )}

        {/* TAB 4: REAL-WORLD 15-CHART PILOT */}
        {activeTab === 'pilot' && (
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
            <div className="grid gap-4 md:grid-cols-2">
              {(pilot?.model_summaries || []).map((ms: any) => (
                <div key={ms.model_id} className="rounded-2xl border border-white/10 bg-white/[0.04] p-5">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-amber-300">{ms.model_id}</span>
                    <span className="rounded-full bg-white/10 px-3 py-0.5 text-xs">{ms.n_real_charts} CC-BY Charts</span>
                  </div>
                  <div className="mt-2 text-3xl font-light">{(ms.real_accuracy * 100).toFixed(1)}%</div>
                  <div className="mt-1 text-xs text-zinc-400">
                    95% Wilson CI: [{(ms.real_ci95[0] * 100).toFixed(1)}%, {(ms.real_ci95[1] * 100).toFixed(1)}%] · Synthetic Charts Baseline: {(ms.synthetic_charts_baseline_acc * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap gap-3">
              <select value={pilotFilterModel} onChange={(e) => setPilotFilterModel(e.target.value)} className="rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm">
                <option value="All">All Models</option>
                {Array.from(new Set((pilot?.results || []).map((r: any) => r.model_id))).map((m: any) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
              <select value={pilotFilterOutcome} onChange={(e) => setPilotFilterOutcome(e.target.value)} className="rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm">
                <option value="All">All Outcomes</option>
                <option value="Failed Only">Failed Only</option>
                <option value="Passed Only">Passed Only</option>
              </select>
            </div>

            <div className="space-y-4">
              {pilotEntries
                .filter((entry: any) => {
                  const rows = (pilot?.results || []).filter(
                    (r: any) => r.chart_id === entry.chart_id && (pilotFilterModel === 'All' || r.model_id === pilotFilterModel),
                  );
                  if (pilotFilterOutcome === 'Failed Only') return rows.some((r: any) => !r.is_correct);
                  if (pilotFilterOutcome === 'Passed Only') return rows.some((r: any) => r.is_correct);
                  return true;
                })
                .map((entry: any) => {
                  const rows = (pilot?.results || []).filter(
                    (r: any) => r.chart_id === entry.chart_id && (pilotFilterModel === 'All' || r.model_id === pilotFilterModel),
                  );
                  return (
                    <div key={entry.chart_id} className="grid gap-5 rounded-2xl border border-white/10 bg-white/[0.04] p-5 md:grid-cols-12">
                      <div className="md:col-span-5">
                        <img src={`/${entry.image_path}`} alt={entry.chart_id} className="w-full rounded-xl bg-white" />
                      </div>
                      <div className="flex flex-col justify-between md:col-span-7">
                        <div>
                          <div className="flex flex-wrap items-center gap-2 text-xs">
                            <span className="rounded bg-amber-500/20 px-2 py-0.5 font-mono text-amber-300">{entry.chart_id}</span>
                            <span className="rounded bg-white/10 px-2 py-0.5 text-zinc-300">{entry.license}</span>
                            <span className="rounded bg-white/10 px-2 py-0.5 text-zinc-300">Matched: {entry.matched_synthetic_subtask}</span>
                          </div>
                          <h4 className="mt-2 text-base font-medium text-white">{entry.source_name}</h4>
                          <p className="mt-2 text-sm text-zinc-300">{entry.question}</p>
                          <p className="mt-2 text-xs text-emerald-300">
                            Verified GT: <b>{entry.ground_truth}</b> — {entry.verification_note}
                          </p>
                        </div>
                        <div className="mt-4 space-y-2">
                          {rows.map((r: any) => (
                            <div key={`${r.chart_id}-${r.model_id}`} className="flex items-center justify-between rounded-xl border border-white/10 bg-slate-900/70 px-3 py-2 text-xs">
                              <span>{r.model_id}</span>
                              <span className={r.is_correct ? 'font-semibold text-emerald-400' : 'font-semibold text-rose-400'}>
                                {r.parsed_answer} ({r.is_correct ? 'PASS' : `FAIL vs ${r.ground_truth}`})
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  );
                })}
            </div>
          </motion.div>
        )}

        {/* TAB 5: CUSTOM IMAGE PROBE */}
        {activeTab === 'probe' && (
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="rounded-2xl border border-white/10 bg-white/[0.04] p-6">
            <h2 className="mb-2 text-xl font-medium">Custom Image Live VLM Probe</h2>
            <p className="mb-5 text-xs text-zinc-400">Upload any chart, diagram, or topology PNG/JPG to probe {effectiveModel} live.</p>
            <div className="grid gap-6 md:grid-cols-2">
              <div className="space-y-4">
                <input
                  type="file"
                  accept="image/png,image/jpeg"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    setUploadFile(f);
                    if (f) setUploadPreview(URL.createObjectURL(f));
                  }}
                  className="block w-full rounded-xl border border-dashed border-white/20 bg-slate-900/70 p-4 text-sm text-zinc-300"
                />
                <textarea
                  rows={3}
                  value={probeQuestion}
                  onChange={(e) => setProbeQuestion(e.target.value)}
                  className="w-full rounded-xl border border-white/15 bg-slate-900 p-3 text-sm text-white"
                />
                <input
                  value={probeChoices}
                  onChange={(e) => setProbeChoices(e.target.value)}
                  placeholder="Allowed choices (comma separated)"
                  className="w-full rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm text-white"
                />
                <input
                  value={probeGt}
                  onChange={(e) => setProbeGt(e.target.value)}
                  placeholder="Optional expected ground truth"
                  className="w-full rounded-xl border border-white/15 bg-slate-900 px-3 py-2 text-sm text-white"
                />
                <button
                  onClick={runCustomProbe}
                  disabled={!uploadFile || probeLoading}
                  className="rounded-xl bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-5 py-2.5 text-sm font-medium text-white disabled:opacity-50"
                >
                  {probeLoading ? 'Probing...' : `Run ${effectiveModel} on Image`}
                </button>
              </div>
              <div>
                {uploadPreview && <img src={uploadPreview} alt="Upload preview" className="mb-4 max-h-80 rounded-xl border border-white/10 bg-white" />}
                {probeRes && (
                  <div className="rounded-xl border border-white/10 bg-slate-900/80 p-4 text-sm">
                    <div>Model: <b className="text-amber-300">{probeRes.model_id}</b></div>
                    <div className="mt-1">Raw Response: <code className="text-zinc-200">{probeRes.raw_response}</code></div>
                    <div className="mt-1">Parsed Answer: <b className="text-emerald-300">{probeRes.parsed_answer}</b></div>
                  </div>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </main>
    </div>
  );
}

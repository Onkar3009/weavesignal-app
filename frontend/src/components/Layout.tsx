import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Camera,
  FlaskConical,
  LayoutDashboard,
  Users,
  AlertTriangle,
  Loader2,
} from "lucide-react";
import { api, subscribeServerWake } from "../api";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/customers", label: "Customers", icon: Users, end: false },
  { to: "/simulator", label: "Campaign Simulator", icon: FlaskConical, end: false },
  { to: "/studio", label: "Product Studio", icon: Camera, end: false },
  { to: "/models", label: "Model Report", icon: BarChart3, end: false },
];

export default function Layout({ children }: { children: ReactNode }) {
  const [waking, setWaking] = useState(false);
  const [meta, setMeta] = useState<{ data_mode: string; data_source: string } | null>(null);

  useEffect(() => subscribeServerWake(setWaking), []);

  useEffect(() => {
    api
      .health()
      .then((h) => setMeta({ data_mode: h.data_mode, data_source: h.data_source }))
      .catch(() => {
        // individual screens handle error display cleanly
      });
  }, []);

  const isDemo = !meta || meta.data_mode === "demo" || meta.data_source.includes("synthetic");

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#FAF8F5] text-[#1C1B18]">
      {/* Sidebar (desktop) / Top bar (mobile) */}
      <aside className="lg:w-64 lg:min-h-screen bg-[#FFFFFF] border-b lg:border-b-0 lg:border-r border-[#E8E2D8] flex flex-col shrink-0">
        <div className="px-5 py-5 border-b border-[#F0EBE2] flex items-center justify-between lg:block">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#1C1B18] text-[#FAF8F5] flex items-center justify-center font-serif font-bold text-lg">
              S
            </div>
            <div>
              <span className="font-serif text-xl font-bold tracking-tight">WeaveSignal</span>
              <p className="text-[11px] uppercase tracking-widest text-[#6E6A61]">Retention Studio</p>
            </div>
          </div>
          <span className="lg:hidden inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-[#FEF3C7] text-[#92400E] border border-[#FDE68A]">
            Demo
          </span>
        </div>

        <nav className="flex lg:flex-col gap-1 p-3 overflow-x-auto">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors whitespace-nowrap ${
                  isActive
                    ? "bg-[#1C1B18] text-[#FAF8F5]"
                    : "text-[#57534E] hover:bg-[#F3EFE8] hover:text-[#1C1B18]"
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="hidden lg:block mt-auto p-4 m-3 rounded-xl bg-[#FAF8F5] border border-[#E8E2D8] text-xs text-[#6E6A61] space-y-1.5">
          <div className="flex items-center gap-1.5 font-semibold text-[#1C1B18]">
            <Activity className="w-3.5 h-3.5 text-[#3E6B58]" />
            PyTorch-free Server
          </div>
          <p>Inference runs LightGBM + ONNX Runtime + NumPy within a 512 MB budget.</p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {waking && (
          <div className="bg-[#334E68] text-white px-4 py-2.5 text-sm flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            <span>Waking up the server (free tier sleeps when idle) — this takes about a minute…</span>
          </div>
        )}

        {isDemo && (
          <div className="bg-[#FFFBEB] border-b border-[#FDE68A] px-4 py-2 text-xs sm:text-sm text-[#92400E] flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              <strong>Demo Mode:</strong> Displayed customers, catalog illustrations, and current metrics come from clearly-labeled{" "}
              <code className="font-mono text-[11px] bg-[#FEF3C7] px-1 rounded">synthetic_demo</code> fixtures. Real H&amp;M Kaggle training notebooks are ready in{" "}
              <code className="font-mono text-[11px] bg-[#FEF3C7] px-1 rounded">notebooks/</code>. Prices are scaled <strong>revenue units</strong>, not real currency.
            </span>
          </div>
        )}

        <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
          {children}
        </main>
      </div>
    </div>
  );
}

"""
Marketing & Sales Analytics - FastAPI backend
Run:  uvicorn backend:app --reload
"""
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

BASE = Path(__file__).parent
DATA_DIR, REPORT_DIR = BASE / "data", BASE / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
REQUIRED = {
    "leads": {"lead_id", "campaign", "created_date", "lead_score", "status", "deal_value", "interactions"},
    "campaigns": {"campaign", "channel", "spend"},
}
STATUSES = ["New", "Lost", "MQL", "SQL", "Won"]  # funnel order
STORE: dict = {"leads": None, "campaigns": None, "source": "sample"}


# --------------------------------------------------------------------------- #
# 1. Data layer: import, validate, sample data
# --------------------------------------------------------------------------- #
def generate_sample_data(seed: int = 42) -> None:
    """Synthetic data with a realistic mix of strong and weak campaigns."""
    rng = np.random.default_rng(seed)
    specs = [  # name, channel, spend, n_leads, quality(0-1)
        ("Search - Brand", "Paid Search", 12000, 420, 0.78),
        ("Search - Generic", "Paid Search", 26000, 600, 0.55),
        ("LinkedIn ABM", "Paid Social", 30000, 260, 0.85),
        ("Facebook Lead Gen", "Paid Social", 22000, 900, 0.25),
        ("Webinar Series", "Events", 9000, 310, 0.72),
        ("Email Nurture", "Email", 3500, 480, 0.65),
        ("Content Syndication", "Content", 18000, 700, 0.30),
        ("Partner Referral", "Referral", 6000, 150, 0.88),
        ("Display Retargeting", "Display", 14000, 380, 0.40),
        ("Trade Show Q4", "Events", 28000, 220, 0.60),
    ]
    end = pd.Timestamp.today().normalize()
    leads, camps, lid = [], [], 1
    for name, channel, spend, n, q in specs:
        camps.append({"campaign": name, "channel": channel, "spend": spend})
        dates = end - pd.to_timedelta(rng.integers(0, 84, n), unit="D")
        score = np.clip(rng.normal(35 + q * 50, 12, n), 0, 100).round(0)
        mql = rng.random(n) < 0.2 + 0.6 * q
        sql = mql & (rng.random(n) < 0.15 + 0.5 * q)
        won = sql & (rng.random(n) < 0.15 + 0.5 * q)
        status = np.where(won, "Won", np.where(sql, "SQL", np.where(mql, "MQL",
                 np.where(rng.random(n) < 0.5, "Lost", "New"))))
        value = np.where(won, rng.lognormal(np.log(150 + q * 900), 0.4, n), 0).round(0)
        leads.append(pd.DataFrame({
            "lead_id": range(lid, lid + n), "campaign": name, "created_date": dates,
            "lead_score": score, "status": status, "deal_value": value,
            "interactions": rng.poisson(2 + 4 * q, n)}))
        lid += n
    leads_df, camps_df = pd.concat(leads, ignore_index=True), pd.DataFrame(camps)
    leads_df.to_csv(DATA_DIR / "leads.csv", index=False)
    camps_df.to_csv(DATA_DIR / "campaigns.csv", index=False)


def load_data() -> None:
    if not (DATA_DIR / "leads.csv").exists():
        generate_sample_data()
    leads = pd.read_csv(DATA_DIR / "leads.csv", parse_dates=["created_date"])
    STORE["leads"] = leads
    STORE["campaigns"] = pd.read_csv(DATA_DIR / "campaigns.csv")


def validate_and_clean(kind: str, df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED[kind] - set(df.columns)
    if missing:
        raise HTTPException(400, f"{kind}.csv is missing columns: {sorted(missing)}")
    if kind == "leads":
        df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
        df = df.dropna(subset=["created_date"]).drop_duplicates("lead_id")
        df["status"] = df["status"].astype(str).str.strip().str.title().replace({"Mql": "MQL", "Sql": "SQL"})
        df = df[df["status"].isin(STATUSES)]
        for c in ("lead_score", "deal_value", "interactions"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    else:
        df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0)
    return df


# --------------------------------------------------------------------------- #
# 2. Analytics layer: every number shown anywhere comes from here
# --------------------------------------------------------------------------- #
def _safe_div(a, b):
    return np.where(b > 0, a / np.where(b == 0, 1, b), 0.0)


def campaign_metrics(leads: pd.DataFrame, campaigns: pd.DataFrame) -> pd.DataFrame:
    g = leads.groupby("campaign").agg(
        leads=("lead_id", "count"),
        mqls=("status", lambda s: s.isin(["MQL", "SQL", "Won"]).sum()),
        sqls=("status", lambda s: s.isin(["SQL", "Won"]).sum()),
        customers=("status", lambda s: (s == "Won").sum()),
        revenue=("deal_value", "sum"),
        avg_lead_score=("lead_score", "mean"),
        avg_interactions=("interactions", "mean"),
    ).reset_index()
    m = campaigns.merge(g, on="campaign", how="left").fillna(0)
    m["mql_rate"] = _safe_div(m.mqls, m.leads)
    m["sql_rate"] = _safe_div(m.sqls, m.leads)
    m["conversion_rate"] = _safe_div(m.customers, m.leads)
    m["cpl"] = _safe_div(m.spend, m.leads)
    m["cac"] = _safe_div(m.spend, m.customers)
    m["roi"] = _safe_div(m.revenue - m.spend, m.spend)
    # Lead-quality index (0-100): score 50%, SQL rate 30%, win rate 20% (rates scaled vs best campaign)
    norm = lambda c: m[c] / m[c].max() if m[c].max() > 0 else 0
    m["quality_index"] = (50 * m.avg_lead_score / 100 + 30 * norm("sql_rate") + 20 * norm("conversion_rate")).round(1)
    return m


def flag_underperformers(m: pd.DataFrame) -> list[dict]:
    overall_conv = m.customers.sum() / max(m.leads.sum(), 1)
    median_cpl = m.cpl.median()
    out = []
    for _, r in m.iterrows():
        reasons = []
        if r.roi < 0:
            reasons.append(f"negative ROI ({r.roi:.0%})")
        if r.conversion_rate < 0.7 * overall_conv:
            reasons.append(f"conversion {r.conversion_rate:.1%} vs {overall_conv:.1%} overall")
        if r.cpl > 1.5 * median_cpl:
            reasons.append(f"CPL ${r.cpl:,.0f} is {r.cpl / median_cpl:.1f}x the median")
        if r.quality_index < m.quality_index.quantile(0.25):
            reasons.append(f"bottom-quartile lead quality ({r.quality_index})")
        if len(reasons) >= 2 or r.roi < 0:
            out.append({"campaign": r.campaign, "channel": r.channel, "severity": len(reasons), "reasons": reasons,
                        "spend": float(r.spend), "roi": float(r.roi)})
    return sorted(out, key=lambda x: (-x["severity"], x["roi"]))


def overall_kpis(m: pd.DataFrame) -> dict:
    t = m[["spend", "leads", "mqls", "sqls", "customers", "revenue"]].sum()
    return {
        "spend": float(t.spend), "leads": int(t.leads), "mqls": int(t.mqls), "sqls": int(t.sqls),
        "customers": int(t.customers), "revenue": float(t.revenue),
        "conversion_rate": float(t.customers / t.leads) if t.leads else 0,
        "cpl": float(t.spend / t.leads) if t.leads else 0,
        "cac": float(t.spend / t.customers) if t.customers else 0,
        "roi": float((t.revenue - t.spend) / t.spend) if t.spend else 0,
    }


def weekly_comparison(leads: pd.DataFrame) -> dict:
    end = leads.created_date.max().normalize()
    this_w = leads[leads.created_date > end - pd.Timedelta(days=7)]
    last_w = leads[(leads.created_date <= end - pd.Timedelta(days=7)) & (leads.created_date > end - pd.Timedelta(days=14))]

    def stats(d):
        n = len(d)
        return {"leads": n, "customers": int((d.status == "Won").sum()), "revenue": float(d.deal_value.sum()),
                "conversion_rate": float((d.status == "Won").mean()) if n else 0,
                "avg_lead_score": float(d.lead_score.mean()) if n else 0}

    a, b = stats(this_w), stats(last_w)
    delta = {k: (a[k] - b[k]) / b[k] if b[k] else None for k in a}
    top = (this_w.groupby("campaign").size().sort_values(ascending=False).head(3).to_dict())
    return {"period_end": str(end.date()), "this_week": a, "last_week": b, "change_pct": delta, "top_campaigns_by_leads": top}


def weekly_trend(leads: pd.DataFrame) -> list[dict]:
    d = leads.copy()
    d["week"] = d.created_date.dt.to_period("W").dt.start_time
    t = d.groupby("week").agg(leads=("lead_id", "count"), customers=("status", lambda s: (s == "Won").sum())).reset_index()
    t["week"] = t.week.dt.strftime("%b %d")
    return t.to_dict("records")


def clean(obj):
    """Make pandas/numpy output JSON-safe."""
    return json.loads(json.dumps(obj, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    raise TypeError(type(o))


def snapshot() -> dict:
    """The single source of truth fed to the dashboard, the AI, and the reports."""
    m = campaign_metrics(STORE["leads"], STORE["campaigns"])
    return {"kpis": overall_kpis(m), "campaigns": m.round(4).to_dict("records"),
            "underperformers": flag_underperformers(m), "weekly": weekly_comparison(STORE["leads"]), "_df": m}


# --------------------------------------------------------------------------- #
# 3. Recommendations (rule-based, grounded in metrics)
# --------------------------------------------------------------------------- #
def build_recommendations(s: dict) -> list[dict]:
    m: pd.DataFrame = s["_df"]
    recs = []
    best_roi = m.sort_values("roi", ascending=False).iloc[0]
    for u in s["underperformers"][:3]:
        r = m[m.campaign == u["campaign"]].iloc[0]
        action = "Pause or cut budget by 30-50% and re-test with tighter targeting" if r.roi < 0 else "Optimise targeting and landing pages before adding spend"
        recs.append({"priority": "High" if r.roi < 0 else "Medium", "campaign": r.campaign, "action": action,
                     "evidence": "; ".join(u["reasons"])})
    scalable = m[(m.roi > m.roi.median()) & (m.quality_index > m.quality_index.median()) & (m.leads < m.leads.median())]
    for _, r in scalable.sort_values("roi", ascending=False).head(2).iterrows():
        recs.append({"priority": "Opportunity", "campaign": r.campaign,
                     "action": "Increase budget gradually (+20%) and monitor CAC",
                     "evidence": f"ROI {r.roi:.0%}, quality index {r.quality_index}, only {int(r.leads)} leads so volume is low"})
    hi_vol_lo_q = m[(m.leads > m.leads.median()) & (m.avg_lead_score < m.avg_lead_score.median())]
    for _, r in hi_vol_lo_q.head(1).iterrows():
        recs.append({"priority": "Medium", "campaign": r.campaign,
                     "action": "Add lead-qualification steps (form fields, scoring threshold) so Sales only receives better leads",
                     "evidence": f"{int(r.leads)} leads but average score {r.avg_lead_score:.0f}"})
    recs.append({"priority": "Info", "campaign": best_roi.campaign,
                 "action": "Use as the benchmark playbook for other campaigns",
                 "evidence": f"Highest ROI at {best_roi.roi:.0%}, CAC ${best_roi.cac:,.0f}"})
    return recs


# --------------------------------------------------------------------------- #
# 4. AI layer: Claude when a key is set, rule-based fallback otherwise
# --------------------------------------------------------------------------- #
def ai_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def call_llm(system: str, user: str, max_tokens: int = 700) -> str | None:
    if not ai_available():
        return None
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                                      messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in resp.content if b.type == "text")
    except Exception as exc:  # never break the dashboard because of the LLM
        print("LLM error:", exc)
        return None


def llm_context(s: dict) -> str:
    cols = ["campaign", "channel", "spend", "leads", "customers", "revenue", "avg_lead_score",
            "sql_rate", "conversion_rate", "cpl", "cac", "roi", "quality_index"]
    ctx = {"kpis": s["kpis"], "campaigns": s["_df"][cols].round(3).to_dict("records"),
           "underperformers": s["underperformers"], "weekly": s["weekly"]}
    return json.dumps(clean(ctx))


SYSTEM = ("You are a marketing analytics assistant. Answer ONLY from the JSON metrics provided. "
          "Quote real numbers, name campaigns exactly, and say so if the data cannot answer the question. "
          "Be concise and actionable. Quality index = 50% avg lead score + 30% SQL rate + 20% win rate.")


def rule_based_summary(s: dict) -> str:
    w, k = s["weekly"], s["kpis"]
    tw, ch = w["this_week"], w["change_pct"]
    fmt = lambda v: "n/a" if v is None else f"{v:+.0%}"
    m = s["_df"]
    best, worst = m.sort_values("quality_index").iloc[-1], m.sort_values("roi").iloc[0]
    lines = [f"Week ending {w['period_end']}: {tw['leads']} leads ({fmt(ch['leads'])} vs last week), "
             f"{tw['customers']} new customers ({fmt(ch['customers'])}) and ${tw['revenue']:,.0f} revenue ({fmt(ch['revenue'])}).",
             f"Overall ROI is {k['roi']:.0%} with a blended CPL of ${k['cpl']:,.0f} and CAC of ${k['cac']:,.0f}.",
             f"Best lead quality: {best.campaign} (index {best.quality_index}). Weakest ROI: {worst.campaign} ({worst.roi:.0%})."]
    if s["underperformers"]:
        lines.append("Needs attention: " + ", ".join(u["campaign"] for u in s["underperformers"][:3]) + ".")
    return "\n".join(lines)


def rule_based_answer(q: str, s: dict) -> str:
    m, ql = s["_df"], q.lower()
    if any(w in ql for w in ("quality", "best lead", "highest-quality")):
        r = m.sort_values("quality_index", ascending=False).iloc[0]
        return (f"{r.campaign} generated the highest-quality leads: quality index {r.quality_index}, average lead score "
                f"{r.avg_lead_score:.0f}, SQL rate {r.sql_rate:.0%}, win rate {r.conversion_rate:.0%}.")
    if any(w in ql for w in ("worst", "underperform", "weak", "poor")):
        u = s["underperformers"]
        return "Underperforming: " + "; ".join(f"{x['campaign']} ({', '.join(x['reasons'])})" for x in u) if u else "No campaign is flagged."
    if any(w in ql for w in ("roi", "return", "profit")):
        r = m.sort_values("roi", ascending=False).iloc[0]
        return f"{r.campaign} has the best ROI at {r.roi:.0%} (spend ${r.spend:,.0f}, revenue ${r.revenue:,.0f})."
    if any(w in ql for w in ("cost", "cpl", "cheap", "cac")):
        r = m[m.customers > 0].sort_values("cac").iloc[0]
        return f"{r.campaign} has the lowest CAC at ${r.cac:,.0f}; its CPL is ${r.cpl:,.0f}."
    if any(w in ql for w in ("volume", "most leads", "how many leads")):
        r = m.sort_values("leads", ascending=False).iloc[0]
        return f"{r.campaign} generated the most leads: {int(r.leads)}."
    return rule_based_summary(s) + "\n(Add an ANTHROPIC_API_KEY to answer free-form questions.)"


# --------------------------------------------------------------------------- #
# 5. Reports + scheduler
# --------------------------------------------------------------------------- #
def generate_weekly_report() -> str:
    s = snapshot()
    summary = call_llm(SYSTEM, "Write a 5-sentence executive summary of this week's performance, "
                       "then 3 bullet recommendations.\n" + llm_context(s)) or rule_based_summary(s)
    recs = build_recommendations(s)
    rows = "".join(
        f"<tr><td>{escape(r['campaign'])}</td><td>${r['spend']:,.0f}</td><td>{int(r['leads'])}</td>"
        f"<td>{r['conversion_rate']:.1%}</td><td>${r['cac']:,.0f}</td><td>{r['roi']:.0%}</td><td>{r['quality_index']}</td></tr>"
        for r in sorted(s["campaigns"], key=lambda r: -r["roi"]))
    rec_html = "".join(f"<li><b>{escape(r['campaign'])}</b> ({r['priority']}): {escape(r['action'])}. <i>{escape(r['evidence'])}</i></li>" for r in recs)
    k = s["kpis"]
    html = f"""<!doctype html><meta charset=utf-8><title>Weekly Marketing Report</title>
<style>body{{font:15px/1.5 system-ui;max-width:820px;margin:40px auto;color:#14213d}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:6px 10px;border-bottom:1px solid #dde}}th{{text-align:left}}</style>
<h1>Weekly Marketing Report</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M} | data through {s['weekly']['period_end']}</p>
<h2>Summary</h2><p>{escape(summary).replace(chr(10), '<br>')}</p>
<h2>Headline numbers</h2><p>Spend ${k['spend']:,.0f} | Leads {k['leads']:,} | Customers {k['customers']:,} |
Revenue ${k['revenue']:,.0f} | ROI {k['roi']:.0%}</p>
<h2>Campaigns</h2><table><tr><th>Campaign</th><th>Spend</th><th>Leads</th><th>Conv.</th><th>CAC</th><th>ROI</th><th>Quality</th></tr>{rows}</table>
<h2>Recommendations</h2><ul>{rec_html}</ul>"""
    name = f"weekly_report_{datetime.now():%Y-%m-%d_%H%M}.html"
    (REPORT_DIR / name).write_text(html, encoding="utf-8")
    return name


scheduler = BackgroundScheduler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_data()
    scheduler.add_job(generate_weekly_report, "cron", day_of_week=os.getenv("REPORT_CRON_DAY", "mon"),
                      hour=int(os.getenv("REPORT_CRON_HOUR", 9)), id="weekly_report", replace_existing=True)
    scheduler.start()
    yield
    scheduler.shutdown(wait=False)


# --------------------------------------------------------------------------- #
# 6. API
# --------------------------------------------------------------------------- #
app = FastAPI(title="Marketing & Sales Analytics", lifespan=lifespan)


class Question(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/api/status")
def status():
    job = scheduler.get_job("weekly_report")
    return {"ai_enabled": ai_available(), "model": MODEL if ai_available() else None, "data_source": STORE["source"],
            "next_report": str(job.next_run_time) if job else None}


@app.get("/api/dashboard")
def dashboard():
    s = snapshot()
    s.pop("_df")
    s["trend"] = weekly_trend(STORE["leads"])
    s["funnel"] = {k: s["kpis"][k] for k in ("leads", "mqls", "sqls", "customers")}
    return clean(s)


@app.get("/api/recommendations")
def recommendations():
    return build_recommendations(snapshot())


@app.get("/api/weekly-summary")
def weekly_summary():
    s = snapshot()
    ai = call_llm(SYSTEM, "Write a concise weekly performance summary (max 120 words) for management, "
                  "covering trend vs last week, best and worst campaigns.\n" + llm_context(s))
    return {"summary": ai or rule_based_summary(s), "source": "ai" if ai else "rules"}


@app.post("/api/ask")
def ask(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Question is empty")
    s = snapshot()
    ai = call_llm(SYSTEM, f"Metrics:\n{llm_context(s)}\n\nQuestion: {body.question}")
    return {"answer": ai or rule_based_answer(body.question, s), "source": "ai" if ai else "rules"}


@app.post("/api/upload/{kind}")
async def upload(kind: str, file: UploadFile = File(...)):
    if kind not in REQUIRED:
        raise HTTPException(404, "kind must be 'leads' or 'campaigns'")
    try:
        df = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(400, "Could not read this file as CSV")
    df = validate_and_clean(kind, df)
    df.to_csv(DATA_DIR / f"{kind}.csv", index=False)
    load_data()
    STORE["source"] = "uploaded"
    return {"rows": len(df), "kind": kind}


@app.post("/api/reset-sample")
def reset_sample():
    generate_sample_data()
    load_data()
    STORE["source"] = "sample"
    return {"ok": True}


@app.get("/api/reports")
def list_reports():
    return sorted((p.name for p in REPORT_DIR.glob("*.html")), reverse=True)


@app.post("/api/reports/generate")
def make_report():
    return {"file": generate_weekly_report()}


def _report_path(name: str) -> Path:
    """Resolve a report file safely: basename only, .html only, must exist inside REPORT_DIR."""
    safe = Path(name).name
    path = REPORT_DIR / safe
    if path.suffix.lower() != ".html" or not path.is_file():
        raise HTTPException(404, "Report not found")
    return path


@app.get("/reports/{name}")
def get_report(name: str):
    return FileResponse(_report_path(name))


@app.get("/api/reports/{name}/download")
def download_report(name: str):
    path = _report_path(name)
    # filename= makes FastAPI send Content-Disposition: attachment, so the browser saves the file
    return FileResponse(path, media_type="text/html", filename=path.name)


@app.delete("/api/reports/{name}")
def delete_report(name: str):
    path = _report_path(name)
    path.unlink()
    return {"deleted": path.name}
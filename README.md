# Campaign Performance Desk: Marketing & Sales Analytics with AI

A portfolio project that pulls campaign, lead and conversion data into one dashboard, flags weak campaigns,
answers natural-language questions, and emails-ready weekly reports on a schedule.

## Business problem
Marketing and sales data lives in separate places, so nobody can say quickly which campaigns bring in *good* leads
(not just many leads) or where budget is being wasted.

## Features
| Capability | Where it lives |
|---|---|
| Import leads and campaign CSVs (validated and cleaned) | `POST /api/upload/{leads\|campaigns}` |
| Funnel, CPL, CAC, ROI, conversion, lead-quality index | `campaign_metrics()` in `backend.py` |
| Underperformer detection (rule-based, explains *why*) | `flag_underperformers()` |
| Weekly AI summary with week-over-week change | `GET /api/weekly-summary` |
| "Ask your data" Q&A, e.g. *Which campaign generated the highest-quality leads?* | `POST /api/ask` |
| Recommendations grounded in the dashboard numbers | `build_recommendations()` |
| Automated weekly HTML report (APScheduler, Mondays 09:00) | `generate_weekly_report()` |

## Design decisions worth discussing in interviews
- **One source of truth.** The dashboard, the AI prompt and the weekly report all read from the same `snapshot()`, so the numbers always agree.
- **The LLM never does the maths.** Pandas computes every metric; Claude only receives the computed JSON and explains it. This avoids hallucinated figures, and the system prompt tells it to answer only from that data.
- **Graceful degradation.** With no API key the app still works: summaries and answers come from rule-based templates. An LLM outage never breaks the dashboard.
- **Lead-quality index (0-100)** = 50% average lead score + 30% SQL rate + 20% win rate (rates scaled against the best campaign). High volume at low quality scores poorly, which is the point.
- **Underperformer rule:** negative ROI, or at least two of: conversion under 70% of overall, CPL above 1.5x median, bottom-quartile quality.

## Project structure
```
marketing-analytics-ai/
├── backend.py        FastAPI app: data, analytics, AI, reports, scheduler
├── index.html        Dashboard with custom CSS and JS (Chart.js from CDN)
├── requirements.txt
├── .env.example      Copy to .env and add your key (optional)
├── data/             Created on first run (sample or uploaded CSVs)
└── reports/          Generated weekly reports
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # optional: add ANTHROPIC_API_KEY
uvicorn backend:app --reload
```
Open http://127.0.0.1:8000. Sample data is generated on first launch. Interactive API docs are at `/docs`.

## Using your own data
`leads.csv`: `lead_id, campaign, created_date, lead_score, status, deal_value, interactions`
(`status` is one of New, Lost, MQL, SQL, Won; `deal_value` is revenue for Won leads)

`campaigns.csv`: `campaign, channel, spend`

Campaign names must match across both files.

## Roadmap ideas
- Send the weekly report by email or Slack (add SMTP or a webhook call at the end of `generate_weekly_report`)
- Replace CSV storage with PostgreSQL and add date-range filters
- Connect live sources (HubSpot, Google Ads) through scheduled ETL jobs
- Add pytest tests for the metric functions and an anomaly alert (for example CPL up 30% week over week)
- Dockerise and deploy to Render or Railway

## Tech stack
Python, FastAPI, pandas, APScheduler, Anthropic API (Claude), vanilla JS, Chart.js

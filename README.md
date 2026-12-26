\# AI Data Analytics Agent



Interactive dark-mode BI dashboard + LangGraph self-correcting SQL agent over supply chain datasets (no ML model training).



\## Key Features

\- \*\*Power BI-Style Slicers \& Cross-Filter:\*\* Filter by market, shipping mode, order status, segment, and date range; click bars to cross-filter.

\- \*\*LangGraph SQL Agent:\*\* Read-only `sqlparse` guardrails, retry loop, and Gemini-powered insights.

\- \*\*Smart Chart Routing \& Follow-Ups:\*\* Automatic Plotly chart selection (`line`, `bar`, `pie`, `scatter`) + clickable follow-up chips.

\- \*\*Rule-Based Anomaly Alerts:\*\* Highlights late-delivery and negative-margin risks.

\- \*\*Upload CSV Mode \& Report Export:\*\* Query temporary SQLite tables from uploaded CSVs and export Markdown / printable HTML reports.



\## Screenshots

!\[Home](screenshots/01\_home.png)

!\[Dashboard](screenshots/02\_dashboard\_slicers.png)

!\[AI SQL Agent](screenshots/03\_ai\_sql\_agent.png)

!\[Upload CSV](screenshots/04\_upload\_csv.png)



\## Run Locally

```bash

py -3.13 -m pip install -r requirements.txt

py -3.13 -m streamlit run app.py


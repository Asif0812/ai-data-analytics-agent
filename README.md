# AI Data Analytics Agent

**Live app:** https://ai-data-analytics-agents.streamlit.app/
 
A Streamlit app for supply chain analytics. Ask a question in plain English and a LangGraph agent writes a read-only SQL query with Gemini, runs it, explains the result and builds charts. No ML model training.
 
## Features
 
- **Text-to-SQL agent:** natural language to SQLite, with automatic retry when a query fails.
- **Read-only guardrails:** only `SELECT` queries run, on a database opened in read-only mode.
- **Question dashboards:** KPI cards, Plotly charts, CSV download and Pin to Report.
- **Supply chain dashboard:** slicers, click-to-filter charts and late delivery alerts (above 55%).
- **Report export:** Markdown and printable HTML (save as PDF).
- **CSV upload:** query your own file and run a data health audit.
 
## Screenshots
 
### Home
![Home](screenshots/01_home.png)
 
### Dashboard
![Dashboard](screenshots/02_dashboard.png)
 
### AI SQL Agent
![AI SQL Agent](screenshots/03_ai_sql_agent.png)
 
### Upload CSV
![Upload CSV](screenshots/04_upload_csv.png)

### Custom Report
![Custom Report](screenshots/05_custom_report.png)
 
## Tech Stack
 
Python, Streamlit, SQLite, LangGraph, Gemini API, Pandas, Plotly
 
## Dataset
 
DataCo Smart Supply Chain (180,519 order item rows, 65,752 orders). If `data/analytics.db` is missing, the app downloads it from this repository's GitHub Release.
 
## Run Locally
 
```bash
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py
```
 
Enter your own Gemini API key in the sidebar. The app does not save it to disk.
 
## Author
 
Asif Raza
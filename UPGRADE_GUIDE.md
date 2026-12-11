# Banking AI Copilot – competition upgrade

This upgrade is additive: it keeps the existing customer/employee/admin login, SQLite database, chat history, support tickets, RAG knowledge base, intent model and local Ollama/Hugging Face answer generation. A backward-compatible SQLite migration adds ticket priority/update timestamps and an audit log table; existing records are preserved.

## New features

1. **AI Employee Copilot** – selects a ticket and asks local Ollama for a summary, next steps and a draft response. Staff must review/edit and send it themselves. No automatic financial action is taken.
2. **Fraud & Scam Awareness** – screens pasted SMS/email text using transparent keyword/rule indicators. It is not a bank fraud decision engine and may miss scams or flag legitimate messages.
3. **Multilingual responses** – customer chat can request English, Telugu or Hindi. Translation is performed by the configured local Ollama model; verify translations during testing.
4. **Smart ticket priority** – new tickets receive Critical/High/Medium/Low suggested priority using transparent rules. It is triage assistance, not a final risk decision.
5. **RAG source references** – chatbot answers show the retrieved knowledge source and TF-IDF retrieval similarity. Similarity is not factual confidence.
6. **Voice input (optional)** – records audio with Streamlit. To transcribe locally, install `faster-whisper`; the first model run downloads model files. If this optional dependency is absent, typed chat remains fully available.
7. **Advanced analytics** – adds ticket totals, resolved/open counts, resolution rate and priority distribution alongside existing query charts.
8. **Security audit** – records successful login/logout, AI copilot draft generation and ticket reply/status actions. Audit log is visible to administrators only.

## Windows + VS Code setup

1. Make a backup copy of the whole project folder and especially `banking_copilot.db`.
2. Install Ollama from https://ollama.com/download and open a **new** PowerShell window.
3. Run `ollama --version`. If it is not recognized, finish installation/restart Windows or add Ollama's install folder to PATH.
4. Run `ollama pull qwen2.5:3b` and then `ollama run qwen2.5:3b` to test. Exit the model prompt with `/bye`; leave the Ollama app/service running.
5. Open this project folder in VS Code. Open Terminal → New Terminal.
6. Create a virtual environment: `py -m venv .venv`
7. Activate it in PowerShell: `.venv\Scripts\Activate.ps1`. If script execution is blocked, use Command Prompt terminal and run `.venv\Scripts\activate.bat` instead.
8. Install packages: `py -m pip install -r requirements-local-ai.txt`
9. Start: `streamlit run app.py`
10. The first launch performs safe SQLite schema migrations. Existing user accounts, tickets and chat history should remain. Keep the original database backup until verified.

## Optional voice transcription

Typed chat works without speech packages. For offline speech transcription, install `py -m pip install faster-whisper`. On first transcription, Whisper downloads its selected model; allow internet and disk space. Set `WHISPER_MODEL=base` (default) or `small` before launching. CPU transcription may be slow on lower-spec laptops.

## Demo checklist

- Test one English, one Telugu and one Hindi question; confirm meaning and factual details.
- Test a harmless scam sample and a normal legitimate message. Explain the rule-based score and limitations.
- Create sample tickets for an unauthorized transaction, failed ATM withdrawal and general KYC query; verify suggested priority.
- Open an employee ticket and generate a draft. Review/edit it before sending.
- Verify source labels appear on RAG answers and low-relevance questions are escalated rather than guessed.
- Verify analytics counts match CSV/ticket records.
- Log in as admin and verify audit log entries; log in as employee and verify Security Audit is not available.
- Test the full app with Ollama running and with Ollama stopped. If Ollama is stopped, the existing Hugging Face local fallback may take time and needs model download on first run.

## Important limitations and responsible demo claims

- This is a hackathon prototype, not connected to a real bank core, account ledger, payment rail, KYC provider or live fraud feed.
- Never enter real customer PII, account numbers, OTPs, PINs, CVVs or passwords in demo data.
- Scam detection is a warning aid, not a guarantee. Always verify through official bank channels.
- AI-generated employee drafts require human review. Do not let the model approve refunds, reverse transactions, freeze accounts or make credit decisions.
- Do not commit `.env`, `.streamlit/secrets.toml`, credentials, production customer data or real keys.
- The original project archive contained a Groq key. Revoke it with its provider even though this API-key-free copy does not use it.

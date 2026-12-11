🏦 BankAssist AI – Banking Customer Support Copilot
Live Demo-https://bankassist-ai-mbkhrge9amrklzzqkj5hqh.streamlit.app/

An AI-powered banking customer support application designed to improve customer service, simplify complaint management, and assist banking employees through intelligent automation.

🚀 Project Overview

BankAssist AI provides a unified platform for customers, employees, and administrators. It combines banking knowledge retrieval, AI assistance, support ticket management, fraud screening, and analytics in one application.

Our goal is to make banking support faster, smarter, and more accessible while keeping human employees involved in important decisions.

✨ Key Features

👤 Customer Dashboard

- AI-powered banking chatbot.
- Banking FAQ and knowledge retrieval.
- Create and track support tickets.
- View support request history.
- Multilingual interaction support.
- Voice input support.

👨‍💼 Employee Dashboard

- Manage customer support tickets.
- View customer interaction history.
- AI Employee Copilot for ticket summaries and response drafts.
- Suggested ticket prioritization.
- Customer support analytics.
- Fraud screening assistance.

🔐 Administration

- Role-based access for different users.
- Employee management.
- Security audit logs for selected activities.

🤖 AI Capabilities

- Retrieval-Augmented Generation (RAG).
- Banking knowledge retrieval with source references.
- NLP-based intent recognition.
- Local AI model integration.
- Rule-based suspicious-message screening.
- Smart ticket priority suggestions.
- English, Telugu, and Hindi support.

🛠️ Technology Stack

Technology| Purpose
Python| Core programming
Streamlit| Web application
SQLite| Database
Pandas| Data processing and analytics
Scikit-learn| Machine learning and text processing
NLP| Understanding customer queries
RAG| Banking knowledge retrieval
Ollama| Local AI model execution
Hugging Face| AI model support
Faster-Whisper| Optional voice transcription

🏗️ Application Architecture

flowchart TD
    A[BankAssist AI] --> B[Customer Dashboard]
    A --> C[Employee Dashboard]
    A --> D[Admin Dashboard]

    B --> E[AI Chatbot]
    B --> F[Support Tickets]
    B --> G[Fraud Protection]

    C --> H[AI Employee Copilot]
    C --> I[Ticket Management]
    C --> J[Analytics]

    E --> K[Python Application Layer]
    H --> K
    I --> K
    J --> K
    F --> K
    G --> K

    K --> L[RAG Engine]
    K --> M[Local AI Models]
    K --> N[SQLite Database]

📂 Project Structure

BankAssist-AI/
│
├── app.py
├── rag_engine.py
├── upgrade_features.py
├── train_model.py
├── test_model.py
├── banking_copilot.db
├── banking_intent_model.pkl
├── customer_interactions.csv
│
├── banking_docs/
├── data/
│
├── requirements-local-ai.txt
├── LOCAL_AI_SETUP.md
├── UPGRADE_GUIDE.md
├── .env.example
└── .gitignore

⚙️ Installation and Setup

1. Clone the repository

git clone https://github.com/thanmayibingimalla/BankAssist-AI.git

2. Open the project folder

cd BankAssist-AI

3. Create a virtual environment

python -m venv venv

4. Activate the environment (Windows PowerShell)

.\venv\Scripts\Activate.ps1

5. Install dependencies

pip install -r requirements-local-ai.txt

6. Start the application

streamlit run app.py

Follow "LOCAL_AI_SETUP.md" for local model installation and configuration.

🧠 Important Implementation Notes

- Fraud screening currently uses rule-based checks and is not a guaranteed fraud detection system.
- Ticket priority is suggested using predefined rules.
- RAG retrieves relevant knowledge and provides source references; it does not guarantee that every AI response is correct.
- Voice transcription and local AI model execution may require additional downloads and hardware resources.
- SQLite is used for the current prototype. A production deployment with higher concurrent write workloads would need a more scalable database architecture.

🔮 Future Enhancements

- PostgreSQL database integration.
- Improved fraud detection models.
- Stronger authentication and security.
- Real-time ticket notifications.
- Production deployment and performance optimization.
- Expanded multilingual capabilities.

🎯 Project Vision

To empower banking employees with AI assistance, reduce repetitive support tasks, and deliver a better customer experience.

AI should support human employees, not replace human judgement.

---

👩‍💻 Developed By

BankAssist AI – Student Project

Built with teamwork, experimentation, and a passion for Artificial Intelligence.

⭐ If you find this project interesting, consider giving this repository a star!

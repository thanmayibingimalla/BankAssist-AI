
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
import sqlite3
import hashlib
import hmac
import secrets

from pathlib import Path
from datetime import datetime
from datasets import load_dataset
from rag_engine import search_documents, generate_answer
from upgrade_features import detect_scam, ticket_priority, employee_copilot, translate_text, transcribe_audio


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Banking AI Copilot",
    page_icon="🏦",
    layout="wide"
)

INK = "#1B2A49"
BONE = "#EDE6D8"
ORANGE = "#F28C28"

MODEL_PATH = Path("banking_intent_model.pkl")
ANALYTICS_FILE = Path("customer_interactions.csv")
DB_FILE = "banking_copilot.db"


# =========================================================
# 2. DATABASE CONNECTION AND TABLES
# =========================================================

def get_db():
    return sqlite3.connect(DB_FILE)


def initialize_database():

    with get_db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT DEFAULT 'Pending',
                created_at TEXT NOT NULL,
                FOREIGN KEY(customer_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(customer_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS ticket_replies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                staff_id INTEGER NOT NULL,
                reply TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(ticket_id) REFERENCES tickets(id),
                FOREIGN KEY(staff_id) REFERENCES users(id)
            )
        """)

        # Backward-compatible migrations: preserve existing ticket records.
        ticket_columns = {row[1] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()}
        if "priority" not in ticket_columns:
            conn.execute("ALTER TABLE tickets ADD COLUMN priority TEXT DEFAULT 'Medium'")
        if "updated_at" not in ticket_columns:
            conn.execute("ALTER TABLE tickets ADD COLUMN updated_at TEXT")
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, action TEXT NOT NULL,
            details TEXT, created_at TEXT NOT NULL)""")
        conn.execute("UPDATE tickets SET priority = 'Medium' WHERE priority IS NULL OR priority = ''")


initialize_database()


# =========================================================
# 3. PASSWORD SECURITY
# =========================================================

def audit_event(user_id, action, details=""):
    with get_db() as conn:
        conn.execute("INSERT INTO audit_logs(user_id, action, details, created_at) VALUES(?,?,?,?)",
                     (user_id, action, details[:500], datetime.now().strftime("%Y-%m-%d %H:%M:%S")))


def hash_password(password, salt):

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        200000
    ).hex()


def create_user(username, full_name, password, role):

    username = username.strip().lower()

    if not username or not full_name.strip():
        return False, "Please fill all required fields."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:

        with get_db() as conn:

            conn.execute("""
                INSERT INTO users
                (username, full_name, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                username,
                full_name.strip(),
                password_hash,
                salt,
                role,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))

        return True, "Account created successfully."

    except sqlite3.IntegrityError:

        return False, "Username already exists."


def authenticate_user(username, password, allowed_roles):

    username = username.strip().lower()

    with get_db() as conn:

        user = conn.execute("""
            SELECT id, username, full_name,
                   password_hash, salt, role
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

    if not user:
        return None

    user_id, username, full_name, stored_hash, salt, role = user

    if role not in allowed_roles:
        return None

    entered_hash = hash_password(password, salt)

    if hmac.compare_digest(entered_hash, stored_hash):

        return {
            "id": user_id,
            "username": username,
            "full_name": full_name,
            "role": role
        }

    return None


# =========================================================
# 4. INITIAL ADMIN ACCOUNT
# =========================================================

def get_config_value(key):

    try:

        value = st.secrets.get(key, None)

        if value:
            return value

    except Exception:
        pass

    return os.getenv(key)


def create_initial_admin():

    admin_username = get_config_value("ADMIN_USERNAME")
    admin_password = get_config_value("ADMIN_PASSWORD")

    if not admin_username or not admin_password:
        return

    with get_db() as conn:

        existing = conn.execute("""
            SELECT id FROM users
            WHERE role = 'admin'
            LIMIT 1
        """).fetchone()

    if not existing:

        create_user(
            admin_username,
            "Bank Administrator",
            admin_password,
            "admin"
        )


create_initial_admin()


# =========================================================
# 5. ANALYTICS FUNCTIONS
# =========================================================

def save_analytics(category, ai_response=0, escalation=0):

    data = pd.DataFrame([{
        "Category": category,
        "Queries": 1,
        "AI_Responses": ai_response,
        "Escalations": escalation,
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])

    data.to_csv(
        ANALYTICS_FILE,
        mode="a",
        header=not ANALYTICS_FILE.exists(),
        index=False
    )


def get_analytics():

    columns = [
        "Category",
        "Queries",
        "AI_Responses",
        "Escalations",
        "Timestamp"
    ]

    if not ANALYTICS_FILE.exists():
        return pd.DataFrame(columns=columns)

    try:

        data = pd.read_csv(ANALYTICS_FILE)

        if data.empty:
            return pd.DataFrame(columns=columns)

        return data

    except (pd.errors.EmptyDataError, pd.errors.ParserError):

        return pd.DataFrame(columns=columns)


# =========================================================
# 6. AI MODEL AND LOCAL LLM
# =========================================================

@st.cache_resource
def load_banking_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "banking_intent_model.pkl not found."
        )

    model = joblib.load(MODEL_PATH)

    dataset = load_dataset("PolyAI/banking77")

    intent_names = dataset["train"].features["label"].names

    return model, intent_names


def get_ai_status():
    """Return local AI provider status; no API key is used."""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.ok:
            return "Ollama Connected"
    except Exception:
        pass
    return "Hugging Face local model (loads on first use)"


# =========================================================
# 7. CHAT HISTORY FUNCTIONS
# =========================================================

def save_chat_message(customer_id, role, message):

    with get_db() as conn:

        conn.execute("""
            INSERT INTO chat_messages
            (customer_id, role, message, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            customer_id,
            role,
            message,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_chat_history(customer_id):

    with get_db() as conn:

        rows = conn.execute("""
            SELECT role, message
            FROM chat_messages
            WHERE customer_id = ?
            ORDER BY id
        """, (customer_id,)).fetchall()

    return [
        {
            "role": row[0],
            "content": row[1]
        }
        for row in rows
    ]


def clear_chat_history(customer_id):

    with get_db() as conn:

        conn.execute("""
            DELETE FROM chat_messages
            WHERE customer_id = ?
        """, (customer_id,))


# =========================================================
# 8. CUSTOMER SUPPORT TICKETS
# =========================================================

def create_ticket(customer_id, category, description):

    with get_db() as conn:

        conn.execute("""
            INSERT INTO tickets
            (customer_id, category, description, status, created_at, priority, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            customer_id,
            category,
            description,
            "Pending",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ticket_priority(category, description),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_customer_tickets(customer_id):

    with get_db() as conn:

        return pd.read_sql_query("""
            SELECT
                id AS Ticket_ID,
                category AS Category,
                description AS Description,
                status AS Status,
                created_at AS Created_At
            FROM tickets
            WHERE customer_id = ?
            ORDER BY id DESC
        """, conn, params=(customer_id,))


def get_all_tickets():

    with get_db() as conn:

        return pd.read_sql_query("""
            SELECT
                tickets.id AS Ticket_ID,
                users.full_name AS Customer,
                users.username AS Username,
                tickets.category AS Category,
                tickets.description AS Description,
                tickets.status AS Status,
                tickets.priority AS Priority,
                tickets.created_at AS Created_At
            FROM tickets
            JOIN users
                ON tickets.customer_id = users.id
            ORDER BY tickets.id DESC
        """, conn)


def update_ticket(ticket_id, status):

    with get_db() as conn:

        conn.execute("""
            UPDATE tickets
            SET status = ?, updated_at = ?
            WHERE id = ?
        """, (status, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ticket_id))


# =========================================================
# 9. EMPLOYEE REPLY FUNCTIONS
# =========================================================

def save_ticket_reply(ticket_id, staff_id, reply):

    with get_db() as conn:

        conn.execute("""
            INSERT INTO ticket_replies
            (ticket_id, staff_id, reply, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            ticket_id,
            staff_id,
            reply,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_ticket_replies(ticket_id):

    with get_db() as conn:

        return pd.read_sql_query("""
            SELECT
                users.full_name AS Employee,
                ticket_replies.reply AS Reply,
                ticket_replies.created_at AS Reply_Time
            FROM ticket_replies
            JOIN users
                ON ticket_replies.staff_id = users.id
            WHERE ticket_replies.ticket_id = ?
            ORDER BY ticket_replies.id
        """, conn, params=(ticket_id,))


# =========================================================
# 10. CUSTOM DESIGN
# =========================================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {BONE};
    color: {INK};
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

[data-testid="stSidebar"] {{
    background-color: {INK};
}}

[data-testid="stSidebar"] * {{
    color: {BONE};
}}

h1, h2, h3 {{
    color: {INK} !important;
    font-weight: 800 !important;
}}

.metric-card {{
    background: linear-gradient(145deg, #26395D, {INK});
    padding: 24px;
    border-radius: 18px;
    border-bottom: 6px solid {ORANGE};
    min-height: 145px;
}}

.metric-label {{
    color: {BONE};
    font-size: 14px;
    font-weight: 600;
}}

.metric-value {{
    color: {ORANGE};
    font-size: 34px;
    font-weight: 900;
    margin-top: 12px;
}}

.metric-note {{
    color: {BONE};
    font-size: 12px;
    margin-top: 8px;
}}

.feature-card {{
    background: white;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #D5CDBF;
    min-height: 150px;
}}

.orange-text {{
    color: {ORANGE};
    font-weight: 900;
}}

.stButton > button {{
    background: {ORANGE};
    color: {INK};
    border: none;
    border-radius: 10px;
    font-weight: 800;
}}

</style>
""", unsafe_allow_html=True)


def metric_card(label, value, note):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. SESSION MANAGEMENT
# =========================================================

if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None


def logout():

    current = st.session_state.get("logged_in_user")
    if current:
        audit_event(current.get("id"), "LOGOUT", "User logged out")
    st.session_state.logged_in_user = None
    st.rerun()


# =========================================================
# 12. LOGIN AND REGISTRATION
# =========================================================

if st.session_state.logged_in_user is None:

    st.markdown(
        "<h1 style='text-align:center;'>🏦 BANKING AI COPILOT</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Intelligent Banking Support Platform"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    login_type = st.radio(
        "Select Login Type",
        ["Customer", "Bank Employee"],
        horizontal=True
    )

    if login_type == "Customer":

        login_tab, register_tab = st.tabs([
            "Customer Login",
            "New Customer Registration"
        ])

        with login_tab:

            st.subheader("👤 Customer Login")

            with st.form("customer_login"):

                username = st.text_input("Username")

                password = st.text_input(
                    "Password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Login as Customer",
                    use_container_width=True
                )

                if submitted:

                    user = authenticate_user(
                        username,
                        password,
                        ["customer"]
                    )

                    if user:

                        st.session_state.logged_in_user = user
                        st.rerun()

                    else:

                        st.error(
                            "Invalid customer username or password."
                        )

        with register_tab:

            st.subheader("📝 Create Customer Account")

            with st.form("customer_registration"):

                full_name = st.text_input("Full Name")

                new_username = st.text_input(
                    "Create Username"
                )

                new_password = st.text_input(
                    "Create Password",
                    type="password"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                register = st.form_submit_button(
                    "Register",
                    use_container_width=True
                )

                if register:

                    if not full_name.strip() or not new_username.strip():

                        st.warning("Please fill in all fields.")

                    elif new_password != confirm_password:

                        st.error("Passwords do not match.")

                    else:

                        success, message = create_user(
                            new_username,
                            full_name,
                            new_password,
                            "customer"
                        )

                        if success:

                            st.success(message)

                            st.info(
                                "You can now log in using your account."
                            )

                        else:

                            st.error(message)

    else:

        st.subheader("🏢 Bank Employee Login")

        with st.form("employee_login"):

            username = st.text_input("Employee Username")

            password = st.text_input(
                "Employee Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Employee Login",
                use_container_width=True
            )

            if submitted:

                user = authenticate_user(
                    username,
                    password,
                    ["employee", "admin"]
                )

                if user:

                    st.session_state.logged_in_user = user
                    audit_event(user["id"], "LOGIN", "Successful login")
                    st.rerun()

                else:

                    st.error(
                        "Invalid employee credentials. "
                        "Contact your administrator."
                    )

    st.divider()

    st.markdown(
        "<p style='text-align:center;'>"
        "SECURE • SMART • RELIABLE"
        "</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 13. AUTHENTICATED APPLICATION
# =========================================================

else:

    user = st.session_state.logged_in_user
    role = user["role"]

    # -----------------------------------------------------
    # SIDEBAR
    # -----------------------------------------------------

    st.sidebar.markdown(
        "<h2 style='color:#EDE6D8;'>🏦 BANKING COPILOT</h2>",
        unsafe_allow_html=True
    )

    st.sidebar.caption("AI CUSTOMER SUPPORT PLATFORM")

    st.sidebar.divider()

    st.sidebar.write(
        f"Welcome, **{user['full_name']}**"
    )

    if role == "admin":

        st.sidebar.success("Administrator")

    elif role == "employee":

        st.sidebar.info("Bank Employee")

    else:

        st.sidebar.info("Customer")

    st.sidebar.divider()

    if role == "customer":

        page = st.sidebar.radio(
            "CUSTOMER NAVIGATION",
            [
                "Customer Dashboard",
                "Customer Chat",
                "Fraud Protection",
                "Human Support",
                "My Support Requests"
            ]
        )

    else:

        employee_pages = [
            "Employee Dashboard",
            "Manage Support Requests",
            "Analytics",
            "Customer Interactions",
            "AI Employee Copilot",
            "Fraud Protection",
            "Security Audit"
        ]
        if role != "admin":
            employee_pages.remove("Security Audit")

        if role == "admin":
            employee_pages.append("Manage Employees")

        page = st.sidebar.radio(
            "EMPLOYEE NAVIGATION",
            employee_pages
        )

    st.sidebar.divider()

    if MODEL_PATH.exists():

        st.sidebar.success("Intent Model Available")

    else:

        st.sidebar.error("Intent Model Missing")

    st.sidebar.info("AI: Ollama / Hugging Face (No API key)")

    if st.sidebar.button("Logout", use_container_width=True):
        logout()

    # =====================================================
    # 14. CUSTOMER DASHBOARD
    # =====================================================

    if page == "Customer Dashboard":

        st.title("👤 Customer Dashboard")

        st.write(
            f"Welcome back, {user['full_name']}!"
        )

        tickets = get_customer_tickets(user["id"])
        chat = get_chat_history(user["id"])

        pending = (
            int((tickets["Status"] == "Pending").sum())
            if not tickets.empty else 0
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            metric_card(
                "CHAT MESSAGES",
                len(chat),
                "Your saved chat messages"
            )

        with c2:

            metric_card(
                "SUPPORT REQUESTS",
                len(tickets),
                "Your submitted requests"
            )

        with c3:

            metric_card(
                "PENDING REQUESTS",
                pending,
                "Awaiting staff action"
            )

        st.divider()

        st.subheader("Available Banking Services")

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("""
            <div class="feature-card">
                <h3>💬 AI Banking Assistant</h3>
                <p>Ask banking questions and get AI-powered assistance.</p>
                <p class="orange-text">GENERATIVE AI + RAG</p>
            </div>
            """, unsafe_allow_html=True)

        with c2:

            st.markdown("""
            <div class="feature-card">
                <h3>👨‍💼 Human Support</h3>
                <p>Submit support requests and check their status.</p>
                <p class="orange-text">CUSTOMER SUPPORT</p>
            </div>
            """, unsafe_allow_html=True)

    # =====================================================
    # 15. CUSTOMER CHAT
    # =====================================================

    elif page == "Customer Chat":

        st.title("💬 Banking AI Assistant")

        st.write("Ask your banking question below.")

        messages = get_chat_history(user["id"])

        for message in messages:

            if message["role"] == "user":

                left, right = st.columns([2, 3])

                with right:

                    with st.container(border=True):

                        st.markdown("👤 **Customer**")
                        st.markdown(message["content"])

            else:

                left, right = st.columns([3, 2])

                with left:

                    with st.container(border=True):

                        st.markdown("🤖 **Banking AI Assistant**")
                        st.markdown(message["content"])

        response_language = st.selectbox("Response language", ["English", "Telugu", "Hindi"], key="chat_language")
        audio_file = st.audio_input("🎙️ Ask by voice (optional)")
        voice_question = ""
        if audio_file is not None:
            if st.button("Transcribe voice recording"):
                try:
                    voice_question = transcribe_audio(audio_file)
                    st.session_state["voice_question"] = voice_question
                except Exception as e:
                    st.warning("Voice transcription needs the optional faster-whisper package and its local model. " + str(e))
        if st.session_state.get("voice_question"):
            st.info("Transcribed: " + st.session_state["voice_question"])
        question = st.chat_input("Type your banking question...") or st.session_state.pop("voice_question", "")

        if question:

            save_chat_message(
                user["id"],
                "user",
                question
            )

            left, right = st.columns([2, 3])

            with right:

                with st.container(border=True):

                    st.markdown("👤 **Customer**")
                    st.markdown(question)

            assistant_message = ""
            ai_generated = 0
            predicted_intent = "Unknown"

            left, right = st.columns([3, 2])

            with left:

                with st.container(border=True):

                    st.markdown("🤖 **Banking AI Assistant**")

                    try:

                        with st.spinner("Preparing your answer..."):

                            model, intent_names = load_banking_model()

                            prediction = int(
                                model.predict([question])[0]
                            )

                            predicted_intent = intent_names[prediction]

                            result = search_documents(question)

                            if result:

                                retrieved_text = result["retrieved_text"]

                                answer = generate_answer(
                                    question,
                                    retrieved_text
                                )
                                answer = translate_text(answer, response_language)

                                if answer:
                                    source_names = ", ".join(result.get("sources", [result.get("source", "Banking knowledge base")]))
                                    assistant_message = answer + f"\n\n---\n**Knowledge source(s):** {source_names}  \n**Retrieval relevance:** {result.get('score', 'N/A')} (similarity score, not a guarantee of correctness)."
                                    ai_generated = 1
                                else:
                                    assistant_message = (
                                        "Sorry, I couldn't generate an answer. "
                                        "Please try again."
                                    )

                            else:

                                assistant_message = (
                                    "I couldn't find relevant information "
                                    "for your question. Please contact your "
                                    "bank through its official support channel."
                                )

                        st.markdown(assistant_message)

                    except Exception as error:

                        assistant_message = (
                            "Sorry, something went wrong while processing "
                            "your question. Please try again."
                        )

                        st.markdown(assistant_message)
                        st.caption(f"Technical detail: {error}")

            save_chat_message(
                user["id"],
                "assistant",
                assistant_message
            )

            save_analytics(
                predicted_intent,
                ai_response=ai_generated
            )

            st.rerun()

        st.divider()

        if st.button("🗑️ Clear My Chat History"):

            clear_chat_history(user["id"])
            st.rerun()

    # =====================================================
    # 16. CUSTOMER HUMAN SUPPORT
    # =====================================================

    elif page == "Human Support":

        st.title("👨‍💼 Human Support Centre")

        st.write(
            "Submit your issue to the bank support team."
        )

        with st.form("customer_support_form"):

            st.text_input(
                "Customer Name",
                value=user["full_name"],
                disabled=True
            )

            category = st.selectbox(
                "Issue Category",
                [
                    "Account Related",
                    "Card Related",
                    "Transaction Related",
                    "Payment Related",
                    "Loan Related",
                    "Other"
                ]
            )

            description = st.text_area(
                "Describe your issue"
            )

            submitted = st.form_submit_button(
                "Submit Support Request"
            )

            if submitted:

                if description.strip():

                    create_ticket(
                        user["id"],
                        category,
                        description.strip()
                    )

                    save_analytics(
                        category,
                        escalation=1
                    )

                    st.success(
                        "Your support request has been submitted."
                    )

                    st.info(
                        "Track the request and employee response "
                        "under My Support Requests."
                    )

                else:

                    st.warning(
                        "Please describe your issue."
                    )

    # =====================================================
    # 17. CUSTOMER SUPPORT HISTORY AND EMPLOYEE REPLIES
    # =====================================================

    elif page == "My Support Requests":

        st.title("📋 My Support Requests")

        tickets = get_customer_tickets(user["id"])

        if tickets.empty:

            st.info(
                "You haven't submitted any support requests yet."
            )

        else:

            for _, ticket in tickets.iterrows():

                with st.expander(
                    f"Ticket #{ticket['Ticket_ID']} - {ticket['Status']}"
                ):

                    st.write(
                        f"**Category:** {ticket['Category']}"
                    )

                    st.write(
                        f"**Issue:** {ticket['Description']}"
                    )

                    st.write(
                        f"**Status:** {ticket['Status']}"
                    )

                    st.write(
                        f"**Created:** {ticket['Created_At']}"
                    )

                    st.divider()

                    st.subheader("📨 Bank Employee Responses")

                    replies = get_ticket_replies(
                        int(ticket["Ticket_ID"])
                    )

                    if replies.empty:

                        st.info(
                            "Your request is waiting for an employee response."
                        )

                    else:

                        for _, reply in replies.iterrows():

                            st.success(
                                f"Response from {reply['Employee']}"
                            )

                            st.write(reply["Reply"])

                            st.caption(
                                reply["Reply_Time"]
                            )

    # =====================================================
    # 18. EMPLOYEE DASHBOARD
    # =====================================================

    elif page == "Fraud Protection":
        st.title("🛡️ Fraud & Scam Awareness")
        st.write("Paste a suspicious SMS, email or message. This is a screening aid, not a guaranteed fraud detector.")
        suspicious = st.text_area("Suspicious message", height=150, placeholder="Paste message text here. Do not include your OTP, PIN, password or full card number.")
        if st.button("Analyze message", type="primary") and suspicious.strip():
            result = detect_scam(suspicious)
            st.metric("Screening risk", result["level"], f"Rule score: {result['score']}/100")
            if result["signals"]: st.write("**Warning signs:** " + ", ".join(result["signals"]))
            else: st.info("No configured warning pattern was detected. This does not prove the message is safe.")
            st.warning("Do not click unexpected links or share OTPs, PINs, passwords or CVV. Verify using the bank's official app, website or phone number.")

    elif page == "AI Employee Copilot":
        st.title("🤖 AI Employee Copilot")
        st.caption("Drafting assistance only. Employee must verify and approve every response.")
        tickets = get_all_tickets()
        if tickets.empty: st.info("No tickets are available yet.")
        else:
            ticket_id = st.selectbox("Choose a support ticket", tickets["Ticket_ID"].tolist(), key="copilot_ticket")
            row = tickets[tickets["Ticket_ID"] == ticket_id].iloc[0]
            st.write(f"**Customer:** {row['Customer']}  |  **Category:** {row['Category']}")
            st.write("**Customer issue:** " + str(row["Description"]))
            st.write("**Suggested priority:** " + ticket_priority(str(row["Category"]), str(row["Description"])))
            if st.button("Generate summary and suggested reply", type="primary"):
                try:
                    with st.spinner("Preparing employee assistance..."):
                        draft = employee_copilot(str(row["Category"]), str(row["Description"]))
                    st.session_state["copilot_draft"] = draft
                    audit_event(user["id"], "AI_COPILOT_DRAFT", f"Ticket {ticket_id}")
                except Exception as e: st.error("Local Ollama is not ready. Start Ollama and pull qwen2.5:3b. Details: " + str(e))
            if st.session_state.get("copilot_draft"):
                st.text_area("AI draft – review and edit before sending", key="copilot_draft", height=220)

    elif page == "Security Audit":
        st.title("🔐 Security Audit Log")
        st.caption("Shows recent employee/admin actions recorded by this demo application.")
        with get_db() as conn:
            logs = pd.read_sql_query("SELECT audit_logs.id, users.username, audit_logs.action, audit_logs.details, audit_logs.created_at FROM audit_logs LEFT JOIN users ON users.id=audit_logs.user_id ORDER BY audit_logs.id DESC LIMIT 200", conn)
        st.dataframe(logs, use_container_width=True, hide_index=True)

    elif page == "Employee Dashboard":

        st.title("🏢 Employee Dashboard")

        st.write(
            f"Welcome, {user['full_name']}!"
        )

        data = get_analytics()
        tickets = get_all_tickets()

        total_queries = (
            int(data["Queries"].sum())
            if not data.empty else 0
        )

        total_ai = (
            int(data["AI_Responses"].sum())
            if not data.empty else 0
        )

        total_escalations = (
            int(data["Escalations"].sum())
            if not data.empty else 0
        )

        pending = (
            int((tickets["Status"] == "Pending").sum())
            if not tickets.empty else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            metric_card(
                "CUSTOMER QUERIES",
                total_queries,
                "Recorded questions"
            )

        with c2:

            metric_card(
                "AI RESPONSES",
                total_ai,
                "AI-generated responses"
            )

        with c3:

            metric_card(
                "ESCALATIONS",
                total_escalations,
                "Support requests"
            )

        with c4:

            metric_card(
                "PENDING TICKETS",
                pending,
                "Awaiting employee action"
            )

        st.divider()

        st.subheader("Recent Customer Support Requests")

        if tickets.empty:

            st.info("No support requests available.")

        else:

            st.dataframe(
                tickets.head(10),
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.info(
            "Open Manage Support Requests to respond to customers "
            "and update their ticket status."
        )

    # =====================================================
    # 19. EMPLOYEE SUPPORT MANAGEMENT AND REPLIES
    # =====================================================

    elif page == "Manage Support Requests":

        st.title("📨 Manage Customer Support Requests")

        tickets = get_all_tickets()

        if tickets.empty:

            st.info("No customer support requests available.")

        else:

            st.subheader("All Customer Requests")

            st.dataframe(
                tickets,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("💬 Reply to Customer")

            ticket_ids = tickets["Ticket_ID"].tolist()

            selected_ticket = st.selectbox(
                "Select Ticket ID",
                ticket_ids,
                key="reply_ticket"
            )

            selected_data = tickets[
                tickets["Ticket_ID"] == selected_ticket
            ].iloc[0]

            st.write(
                f"**Customer:** {selected_data['Customer']}"
            )

            st.write(
                f"**Username:** {selected_data['Username']}"
            )

            st.write(
                f"**Category:** {selected_data['Category']}"
            )

            st.write(
                f"**Customer Issue:** {selected_data['Description']}"
            )

            st.write(
                f"**Current Status:** {selected_data['Status']}"
            )

            st.divider()

            st.subheader("Previous Employee Replies")

            previous_replies = get_ticket_replies(
                int(selected_ticket)
            )

            if previous_replies.empty:

                st.info("No employee replies yet.")

            else:

                for _, reply_row in previous_replies.iterrows():

                    with st.chat_message("assistant"):

                        st.markdown(
                            f"**{reply_row['Employee']}**"
                        )

                        st.write(reply_row["Reply"])

                        st.caption(reply_row["Reply_Time"])

            st.divider()

            st.subheader("Send a New Response")

            with st.form("employee_reply_form"):

                employee_reply = st.text_area(
                    "Write your response to the customer",
                    placeholder="Enter your response here..."
                )

                new_status = st.selectbox(
                    "Update Request Status",
                    [
                        "Pending",
                        "In Progress",
                        "Resolved",
                        "Rejected"
                    ]
                )

                submitted = st.form_submit_button(
                    "📩 Send Reply and Update Status"
                )

                if submitted:

                    if not employee_reply.strip():

                        st.warning(
                            "Please enter a reply before submitting."
                        )

                    else:

                        save_ticket_reply(
                            int(selected_ticket),
                            user["id"],
                            employee_reply.strip()
                        )
                        audit_event(user["id"], "TICKET_REPLY", f"Ticket {selected_ticket}; status {new_status}")

                        update_ticket(
                            int(selected_ticket),
                            new_status
                        )

                        st.success(
                            "Employee reply saved and ticket status updated."
                        )

                        st.rerun()

    # =====================================================
    # 20. EMPLOYEE ANALYTICS DASHBOARD
    # =====================================================

    elif page == "Analytics":

        st.title("📊 Banking Analytics Dashboard")

        st.write(
            "Analytics generated from recorded customer interactions."
        )

        data = get_analytics()
        tickets_for_metrics = get_all_tickets()
        total_ticket_count = len(tickets_for_metrics)
        resolved_count = int((tickets_for_metrics["Status"] == "Resolved").sum()) if not tickets_for_metrics.empty else 0
        pending_count = int(tickets_for_metrics["Status"].isin(["Pending", "In Progress"]).sum()) if not tickets_for_metrics.empty else 0
        priority_counts = tickets_for_metrics["Priority"].value_counts() if not tickets_for_metrics.empty and "Priority" in tickets_for_metrics else pd.Series(dtype=int)
        m1, m2, m3 = st.columns(3)
        m1.metric("TOTAL SUPPORT TICKETS", total_ticket_count)
        m2.metric("RESOLVED TICKETS", resolved_count)
        m3.metric("OPEN TICKETS", pending_count)
        if total_ticket_count:
            st.metric("Ticket resolution rate", f"{resolved_count / total_ticket_count * 100:.1f}%")
            if not priority_counts.empty:
                st.subheader("Ticket priority distribution")
                st.bar_chart(priority_counts)

        if data.empty:

            st.info(
                "No customer interaction records available."
            )

        else:

            total_queries = int(data["Queries"].sum())
            total_ai = int(data["AI_Responses"].sum())
            total_escalations = int(data["Escalations"].sum())

            c1, c2, c3 = st.columns(3)

            with c1:

                metric_card(
                    "TOTAL QUERIES",
                    total_queries,
                    "Recorded customer questions"
                )

            with c2:

                metric_card(
                    "AI RESPONSES",
                    total_ai,
                    "Successful AI responses"
                )

            with c3:

                metric_card(
                    "ESCALATIONS",
                    total_escalations,
                    "Support requests"
                )

            st.divider()

            summary = data.groupby(
                "Category",
                as_index=False
            ).agg({
                "Queries": "sum",
                "AI_Responses": "sum",
                "Escalations": "sum"
            })

            st.subheader("1. Customer Query Distribution")

            query_data = summary[
                summary["Queries"] > 0
            ]

            if not query_data.empty:

                fig = px.bar(
                    query_data,
                    x="Category",
                    y="Queries",
                    color="Category",
                    text="Queries",
                    title="Actual Customer Queries"
                )

                fig.update_layout(
                    height=450,
                    paper_bgcolor=BONE,
                    plot_bgcolor=BONE,
                    font_color=INK,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            st.subheader("2. Interactive 3D Support Analysis")

            fig3d = px.scatter_3d(
                summary,
                x="Queries",
                y="AI_Responses",
                z="Escalations",
                color="Category",
                size="Queries",
                hover_name="Category",
                title="Customer Support Performance"
            )

            fig3d.update_layout(
                height=650,
                paper_bgcolor=BONE,
                font_color=INK
            )

            st.plotly_chart(
                fig3d,
                use_container_width=True
            )

            st.divider()

            st.subheader("3. Customer Queries vs AI Responses")

            fig2 = px.bar(
                summary,
                x="Category",
                y=["Queries", "AI_Responses"],
                barmode="group",
                title="Queries and AI Responses"
            )

            fig2.update_layout(
                height=450,
                paper_bgcolor=BONE,
                plot_bgcolor=BONE,
                font_color=INK
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            st.divider()

            st.subheader("4. Actual Customer Interaction Records")

            st.dataframe(
                data.sort_values(
                    "Timestamp",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            if st.button("🔄 Refresh Analytics"):
                st.rerun()

    # =====================================================
    # 21. CUSTOMER INTERACTION RECORDS
    # =====================================================

    elif page == "Customer Interactions":

        st.title("👥 Customer Interaction Records")

        with get_db() as conn:

            customers = pd.read_sql_query("""
                SELECT
                    id AS Customer_ID,
                    full_name AS Customer_Name,
                    username AS Username,
                    created_at AS Registered_At
                FROM users
                WHERE role = 'customer'
                ORDER BY id DESC
            """, conn)

        if customers.empty:

            st.info("No registered customers yet.")

        else:

            st.dataframe(
                customers,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Customer Chat History")

            selected_customer = st.selectbox(
                "Select Customer",
                customers["Customer_ID"].tolist()
            )

            with get_db() as conn:

                history = pd.read_sql_query("""
                    SELECT
                        role AS Role,
                        message AS Message,
                        created_at AS Timestamp
                    FROM chat_messages
                    WHERE customer_id = ?
                    ORDER BY id DESC
                """, conn, params=(int(selected_customer),))

            if history.empty:

                st.info("No chat history for this customer.")

            else:

                st.dataframe(
                    history,
                    use_container_width=True,
                    hide_index=True
                )

    # =====================================================
    # 22. ADMIN EMPLOYEE MANAGEMENT
    # =====================================================

    elif page == "Manage Employees" and role == "admin":

        st.title("👨‍💼 Employee Account Management")

        st.write(
            "Only administrators can create employee accounts."
        )

        st.subheader("Create New Employee")

        with st.form("create_employee_form"):

            employee_name = st.text_input(
                "Employee Full Name"
            )

            employee_username = st.text_input(
                "Employee Username"
            )

            employee_password = st.text_input(
                "Temporary Password",
                type="password"
            )

            create_employee = st.form_submit_button(
                "Create Employee Account"
            )

            if create_employee:

                success, message = create_user(
                    employee_username,
                    employee_name,
                    employee_password,
                    "employee"
                )

                if success:

                    st.success(message)

                else:

                    st.error(message)

        st.divider()

        st.subheader("Registered Employees")

        with get_db() as conn:

            employees = pd.read_sql_query("""
                SELECT
                    id AS Employee_ID,
                    full_name AS Employee_Name,
                    username AS Username,
                    created_at AS Created_At
                FROM users
                WHERE role = 'employee'
                ORDER BY id DESC
            """, conn)

        if employees.empty:

            st.info("No employee accounts created yet.")

        else:

            st.dataframe(
                employees,
                use_container_width=True,
                hide_index=True
            )

    # =====================================================
    # 23. FOOTER
    # =====================================================

    st.divider()

    st.markdown(f"""
    <div style="
        text-align:center;
        padding:25px;
        background:{INK};
        border-radius:15px;
    ">
        <h3 style="color:{BONE};">🏦 BANKING AI COPILOT</h3>
        <p style="color:{BONE};">
            Intelligent Customer Support Platform
        </p>
        <p style="color:{ORANGE};font-weight:bold;">
            SECURE • SMART • RELIABLE
        </p>
    </div>
    """, unsafe_allow_html=True)

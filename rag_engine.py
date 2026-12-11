
import os
import requests
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_FOLDER = "banking_docs"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
HF_MODEL = os.getenv("HF_MODEL", "google/flan-t5-base")


# ==================================================
# EXPANDED BANKING KNOWLEDGE BASE
# ==================================================

BANKING_KNOWLEDGE = [

    # 1. ACCOUNTS

    {"topic": "Account Opening", "text": """
ACCOUNT OPENING:
Customers can open a bank account through an eligible
bank branch or the bank's official digital channels.
Choose an account type, check eligibility, submit the
required application and complete identity verification.
Documents and procedures depend on the bank.
"""},

    {"topic": "Savings Account", "text": """
SAVINGS ACCOUNT:
A savings account is used to deposit money and maintain
personal savings. Customers can deposit, withdraw,
transfer money and check balances. Interest rates,
minimum balance requirements and charges vary by bank.
"""},

    {"topic": "Current Account", "text": """
CURRENT ACCOUNT:
A current account is generally designed for businesses
and customers who need frequent transactions. Features,
transaction limits, minimum balances and charges depend
on the bank.
"""},

    {"topic": "Salary Account", "text": """
SALARY ACCOUNT:
A salary account is generally opened through an employer
for receiving salary payments. Benefits, minimum balance
rules and conversion conditions depend on the bank and
employment arrangement.
"""},

    {"topic": "Joint Account", "text": """
JOINT ACCOUNT:
A joint account is operated by two or more account
holders. Operating instructions may include joint
operation or either-or-survivor arrangements.
The selected operating mandate determines how transactions
and account changes are authorized.
"""},

    {"topic": "Minor Account", "text": """
MINOR ACCOUNT:
Banks may offer accounts for minors subject to age,
guardian and documentation requirements. Account
operation rules and facilities depend on the bank.
"""},

    {"topic": "Account Closure", "text": """
ACCOUNT CLOSURE:
Customers who want to close an account should contact
their bank through an official branch or supported
digital channel. They should check outstanding charges,
pending transactions, linked payments and required
documents before submitting a closure request.
"""},

    {"topic": "Account Frozen", "text": """
FROZEN ACCOUNT:
An account may be restricted because of verification,
security concerns, legal instructions or other reasons.
Customers should contact their bank through official
support to understand the restriction and required steps.
Never attempt to bypass account security controls.
"""},

    {"topic": "Dormant Account", "text": """
DORMANT ACCOUNT:
An account may become inactive after a period without
customer-initiated transactions, according to bank
rules. Contact the bank to check account status and
complete any required reactivation or verification.
"""},

    {"topic": "Account Balance", "text": """
ACCOUNT BALANCE:
Customers can check their available balance through
official mobile banking, internet banking, ATM services
or a bank branch. Available balance and ledger balance
may differ because of pending transactions or holds.
"""},

    {"topic": "Minimum Balance", "text": """
MINIMUM BALANCE:
Some bank accounts require customers to maintain a
specified minimum balance. Requirements and non-maintenance
charges depend on account type and bank policy. Check
the official schedule of charges.
"""},

    {"topic": "Account Details Update", "text": """
ACCOUNT DETAILS UPDATE:
Customers may request changes to eligible account details
through the bank's official application, website or
branch. Identity verification and supporting documents
may be required.
"""},

    {"topic": "Mobile Number Update", "text": """
MOBILE NUMBER UPDATE:
Customers can request a registered mobile number change
through the bank's approved verification process.
The bank may require branch verification, ATM
verification or other authorized methods.
"""},

    {"topic": "Email Update", "text": """
EMAIL UPDATE:
Customers can update their registered email address
through supported banking channels. The bank may
require identity verification before applying the change.
"""},

    {"topic": "Nominee Registration", "text": """
NOMINEE REGISTRATION:
Customers can register or update a nominee for eligible
bank accounts and deposits. The bank provides the
required nomination process and forms. Nomination
rules depend on the account and applicable regulations.
"""},

    # 2. KYC AND DOCUMENTS

    {"topic": "KYC", "text": """
KYC VERIFICATION:
KYC means Know Your Customer. Banks verify customer
identity and address to meet applicable requirements.
Customers should use accepted documents and follow
the bank's official KYC instructions.
"""},

    {"topic": "KYC Update", "text": """
KYC UPDATE:
Customers may need to update identity or address
information when requested by their bank. Use official
bank channels and submit only the documents requested
through the verified process.
"""},

    {"topic": "KYC Pending", "text": """
KYC PENDING:
If KYC verification is pending, check the bank's
official application or contact support to identify
missing documents or verification steps. Account
services may be restricted until verification is complete.
"""},

    {"topic": "Address Proof", "text": """
ADDRESS PROOF:
Banks may request an accepted address proof document
for account opening or updating customer details.
Accepted documents and formats depend on bank rules
and applicable regulations.
"""},

    {"topic": "Identity Verification", "text": """
IDENTITY VERIFICATION:
Banks use identity verification to confirm customer
details and protect accounts. Customers should complete
verification only through official banking channels.
Never share OTPs or passwords with another person.
"""},

    # 3. DEBIT CARDS AND CREDIT CARDS

    {"topic": "Debit Card", "text": """
DEBIT CARD:
A debit card allows customers to make purchases,
withdraw cash and perform supported online transactions
using funds in their bank account. Limits and charges
depend on the bank.
"""},

    {"topic": "Debit Card Blocking", "text": """
DEBIT CARD BLOCKING:
If a debit card is lost, stolen or suspected of
unauthorized use, immediately block or disable it
through the bank's official application, internet
banking or customer support. Report suspicious activity.
"""},

    {"topic": "Debit Card Replacement", "text": """
DEBIT CARD REPLACEMENT:
Customers can request a replacement card through
official banking channels if a card is damaged, lost
or expired. Replacement charges and delivery procedures
depend on the bank.
"""},

    {"topic": "Debit Card Not Working", "text": """
DEBIT CARD NOT WORKING:
Check whether the card is active, expired, damaged or
restricted. Check transaction limits and supported
payment settings. If the issue continues, contact
the bank through official support.
"""},

    {"topic": "Credit Card", "text": """
CREDIT CARD:
A credit card allows eligible customers to make
purchases using a credit limit provided by the issuer.
Customers should review billing statements, payment
dates, interest rates and applicable charges.
"""},

    {"topic": "Credit Card Application", "text": """
CREDIT CARD APPLICATION:
Customers can apply through an issuer's official
website, application or branch. Eligibility, income
requirements, documentation and approval depend on
the card issuer.
"""},

    {"topic": "Credit Card Bill", "text": """
CREDIT CARD BILL:
Customers can view their credit card statement through
the issuer's official application or website. It
contains transactions, outstanding amounts, minimum
due and payment due date.
"""},

    {"topic": "Credit Card Payment", "text": """
CREDIT CARD PAYMENT:
Customers can pay credit card bills using supported
bank transfers, UPI or other payment methods offered
by the issuer. Check the payment confirmation and
statement to verify that the payment was credited.
"""},

    {"topic": "Credit Card Limit", "text": """
CREDIT CARD LIMIT:
A credit limit is the maximum amount available for
eligible spending on a credit card. Customers can
request a limit review, but approval depends on the
issuer's assessment.
"""},

    {"topic": "Credit Card Refund", "text": """
CREDIT CARD REFUND:
Refunds for credit card purchases are generally
processed through the merchant and card issuer.
Customers should check the statement and contact
the merchant or issuer if a refund is delayed.
"""},

    {"topic": "Credit Card Dispute", "text": """
CREDIT CARD DISPUTE:
Customers who notice an incorrect or unauthorized
credit card transaction should contact the issuer
through official support and raise a dispute.
Keep the transaction reference and complaint number.
"""},

    # 4. ATM AND CASH

    {"topic": "ATM Cash Withdrawal", "text": """
ATM CASH WITHDRAWAL:
Customers can withdraw cash using an active debit
card or supported ATM withdrawal method. Daily limits,
charges and available services depend on the bank.
"""},

    {"topic": "ATM Cash Not Received", "text": """
ATM CASH NOT RECEIVED:
If an ATM debits an account but does not dispense cash,
check the transaction history and retain the ATM
location, date, amount and transaction reference.
Raise a complaint through official bank support.
"""},

    {"topic": "ATM Card Retained", "text": """
ATM CARD RETAINED:
If an ATM retains a card, contact the bank using its
official support channel. Follow instructions for
blocking or replacing the card. Do not share the PIN.
"""},

    {"topic": "ATM Balance", "text": """
ATM BALANCE:
Customers may check their account balance at supported
ATMs using their card and secure PIN. Never disclose
the PIN to another person.
"""},

    # 5. PAYMENTS AND TRANSFERS

    {"topic": "Bank Transfer", "text": """
BANK TRANSFER:
Customers can transfer money using supported services
such as NEFT, RTGS, IMPS or UPI. Check transaction
history and use the reference number to track a transfer.
Contact official bank support for unresolved issues.
"""},

    {"topic": "NEFT", "text": """
NEFT:
National Electronic Funds Transfer is an electronic
bank transfer service in India. Customers can initiate
eligible transfers through supported banking channels.
Check beneficiary details and transaction status.
"""},

    {"topic": "RTGS", "text": """
RTGS:
Real Time Gross Settlement is used for eligible
high-value electronic fund transfers in India.
Customers should verify the beneficiary details and
applicable transaction requirements with their bank.
"""},

    {"topic": "IMPS", "text": """
IMPS:
Immediate Payment Service supports electronic
interbank fund transfers in India. Availability,
limits and charges depend on the participating bank
and applicable service rules.
"""},

    {"topic": "UPI", "text": """
UPI:
Unified Payments Interface allows customers to make
supported bank-to-bank payments through UPI applications.
Verify the recipient before payment. Never share
your UPI PIN or OTP.
"""},

    {"topic": "UPI PIN", "text": """
UPI PIN:
A UPI PIN is used to authorize eligible UPI transactions.
Never share it with anyone. A UPI PIN is not needed
to receive money. Use the official application to
manage or reset it securely.
"""},

    {"topic": "UPI Pending", "text": """
UPI PENDING:
If a UPI payment shows pending, check transaction
history in the payment application and bank account.
Avoid repeating the payment until its status is clear.
Contact official support if it remains unresolved.
"""},

    {"topic": "UPI Failed", "text": """
UPI FAILED:
For a failed UPI payment, check whether money was
debited and review the transaction status. Save the
reference number and raise a complaint through the
payment application or bank if necessary.
"""},

    {"topic": "Money Debited", "text": """
MONEY DEBITED:
If money is debited but the recipient has not received
it, check the transaction status and reference number.
Contact the bank or payment provider through official
support for investigation.
"""},

    {"topic": "Wrong Transfer", "text": """
WRONG TRANSFER:
If money was sent to an incorrect recipient, contact
the bank immediately through official support and
report the transaction. Provide the transaction
reference. Recovery is subject to investigation and
applicable rules.
"""},

    {"topic": "Beneficiary Addition", "text": """
BENEFICIARY ADDITION:
A beneficiary is a saved recipient for fund transfers.
Customers can add beneficiaries through supported
banking channels after completing the required
verification. Follow the bank's security instructions.
"""},

    {"topic": "International Transfer", "text": """
INTERNATIONAL TRANSFER:
International transfers may require recipient bank
details, SWIFT or other applicable information.
Exchange rates, transfer fees, limits and processing
requirements depend on the bank and destination country.
"""},

    {"topic": "Standing Instructions", "text": """
STANDING INSTRUCTIONS:
Standing instructions allow eligible recurring
payments or transfers to be scheduled automatically.
Customers should review the amount, frequency,
recipient and cancellation conditions.
"""},

    {"topic": "Auto Debit", "text": """
AUTO DEBIT:
Auto debit allows an authorized payment to be collected
automatically from an account. Customers can review
active mandates and use official banking channels
to manage or cancel eligible instructions.
"""},

    # 6. REFUNDS AND TRANSACTION ISSUES

    {"topic": "Failed Transaction", "text": """
FAILED TRANSACTION:
If a payment fails, check transaction history and
whether money was debited. Save the transaction
reference number and contact the bank or payment
provider through official support if unresolved.
"""},

    {"topic": "Pending Transaction", "text": """
PENDING TRANSACTION:
A pending transaction has not reached a final status.
Check the bank's transaction history and avoid
repeating the payment until the status is confirmed.
Contact official support for further investigation.
"""},

    {"topic": "Refund Status", "text": """
REFUND STATUS:
Customers can check refunds through their bank account,
card statement or merchant account. If delayed, contact
the merchant or bank with the original transaction
reference. Refund timelines depend on the payment method.
"""},

    {"topic": "Duplicate Transaction", "text": """
DUPLICATE TRANSACTION:
If a payment appears more than once, review the
transaction history and compare reference numbers.
Report suspected duplicate debits through official
bank support.
"""},

    {"topic": "Unauthorized Transaction", "text": """
UNAUTHORIZED TRANSACTION:
If an account shows an unauthorized transaction,
contact the bank immediately through official channels
to report it and secure the account. Follow the bank's
instructions and preserve transaction details.
"""},

    {"topic": "Transaction History", "text": """
TRANSACTION HISTORY:
Customers can view account transactions through
mobile banking, internet banking or statements.
Available filters may include date, amount and
transaction type.
"""},

    {"topic": "Transaction Reference", "text": """
TRANSACTION REFERENCE:
A transaction reference number identifies a payment
or transfer. Customers can use it when tracking
payments or raising complaints with their bank.
"""},

    # 7. LOANS

    {"topic": "Loan Application", "text": """
LOAN APPLICATION:
Customers can apply for eligible loans through a
bank's official website, application or branch.
Eligibility, documents, interest rates and approval
depend on the bank's lending criteria.
"""},

    {"topic": "Personal Loan", "text": """
PERSONAL LOAN:
A personal loan is generally an unsecured loan offered
subject to eligibility and credit assessment.
Customers should compare interest rates, fees,
repayment terms and total repayment obligations.
"""},

    {"topic": "Home Loan", "text": """
HOME LOAN:
A home loan helps eligible customers finance a property
purchase or construction. Requirements may include
income verification, property documents and credit
assessment. Terms depend on the lender.
"""},

    {"topic": "Education Loan", "text": """
EDUCATION LOAN:
Education loans may help eligible students finance
approved education expenses. Eligibility, co-applicant
requirements, interest rates and repayment terms depend
on the lender and applicable schemes.
"""},

    {"topic": "Vehicle Loan", "text": """
VEHICLE LOAN:
Vehicle loans may finance eligible new or used vehicle
purchases. Customers should check the down payment,
interest rate, repayment schedule and applicable charges.
"""},

    {"topic": "Loan EMI", "text": """
LOAN EMI:
EMI means Equated Monthly Instalment. It is a periodic
payment towards loan repayment. EMI depends on loan
amount, interest rate and repayment period.
"""},

    {"topic": "Loan Repayment", "text": """
LOAN REPAYMENT:
Customers can review their repayment schedule and
outstanding amount through official banking channels.
Payment methods and due dates depend on the loan
agreement.
"""},

    {"topic": "Loan Foreclosure", "text": """
LOAN FORECLOSURE:
Loan foreclosure means repaying the outstanding loan
before the scheduled end date. Customers should request
a foreclosure statement and check applicable charges
and conditions with the lender.
"""},

    {"topic": "Loan Interest Rate", "text": """
LOAN INTEREST RATE:
Loan interest rates may be fixed or floating, depending
on the product. Actual rates depend on the lender,
loan type, eligibility and applicable terms.
"""},

    {"topic": "Loan Statement", "text": """
LOAN STATEMENT:
A loan statement provides details of repayments,
outstanding principal, interest and other entries.
Customers can request it through official banking
channels.
"""},

    # 8. DEPOSITS AND INVESTMENTS

    {"topic": "Fixed Deposit", "text": """
FIXED DEPOSIT:
A fixed deposit allows customers to deposit money
for a selected period at an applicable interest rate.
Rates, tenure, premature withdrawal rules and penalties
depend on the bank.
"""},

    {"topic": "Recurring Deposit", "text": """
RECURRING DEPOSIT:
A recurring deposit allows customers to deposit a
fixed amount at regular intervals for a selected
period. Interest and account conditions depend on
the bank's product terms.
"""},

    {"topic": "Deposit Interest", "text": """
DEPOSIT INTEREST:
Interest on savings accounts and deposits depends on
the bank's published rates, account type and applicable
conditions. Check the official rate schedule for
current information.
"""},

    {"topic": "Premature Deposit Withdrawal", "text": """
PREMATURE DEPOSIT WITHDRAWAL:
Customers may request early withdrawal of eligible
fixed or recurring deposits. The bank's rules may
include reduced interest or penalties. Check the
deposit terms before requesting withdrawal.
"""},

    # 9. DIGITAL BANKING

    {"topic": "Internet Banking", "text": """
INTERNET BANKING:
Internet banking provides supported account services
through a bank's official website. Customers may
check balances, transfer money, download statements
and manage certain services.
"""},

    {"topic": "Mobile Banking", "text": """
MOBILE BANKING:
Mobile banking provides supported banking services
through the bank's official mobile application.
Customers should download the application from
official app stores and protect their login details.
"""},

    {"topic": "Login Problem", "text": """
LOGIN PROBLEM:
If banking login fails, check the official application
or website, internet connection and account access
instructions. Use the official password recovery
process. Never share OTPs or passwords.
"""},

    {"topic": "Password Reset", "text": """
PASSWORD RESET:
Customers can reset eligible banking passwords through
the official website or application using the bank's
verification process. Never share the new password
or OTP with anyone.
"""},

    {"topic": "MPIN Reset", "text": """
MPIN RESET:
Customers can reset a mobile banking MPIN using the
bank's official application and verification process.
Do not disclose the MPIN or OTP to another person.
"""},

    {"topic": "Bank Statement", "text": """
BANK STATEMENT:
Customers can download or request account statements
through supported mobile banking, internet banking
or branch services. Select the required date range.
"""},

    {"topic": "Digital Banking Security", "text": """
DIGITAL BANKING SECURITY:
Use official bank websites and applications. Protect
passwords, PINs and OTPs. Avoid suspicious links and
never install unknown applications at another person's
request. Report suspicious activity immediately.
"""},

    # 10. CHEQUES

    {"topic": "Cheque Deposit", "text": """
CHEQUE DEPOSIT:
Customers can deposit eligible cheques through a
branch or supported cheque deposit facility.
Processing and clearing depend on the cheque,
banking arrangements and applicable rules.
"""},

    {"topic": "Cheque Status", "text": """
CHEQUE STATUS:
Customers can check cheque clearing or deposit status
through available banking channels. Keep the cheque
number and deposit details for reference.
"""},

    {"topic": "Cheque Bounce", "text": """
CHEQUE BOUNCE:
A cheque may be returned unpaid for several reasons,
including insufficient funds or incorrect details.
Customers should check the return reason and contact
their bank for guidance.
"""},

    {"topic": "Stop Cheque", "text": """
STOP CHEQUE:
Customers may request a stop-payment instruction
for an eligible cheque through official bank channels.
The request must follow the bank's process and timing
requirements.
"""},

    # 11. COMPLAINTS AND FRAUD

    {"topic": "Customer Complaint", "text": """
CUSTOMER COMPLAINT:
Customers can raise complaints through the bank's
official application, website, customer support or
branch. Keep the complaint reference number and
supporting transaction details.
"""},

    {"topic": "Complaint Status", "text": """
COMPLAINT STATUS:
Customers can track complaints using the reference
number provided by the bank. Contact official support
if an update is not available.
"""},

    {"topic": "Fraud Reporting", "text": """
FRAUD REPORTING:
Customers who notice suspicious or unauthorized
activity should immediately contact their bank through
official channels and follow its security instructions.
In India, cyber financial fraud can also be reported
through the official national cybercrime reporting
channels.
"""},

    {"topic": "Phishing", "text": """
PHISHING:
Phishing involves deceptive messages or websites
designed to obtain sensitive information. Do not
click suspicious links or share passwords, PINs or
OTPs. Verify messages through official bank channels.
"""},

    {"topic": "Account Security", "text": """
ACCOUNT SECURITY:
Use strong unique passwords, protect your PIN and
OTP, enable available security notifications and
review transactions regularly. Report suspicious
account activity to the bank immediately.
"""},

    # 12. BANK SERVICES

    {"topic": "Bank Working Hours", "text": """
BANK WORKING HOURS:
Branch working hours vary by bank, branch, location
and holidays. Check the specific branch's official
information before visiting.
"""},

    {"topic": "Bank Holidays", "text": """
BANK HOLIDAYS:
Bank holidays vary by state and official holiday
calendar. Check the Reserve Bank of India's published
holiday information or the bank's official website.
"""},

    {"topic": "Service Charges", "text": """
BANK SERVICE CHARGES:
Banks may charge for selected services, transactions,
cards, account maintenance and other facilities.
Charges depend on account type and the bank's
published schedule of charges.
"""},

    {"topic": "Customer Care", "text": """
CUSTOMER CARE:
Contact your bank using the customer care number,
official website, mobile application or branch details
published by the bank. Do not rely on unverified
phone numbers from random websites or messages.
"""},

    {"topic": "Bank Branch", "text": """
BANK BRANCH:
Customers can visit a bank branch for services that
require in-person verification or assistance. Check
the branch address, services and working hours through
the bank's official website.
"""},

    {"topic": "IFSC Code", "text": """
IFSC CODE:
An IFSC is an identifier used to identify a bank
branch for electronic transfers in India. Customers
should verify the IFSC and beneficiary account details
before initiating a transfer.
"""},

    {"topic": "SWIFT Code", "text": """
SWIFT CODE:
A SWIFT or BIC code identifies a financial institution
for international financial messaging. Customers
should obtain the correct details from their bank
before making an international transfer.
"""},

    {"topic": "Bank Merger", "text": """
BANK MERGER:
When banks merge, account and service arrangements
may change according to official transition instructions.
Customers should follow notices from their bank and
verify updated branch or account information.
"""},

]


# ==================================================
# LOAD KNOWLEDGE BASE AND TEXT DOCUMENTS
# ==================================================

def load_documents():

    documents = BANKING_KNOWLEDGE.copy()

    if not os.path.exists(DOCS_FOLDER):
        return documents

    for filename in os.listdir(DOCS_FOLDER):

        if filename.lower().endswith(".txt"):

            path = os.path.join(DOCS_FOLDER, filename)

            try:

                with open(path, "r", encoding="utf-8") as file:
                    content = file.read()

                sections = content.split("\n\n")

                for section in sections:

                    section = section.strip()

                    if section:

                        documents.append({
                            "topic": filename,
                            "text": section,
                            "source": filename
                        })

            except Exception:
                continue

    return documents


# ==================================================
# SEARCH RELEVANT BANKING INFORMATION
# ==================================================

def search_documents(question):

    documents = load_documents()

    if not documents:
        return None

    texts = [doc["text"] for doc in documents]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    try:

        vectors = vectorizer.fit_transform(
            texts + [question]
        )

    except ValueError:
        return None

    question_vector = vectors[-1]
    knowledge_vectors = vectors[:-1]

    scores = cosine_similarity(
        question_vector,
        knowledge_vectors
    ).flatten()

    best_indices = scores.argsort()[::-1]

    # Avoid sending unrelated information to the AI
    if len(best_indices) == 0 or scores[best_indices[0]] < 0.035:
        return None

    relevant_sections = []
    relevant_sources = []

    for index in best_indices[:4]:

        if scores[index] >= 0.025:

            relevant_sections.append(
                documents[index]["text"]
            )
            relevant_sources.append(documents[index].get("source") or documents[index].get("topic", "Banking Knowledge Base"))

    if not relevant_sections:
        return None

    best_index = best_indices[0]

    return {
        "retrieved_text": "\n\n".join(relevant_sections),
        "answer": "\n\n".join(relevant_sections),
        "source": documents[best_index].get("source") or documents[best_index].get("topic", "Banking Knowledge Base"),
        "sources": list(dict.fromkeys(relevant_sources)),
        "score": round(float(scores[best_index]), 3)
    }


# ==================================================
# GENERATE AI RESPONSE
# ==================================================

def generate_answer(question, retrieved_text, api_key=None):
    """
    Generate an answer with a local Ollama model first.
    If Ollama is unavailable, use a locally downloaded Hugging Face
    Transformers model. Neither option requires an API key.
    """
    system_rules = """
You are Banking AI Copilot, a professional banking customer support assistant.
Answer in simple, friendly English. Answer the exact question using only the
provided banking knowledge. Never invent bank-specific policies, fees, rates,
limits or processing times. Explain when details depend on the bank.
Never claim access to real bank accounts. Never request passwords, PINs, OTPs,
or full card details. If context is insufficient, say so and direct the user
to official bank support. Keep the answer concise and practical.
"""
    prompt = f"""{system_rules}

CUSTOMER QUESTION:
{question}

RELEVANT BANKING KNOWLEDGE:
{retrieved_text}

Write a direct answer to the customer:
"""

    # 1. Preferred: Ollama local model (no API key)
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_rules},
                    {"role": "user", "content":
                        f"Question: {question}\\n\\nBanking knowledge:\\n{retrieved_text}"}
                ],
                "options": {"temperature": 0.2, "num_predict": 350}
            },
            timeout=120
        )
        response.raise_for_status()
        answer = response.json().get("message", {}).get("content", "").strip()
        if answer:
            return answer
    except Exception:
        pass

    # 2. Fallback: Hugging Face Transformers running locally.
    # The model is downloaded from the public Hugging Face Hub on first run.
    try:
        from transformers import pipeline
        generator = _get_hf_generator()
        result = generator(
            prompt,
            max_new_tokens=180,
            do_sample=False,
            truncation=True
        )
        answer = result[0].get("generated_text", "").strip()
        if answer:
            return answer
    except Exception as error:
        raise RuntimeError(
            "Neither local AI provider is ready. Start Ollama and run "
            "'ollama pull qwen2.5:3b', or install the Hugging Face "
            f"dependencies and allow the model to download. Detail: {error}"
        )

    raise RuntimeError("The local AI model returned an empty response.")


_HF_GENERATOR = None

def _get_hf_generator():
    global _HF_GENERATOR
    if _HF_GENERATOR is None:
        from transformers import pipeline
        _HF_GENERATOR = pipeline(
            "text2text-generation",
            model=HF_MODEL,
            tokenizer=HF_MODEL
        )
    return _HF_GENERATOR

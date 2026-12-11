"""Local, API-key-free feature helpers for Banking AI Copilot."""
import re, requests, os
from datetime import datetime

OLLAMA_URL=os.getenv('OLLAMA_URL','http://localhost:11434')
OLLAMA_MODEL=os.getenv('OLLAMA_MODEL','qwen2.5:3b')


def ask_local(prompt, system='You are a careful banking support assistant. Never request or expose OTP, PIN, password, CVV, or full card details. Do not invent bank policy.'):
    r=requests.post(f'{OLLAMA_URL}/api/chat',json={'model':OLLAMA_MODEL,'stream':False,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}],'options':{'temperature':0.2,'num_predict':350}},timeout=120)
    r.raise_for_status()
    return r.json()['message']['content'].strip()


def detect_scam(text):
    rules={
      'OTP/PIN/password request':r'\b(otp|pin|cvv|password|passcode)\b',
      'Urgency or threat':r'\b(block(ed)?|suspend(ed)?|expire(s|d)?|urgent|immediately|within \d+ hours?)\b',
      'Suspicious link':r'(https?://|www\.|bit\.ly|tinyurl)',
      'Prize/reward lure':r'\b(prize|won|lottery|reward|cashback|free gift)\b',
      'Remote access request':r'\b(anydesk|teamviewer|screen sharing|remote access)\b',
      'Impersonation language':r'\b(bank officer|verify your account|kyc update|account verification)\b'
    }
    hits=[name for name,pat in rules.items() if re.search(pat,text,re.I)]
    score=min(100, len(hits)*22 + (15 if re.search(r'\b(click|share|send|call this number)\b',text,re.I) else 0))
    level='High' if score>=55 else 'Medium' if score>=25 else 'Low'
    return {'score':score,'level':level,'signals':hits}


def ticket_priority(category, description):
    text=(category+' '+description).lower()
    critical=['unauthorized','fraud','scam','stolen','account takeover','money stolen','unknown transaction']
    high=['atm cash not dispensed','debited but failed','failed transaction','card lost','card stolen','blocked card']
    if any(x in text for x in critical): return 'Critical'
    if any(x in text for x in high): return 'High'
    if any(x in text for x in ['payment','transfer','debit','credit','chargeback']): return 'Medium'
    return 'Low'


def employee_copilot(category, description):
    prompt=f'''Review this customer support ticket. Return: (1) a one-sentence summary, (2) recommended next steps, (3) a polite draft reply. Do not claim a transaction was verified or promise a refund. Ask for no secrets.\nCategory: {category}\nCustomer issue: {description}'''
    return ask_local(prompt)


def translate_text(text, language):
    if language=='English': return text
    return ask_local(f'Translate the following banking support response into {language}. Preserve meaning, use simple respectful language, do not add policy details:\n{text}', system='You are a precise banking customer-support translator. Output only the translation.')


def transcribe_audio(uploaded_file):
    """Optional offline transcription with faster-whisper; model downloads once."""
    from faster_whisper import WhisperModel
    import tempfile
    model=WhisperModel(os.getenv('WHISPER_MODEL','base'),device='cpu',compute_type='int8')
    suffix='.'+(uploaded_file.name.rsplit('.',1)[-1] if '.' in uploaded_file.name else 'wav')
    with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as f:
        f.write(uploaded_file.getvalue()); path=f.name
    try:
        segments,_=model.transcribe(path, vad_filter=True)
        return ' '.join(s.text.strip() for s in segments).strip()
    finally:
        try: os.remove(path)
        except OSError: pass

# Run Banking AI Copilot without API keys

The application now uses **Ollama locally first**, then falls back to a
**Hugging Face Transformers model running locally**. Neither needs a hosted
LLM API key. The first Hugging Face model download needs an internet
connection; later runs use the downloaded model cache.

## Recommended: Ollama

1. Install Ollama for Windows: https://ollama.com/download
2. Open PowerShell and run:

   ```powershell
   ollama pull qwen2.5:3b
   ```

3. Keep Ollama running. Confirm it works:

   ```powershell
   ollama run qwen2.5:3b
   ```

4. In another PowerShell window, open the project folder and install packages:

   ```powershell
   py -m venv .venv
   .venv\\Scripts\\activate
   pip install -r requirements-local-ai.txt
   ```

5. Start the application:

   ```powershell
   streamlit run app.py
   ```

The app sends the question and retrieved banking knowledge to the local
Ollama service at `http://localhost:11434`. No API key is sent or stored.

## Hugging Face local fallback

If Ollama is not running, the app attempts to load `google/flan-t5-base`
through the Transformers library. It downloads public model files from the
Hugging Face Hub on first use. This is a local model, not the hosted
Hugging Face Inference API, so no Hugging Face token/API key is required.

To select another compatible text-to-text model, set `HF_MODEL` in your
environment. The default is `google/flan-t5-base`.

## Important security cleanup

The original archive contained a Groq API key and an admin password in
`.streamlit/secrets.toml`. That file has been removed from this updated
project. Revoke/rotate the exposed Groq key immediately in the Groq account,
even if you no longer plan to use it. Change the admin password if it was
used anywhere. Do not commit `.env`, `secrets.toml`, passwords, or API keys.

## Notes

- Ollama is the recommended presentation/demo path because it is faster and
  more suitable for conversational answers than the small fallback model.
- The first Hugging Face model download requires internet access.
- The intent classifier and document retrieval remain as in your original
  project; only the answer-generation provider was changed.

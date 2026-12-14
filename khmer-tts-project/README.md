# Khmer Text-to-Speech (TTS) Studio — Fine-Tuning, Streamlit & Docker

End-to-end Khmer TTS project supporting:
- **Model A (Original Pretrained):** `facebook/mms-tts-khm`
- **Model B (Fine-Tuned — Optional):** `facebook/mms-tts-khm` fine-tuned on the **DDD Cambodia Khmer Speech Dataset**

## Project Structure
```text
khmer-tts-project/
├── khmer_tts_finetune_and_eval.ipynb   # Dataset cleaning, VITS fine-tuning, A/B eval & spectrograms
├── app.py                              # Streamlit web UI (Model A, Model B & A/B side-by-side mode)
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Production container with pre-cached Model A weights
├── docker-compose.yml                  # One-command deployment + ./models volume mount
├── .dockerignore
└── models/                             # Place fine-tuned Model B here (./models/mms-tts-khm-finetuned)
```

## 1. Run Locally with Streamlit
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501` in your browser. If `./models/mms-tts-khm-finetuned` is empty, the app runs **Model A** cleanly; once you save your fine-tuned checkpoint into `./models/mms-tts-khm-finetuned`, **Model B** and **A/B Side-by-Side Comparison** automatically unlock in the sidebar.

## 2. Deploy with Docker
```bash
docker compose up --build -d
```
Access the web app at `http://localhost:8501`.

## Notes
- The notebook saves Model B straight to `./models/mms-tts-khm-finetuned` (run it from the project root).
- The Docker image is CPU-only by default; see the GPU note in `docker-compose.yml`.
- The Model B folder is mounted read-only at `/app/models`, so you can swap checkpoints without rebuilding. Restart the container after adding one.
- Fine-tuning requires a GPU machine and the training repo cloned by the notebook; the app itself does not.

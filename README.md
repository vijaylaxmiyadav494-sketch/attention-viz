# Attention Visualizer for Machine Translation

Bi-GRU encoder + GRU decoder with **4-head attention**, trained on Tatoeba English→French
(60k pairs by default; the script asserts ≥ 10k). A Flask API serves translations plus
per-head attention weights; `static/index.html` draws them as an interactive heatmap.

## Run locally
```bash
pip install -r requirements.txt
python train.py --epochs 15            # downloads data, saves checkpoints/model.pt (use a GPU/Colab if possible)
python -m pytest -q test_model.py      # optional shape checks
python app.py                          # http://localhost:7860
```
API: `POST /api/translate {"text": "..."}` →
`{source, target, n_heads, attention[head][target][source]}`.

## Deploy to a public URL (Hugging Face Spaces, free)
1. Create a new Space → SDK **Docker**.
2. Push this folder (including the trained `checkpoints/model.pt`; use Git LFS if >10 MB).
3. Add `app_port: 7860` to the Space README front-matter. The Space URL is your public link.

(Render / Railway / Fly.io also work: build the Dockerfile and expose `$PORT`.)

## Reading the heatmap
* Rows = generated French words, columns = English words (+ `<eos>`).
* Bright diagonal = monotone word order. Off-diagonal cells reveal reordering,
  e.g. adjective after noun (*red car → voiture rouge*).
* Different heads often specialise: one tracks position, another content words, another `<eos>`/punctuation.
* Diffuse rows or heavy `<eos>` attention often flag a word the model is unsure about.

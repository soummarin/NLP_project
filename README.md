# Text Summarization with BART

A Streamlit app that summarizes long PDFs or pasted text with a BART model fine-tuned on CNN/DailyMail.

## Demo

![Pasting a text and reading its summary](docs/demo/demo.gif)

A short sample text summarized locally by the fine-tuned model. Waiting time is cut.

## Features

- Summarizes a PDF or pasted text
- Splits long documents into overlapping chunks
- Keeps a local history with simple statistics
- Exports the summary as a PDF report

## Results

Scores on 500 CNN/DailyMail test articles, from [`nlp_project.ipynb`](nlp_project.ipynb):

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Fine-tuned BART | 0.449 | 0.213 | 0.309 |

Training: 4,000 articles, 1,000 for validation, 2 epochs, learning rate 2e-5.

## Architecture

```mermaid
flowchart LR
  A[PDF or text] --> B[Text extraction] --> C[Chunks of 900 tokens, 50 overlap] --> D[Fine-tuned BART] --> E[Joined summary] --> F[PDF report]
```

The model is loaded from [soumia11111/summarizer](https://huggingface.co/soumia11111/summarizer) on Hugging Face.

## My role

Co-developed the training notebook and the Streamlit app.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the model.

## Tests

There is no automated test suite yet. The ROUGE scores can be recomputed from the notebook.

## Limitations

- The base model, `facebook/bart-large-cnn`, was already trained on CNN/DailyMail. Its score on the same 500 articles has not been measured, so the gain from fine-tuning is unknown.
- Chunk summaries are joined without a final rewriting step, so long documents can produce repetition.
- The model was trained on English news. Other languages and styles are not evaluated.

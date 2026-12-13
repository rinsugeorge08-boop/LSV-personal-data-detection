# Hybrid personal data detection for a digital archive

Source code for the master's thesis *Design and Implementation of an AI-Assisted Intelligent Document Management System for Secure Digital Archiving* (Rinsu George, University of Vaasa, 2026).

The pipeline checks whether archive documents contain personal data. It compares four methods:

1. **Rules**: regular expressions with check-digit validation (Finnish personal identity code, IBAN, business ID)
2. **NER**: spaCy named entity recognition for person names (Finnish and English)
3. **LLM**: a local language model (Gemma 3 4B via Ollama) that judges the context
4. **Hybrid**: decision rules that combine the three methods above

Everything runs locally. No document content is sent to any online service.

## Data

**No data is included in this repository.** The documents, extracted text, labels and result files belong to the case organisation and are confidential. The code is shared so that the method can be inspected and reused on other document collections.

## Scripts

| Script | What it does | Output |
|---|---|---|
| `extract_text.py` | Reads PDF, Word, PowerPoint, Excel and RTF files and saves their text | one `.txt` file per document, `extraction_log.csv` |
| `rules.py` | Finds personal data by pattern and check digit | `results_rules.csv` |
| `ner.py` | Finds person names with spaCy | `results_ner.csv` |
| `make_sample.py` | Draws a stratified sample of 50 documents (seed 42) | `evaluation_sample.csv` |
| `llm.py` | Asks the local LLM whether each sampled document contains personal data | `results_llm_v2.csv` |
| `hybrid.py` | Combines rules, NER and LLM results with decision rules | `results_hybrid_v2.csv` |
| `evaluate.py` | Compares every method with the human labels (precision, recall, F1, accuracy) | `evaluation_summary.csv`, `evaluation_errors.csv` |

## How to run

Requires Python 3.10 or newer and [Ollama](https://ollama.com).

```
pip install -r requirements.txt
python -m spacy download fi_core_news_sm
python -m spacy download en_core_web_sm
ollama pull gemma3:4b
```

Set the folder paths at the top of `extract_text.py` and `evaluate.py`, then run the scripts in this order:

```
python extract_text.py
python rules.py run
python ner.py run
python make_sample.py
python llm.py run
python hybrid.py v2
python evaluate.py
```

`python rules.py test`, `python ner.py test` and `python llm.py test` run small built-in tests.

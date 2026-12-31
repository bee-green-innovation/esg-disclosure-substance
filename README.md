# From Boilerplate to Substance

Core code for "From Boilerplate to Substance: LLM-Measured ESG Disclosure Quality and Internal Control Deficiencies in Chinese Listed Firms".

## Supplementary code

| Item | Content | Files |
|---|---|---|
| **Code S1** | De-duplication and LLM scoring, including the prompt and topic dictionary | [src/dedup.py](src/dedup.py), [src/score.py](src/score.py), [prompt/](prompt), [config/topics.json](config/topics.json) |
| **Code S2** | Graded response model and error-variance estimators | [src/grm.py](src/grm.py), [src/index.py](src/index.py) |
| **Code S3** | FE-MM estimation | [src/femm.py](src/femm.py) |

Shared files: [src/common.py](src/common.py), [requirements.txt](requirements.txt)

## Usage

```
pip install -r requirements.txt

python src/dedup.py passages.csv passages_dedup.csv
python src/score.py passages_dedup.csv scored.csv --base-url http://localhost:8000/v1
python src/grm.py scored.csv grm.json
python src/index.py scored.csv grm.json index.csv --variance iid
python src/femm.py panel.csv --y ICD --gen SDS SYM --x SIZE LEV ROA
```

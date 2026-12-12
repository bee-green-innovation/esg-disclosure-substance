# From Boilerplate to Substance

Core code for "From Boilerplate to Substance: LLM-Measured ESG Disclosure Quality and Internal Control Deficiencies in Chinese Listed Firms".

```
pip install -r requirements.txt

python src/dedup.py passages.csv passages_dedup.csv
python src/score.py passages_dedup.csv scored.csv --base-url http://localhost:8000/v1
python src/grm.py scored.csv grm.json
python src/index.py scored.csv grm.json index.csv --variance iid
python src/femm.py panel.csv --y ICD --gen SDS SYM --x SIZE LEV ROA
```

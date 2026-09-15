.PHONY: help setup preprocess eda intents label golden finalize-golden train evaluate figures report review test demo clean all

# Override if your interpreter is not on PATH, e.g.
#   make PY=.venv/Scripts/python.exe train      (Windows)
#   make PY=.venv/bin/python train              (macOS/Linux venv)
PY ?= python

help:
	@echo "setup           install dependencies (run once)"
	@echo "preprocess      raw dump -> conversations.jsonl + cases.jsonl   (~25s)"
	@echo "eda             corpus statistics -> reports/eda.md"
	@echo "intents         cluster the corpus -> reports/intent_discovery.md"
	@echo "label           LLM-label the training pool  (needs API key, ~25min cold)"
	@echo "golden          sample the golden set -> data/golden/golden_review.csv"
	@echo "finalize-golden review sheet -> golden.jsonl  (use ACCEPT=1 to skip review)"
	@echo "train           fit baselines + classifier   (~60s)"
	@echo "evaluate        full evaluation on golden set (cached, ~30s)"
	@echo "figures         render the README figures from metrics.json"
	@echo "report          render reports/results.md from metrics.json"
	@echo "review          review app: label the golden set, score the judge sheet"
	@echo "test            pytest"
	@echo "demo            streamlit demo"

setup:
	pip install -r requirements.txt
	pip install -e .

preprocess:
	$(PY) scripts/preprocess.py

eda:
	$(PY) scripts/04_eda.py

intents:
	$(PY) scripts/05_discover_intents.py

label:
	$(PY) scripts/06_label_pool.py

golden:
	$(PY) scripts/07_build_golden.py

finalize-golden:
ifdef ACCEPT
	$(PY) scripts/08_finalize_golden.py --accept-unreviewed
else
	$(PY) scripts/08_finalize_golden.py
endif

train:
	$(PY) scripts/train.py

evaluate:
	$(PY) scripts/evaluate.py

figures:
	$(PY) scripts/10_figures.py

report:
	$(PY) scripts/report.py

review:
	$(PY) -m streamlit run scripts/review.py

test:
	$(PY) -m pytest tests/ -q

demo:
	$(PY) -m streamlit run app.py

clean:
	rm -rf outputs/cache outputs/model outputs/*.json outputs/*.jsonl

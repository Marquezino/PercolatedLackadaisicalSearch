PYTHON ?= python3

.PHONY: test t1 f1 f2 all clean

test:
	$(PYTHON) -m unittest discover -s tests -t tests -v

t1: out/t1.tex out/t1_short.tex

out/t1.tex: data/proc/t1.csv figures/tab_t1.py
	$(PYTHON) figures/tab_t1.py

# written by the same run as out/t1.tex, so normally already newer than it;
# the rule fires only when the short table is missing or stale
out/t1_short.tex: out/t1.tex
	$(PYTHON) figures/tab_t1.py

data/proc/t1.csv: scripts/run_s1.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s1.py

f1: out/f1.pdf

out/f1.pdf: data/proc/f1.csv figures/fig_f1.py
	$(PYTHON) figures/fig_f1.py

data/proc/f1.csv: scripts/run_s2.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s2.py

f2: out/f2.pdf

out/f2.pdf: data/proc/f2.csv figures/fig_f2.py
	$(PYTHON) figures/fig_f2.py

data/proc/f2.csv: scripts/run_s3.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s3.py

all: t1 f1 f2

clean:
	rm -rf out/* __pycache__ src/__pycache__ tests/__pycache__

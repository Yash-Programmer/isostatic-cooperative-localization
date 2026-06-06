# Convenience targets. The plain `python reproduce.py` works everywhere;
# these are shortcuts for Unix/CI users with `make` installed.
.PHONY: all reproduce gates figures test audits clean

all: reproduce

reproduce:        ## run all gates + regenerate every figure (one command)
	python reproduce.py

gates:            ## run only the E0-E12 validation gates
	python reproduce.py --gates

figures:          ## regenerate only the figures
	python reproduce.py --figs

test:             ## run the closed-form / known-limit regression suite
	python tests/test_aloc.py

audits:           ## run the standalone deep-audit scripts
	python audits/audit_exponent.py
	python audits/audit_regularizer.py
	python audits/audit_trajectory.py
	python audits/probe_crux.py

clean:            ## remove Python caches (keeps committed figures/results)
	rm -rf __pycache__ */__pycache__ .pytest_cache

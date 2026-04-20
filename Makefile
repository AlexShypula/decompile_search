REPO_ROOT        := $(shell pwd)
JULIET_DIR       := $(REPO_ROOT)/data/downstream/juliet-test-suite-c
MANIFEST         := $(JULIET_DIR)/manifest_bin_subset_2_O0_stripped.json
EXPERIMENTS      := $(JULIET_DIR)/bin_subset_2_O0_stripped_experiments
NEURAL_METHODS   := vanilla logprob bytewise
OPT_LEVELS       := O0
ANALYZE          := scripts/decompeval/analyze.sh
PYTHON           := python3

.PHONY: preflight manifest populate populate-reference populate-ghidra \
        populate-neural analyze compare all clean

all: preflight manifest populate analyze compare

preflight:
	$(PYTHON) -m scripts.decompeval.preflight --repo-root $(REPO_ROOT)

manifest: $(MANIFEST)
$(MANIFEST):
	$(PYTHON) -m scripts.decompeval.build_manifest \
		--repo-root $(REPO_ROOT) \
		--output $(MANIFEST)

populate: populate-reference populate-ghidra populate-neural

populate-reference: $(MANIFEST)
	$(PYTHON) -m scripts.decompeval.populate_reference \
		--repo-root $(REPO_ROOT) \
		--manifest $(MANIFEST) \
		--output-root $(EXPERIMENTS)/_reference

populate-ghidra: $(MANIFEST)
	@for o in $(OPT_LEVELS); do \
	  echo ">>> Populating ghidra / $$o"; \
	  $(PYTHON) -m scripts.decompeval.populate_ghidra \
	    --repo-root $(REPO_ROOT) \
	    --manifest $(MANIFEST) \
	    --opt-level $$o \
	    --experiments-root $(EXPERIMENTS); \
	done

populate-neural: $(MANIFEST)
	@for m in $(NEURAL_METHODS); do \
	  for o in $(OPT_LEVELS); do \
	    echo ">>> Populating neural_$$m / $$o"; \
	    $(PYTHON) -m scripts.decompeval.populate_neural \
	      --repo-root $(REPO_ROOT) \
	      --manifest $(MANIFEST) \
	      --method $$m --opt-level $$o \
	      --experiments-root $(EXPERIMENTS); \
	  done; \
	done

analyze:
	@$(ANALYZE) $(EXPERIMENTS)/_reference
	@for o in $(OPT_LEVELS); do \
	  if [ -d "$(EXPERIMENTS)/ghidra/$$o/src" ]; then \
	    $(ANALYZE) $(EXPERIMENTS)/ghidra/$$o; \
	  fi; \
	done
	@for m in $(NEURAL_METHODS); do \
	  for o in $(OPT_LEVELS); do \
	    if [ -d "$(EXPERIMENTS)/neural_$$m/$$o/src" ]; then \
	      $(ANALYZE) $(EXPERIMENTS)/neural_$$m/$$o; \
	    fi; \
	  done; \
	done

compare:
	$(PYTHON) -m scripts.decompeval.compare \
		--repo-root $(REPO_ROOT) \
		--experiments-root $(EXPERIMENTS)

clean:
	rm -rf $(EXPERIMENTS)/_reference/build \
	       $(EXPERIMENTS)/_reference/db \
	       $(EXPERIMENTS)/_reference/codeql_results.sarif \
	       $(EXPERIMENTS)/*/O*/build \
	       $(EXPERIMENTS)/*/O*/db \
	       $(EXPERIMENTS)/*/O*/codeql_results.sarif

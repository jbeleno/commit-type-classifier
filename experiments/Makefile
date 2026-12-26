.PHONY: install corpus baseline networks llm votes compare test

UV ?= uv
RUN = $(UV) run python -m

install:
	$(UV) sync

corpus:
	$(RUN) src.data.build

baseline:
	$(RUN) src.models.baseline_tfidf all

networks: baseline
	$(RUN) src.models.cnn_text all
	$(RUN) src.models.distilbert_model all --max-train 5000
	$(RUN) src.models.codebert_model all --max-train 5000
	for model in baseline_tfidf cnn_text distilbert codebert; do $(RUN) src.models.precompute_probs --model $$model; done
	$(RUN) src.models.ensemble all

llm:
	$(RUN) scripts.llm_classify_sweep --n 200
	$(RUN) scripts.llm_classify_report
	$(RUN) scripts.llm_sweep
	$(RUN) scripts.llm_report

votes:
	$(RUN) src.llm.voting_ensemble

compare:
	$(RUN) src.evaluate_all

test:
	$(RUN) pytest tests -q

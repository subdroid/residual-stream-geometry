"""Translation evaluation: BLEU and chrF against Europarl references."""

import json
import sacrebleu


def _find_lang_pair(src_lang, tgt_lang, parallel_data):
    """Map a direction's source/target langs to the Europarl lang_pair key."""
    for candidate in [f"{src_lang}-{tgt_lang}", f"{tgt_lang}-{src_lang}"]:
        if candidate in parallel_data:
            return candidate
    return None


def evaluate_translation(run_hist, parallel_data):
    """Score all translation outputs in run_hist against Europarl references.

    Returns
    -------
    dict
        {model_name: {direction: {"bleu": ..., "chrf": ..., "n_samples": ...}}}
    """
    results = {}
    translation_hist = run_hist.get("translation", {})

    for model_name, model_hist in sorted(translation_hist.items()):
        model_results = {}

        for direction, samples in sorted(model_hist.items()):
            src_lang, tgt_lang = direction.split("_")
            lang_pair = _find_lang_pair(src_lang, tgt_lang, parallel_data)
            if lang_pair is None:
                print(f"  Warning: no parallel data for {direction}, skipping")
                continue

            src_sents = parallel_data[lang_pair][src_lang]
            ref_sents = parallel_data[lang_pair][tgt_lang]
            src_to_ref = {s: ref_sents[i] for i, s in enumerate(src_sents)}

            hypotheses, references = [], []
            for info in samples.values():
                ref = src_to_ref.get(info["source_text"])
                if ref is not None:
                    hypotheses.append(info["generated_text"])
                    references.append(ref)

            if not hypotheses:
                continue

            bleu = sacrebleu.corpus_bleu(hypotheses, [references])
            chrf = sacrebleu.corpus_chrf(hypotheses, [references])

            model_results[direction] = {
                "bleu": round(bleu.score, 2),
                "chrf": round(chrf.score, 2),
                "n_samples": len(hypotheses),
            }
            print(f"  {model_name} / {direction}: "
                  f"BLEU={bleu.score:.2f}  chrF={chrf.score:.2f}  "
                  f"({len(hypotheses)} samples)")

        if model_results:
            results[model_name] = model_results

    return results

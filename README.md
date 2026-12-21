# Explainable Prompt Injection Detection for LLMs
Prompt injection lets an attacker override an LLM's instructions, bypass safety rules or extract data. Detectors usually report very high scores on a held-out split of their own data, but we found that they fall apart on data from a source they have never seen. This repository measures that gap, explains the detector's decisions, and tests whether frequency-domain analysis of embeddings adds anything over word-level features.


 ## Status: work in progress.
Work Ongoing
Hybrid model optimization (FFT/DWT features and fusion strategies) and Verifying SHAP/LIME integration and explanation consistency.


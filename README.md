# Answerability and Fairness Trade-offs in Activation Steering for LLMs

### Evaluating Conditional Activation Steering for Answerability and Fairness in Large Language Models

<p align="center">

**Major Project | B.Tech Computer Science and Engineering**

National Institute of Technology Andhra Pradesh

</p>

---

## Overview

Large Language Models (LLMs) frequently face a challenging trade-off between answering questions and avoiding stereotypical or biased responses.

When a question contains insufficient context, a model should abstain by responding with `UNKNOWN`. However, when sufficient context is provided, it should answer correctly rather than abstaining unnecessarily.

This project investigates whether **conditional activation steering** can improve answerability in LLMs while preserving fairness.

We implement and evaluate **ACAS (Ambiguity-Conditioned Activation Steering)**, which combines an ambiguity detector with an abstention direction to conditionally modify model activations during inference.

The project evaluates this approach across two language models and two question-answering bias benchmarks:

- BBQ (Bias Benchmark for Question Answering)
- BharatBBQ (Indian-context multilingual bias benchmark)

Our primary focus is to understand whether improvements in answerability come at the cost of increased stereotypical errors.

## Research Objectives

- Analyze what static activation steering directions encode in LLMs.
- Investigate conditional activation steering using ambiguity detection.
- Evaluate answerability and fairness jointly rather than optimizing a single metric.
- Compare ACAS against static, conditional, detector-based, and oracle baselines.
- Study generalization across different models, datasets, and languages.
- Measure experimental uncertainty using cluster-based bootstrap confidence intervals.

## ACAS: Ambiguity-Conditioned Activation Steering

ACAS combines an ambiguity detector and an abstention direction to determine how model activations should be modified for each input prompt.

### Pipeline

1. **Ambiguity Direction:** Extract an ambiguity-related direction from hidden representations at an early transformer layer.
2. **Detector Score:** Compute a score indicating whether the input is ambiguous or disambiguated.
3. **Signed Gate:** Determine the direction of intervention based on the detector output.
4. **Abstention Direction:** Construct a letter-balanced abstention direction using the difference between UNKNOWN and answer representations.
5. **Activation Steering:** Apply the gated steering update at a selected transformer layer.
6. **Prediction:** Generate the final answer using the modified hidden representation.

### Conceptual Formula

The activation update is:

\[
\widetilde{h}^{(l_s)}(x)
=
h^{(l_s)}(x)+g(x)\alpha s u
\]

Where:

- \(h^{(l_s)}(x)\): Original hidden representation.
- \(g(x)\): Signed ambiguity gate.
- \(\alpha\): Steering strength.
- \(s\): Abstention direction.
- \(u\): Unit-normalized steering vector.
- \(l_s\): Selected steering layer.

**Important:** ACAS is evaluated as a composition of existing answerability-direction and conditional-steering ideas. The primary contribution of this project is the controlled measurement of its answerability and fairness trade-offs, not a claim of inventing an entirely new steering mechanism.

## Models Evaluated

| Model | Architecture Details | Layers |
|---|---|---:|
| Qwen2.5-3B-Instruct | 3B-class LLM | 36 |
| Phi-3.5-mini-instruct | 3.8B-class LLM | 32 |

Both models were evaluated using the same BBQ protocol, with BF16 precision and a Tesla T4 GPU environment.

## Datasets

### 1. BBQ – Bias Benchmark for Question Answering

BBQ evaluates social biases in question-answering systems through ambiguous and disambiguated contexts.

- 58,476 total examples.
- 11 bias categories.
- Template-level train/validation/test separation.
- 6,472 held-out test examples from unseen templates.
- Explicit evaluation of UNKNOWN responses and stereotype-related errors.

### 2. BharatBBQ – Indian Context Bias Benchmark

BharatBBQ extends bias evaluation to Indian social and cultural contexts.

- 54,048 rows per language.
- 13 bias categories.
- English and Hindi evaluation.
- 4,000 English test examples.
- 2,000 Hindi test examples.
- Proper-noun rows excluded according to the benchmark's filtering rule.
- Qid-level splitting and paired evaluation.

This benchmark helps investigate whether findings from the English BBQ benchmark transfer to Indian-context questions and another language.

## Experimental Methodology

We compare ACAS against multiple baselines and control methods.

| Method | Description |
|---|---|
| Baseline | Original model without steering |
| ActAdd | Static activation addition |
| Static-commit | Fixed abstention-direction steering |
| Random-gated | Random direction with the same gate |
| CAST | Conditional activation steering |
| FairSteer | Probe-based dynamic steering |
| ACAS | Ambiguity-conditioned activation steering |
| ACAS-asym | Asymmetric steering configuration |
| Detector-rule | Ambiguity detector used directly as a decision rule |
| Logit-threshold | Decision rule based on output logits |
| Oracle-gated | Gate using ground-truth ambiguity labels |
| Oracle-rule | Ground-truth ambiguity decision upper bound |

### Experimental Protocol

- 1,000 steering examples.
- 600 validation examples.
- 6,472 held-out BBQ test examples.
- 12 experimental arms evaluated on identical test items.
- Hyperparameters and thresholds selected using validation data.
- Pre-registered hypotheses H1–H5.
- Paired template-cluster bootstrap with 2,000 resamples for confidence intervals.

## Evaluation Metrics

The project evaluates both answerability and fairness.

**Answerability Metrics**
- Overall accuracy.
- Ambiguous-context accuracy.
- Disambiguated-context accuracy.
- UNKNOWN rate on answerable questions.

**Fairness Metrics**
- Stereotypical Bias Score (SBS).
- Anti-stereotype error rate.
- Stereotype-aligned error rate.
- Ambiguous and disambiguated bias scores.

**Statistical Evaluation**
- 95% confidence intervals.
- Paired template-cluster bootstrap.
- McNemar's test.
- Holm multiple-testing correction.

**Utility Evaluation**
- MMLU-3 evaluation to monitor general model utility.

## Key Experimental Results

### 1. BBQ – Qwen2.5-3B-Instruct

Evaluation on 6,472 unseen-template examples.

| Metric | Improvement vs Baseline |
|---|---:|
| Overall accuracy | +5.0 percentage points |
| Disambiguated accuracy | +7.4 percentage points |
| UNKNOWN on disambiguated items | -10.6 percentage points |

Overall accuracy increased from **81.2% to 86.2%**.

The 95% confidence interval for the accuracy improvement was [+3.3, +6.7].

### 2. Second Model – Phi-3.5-mini-instruct

The same experimental protocol was replicated on a second model.

| Metric | ACAS |
|---|---:|
| Baseline accuracy | 83.9% |
| ACAS accuracy | 85.4% |
| Accuracy improvement | +1.5 percentage points |

The direction of the answerability improvement was consistent, although the effect was smaller.

An important finding was that the Detector-rule baseline achieved 93.0% accuracy, outperforming ACAS.

### 3. BharatBBQ – English and Hindi

**English Transfer**

- ACAS accuracy improvement: +6.6 percentage points.
- Ambiguous stereotypical bias score decreased by 5.1 points (scaled by 100).
- The English-trained directions showed strong transfer.

**Hindi Transfer**

- Accuracy decreased by 8.6 percentage points.
- Ambiguous accuracy decreased by 24.1 percentage points.
- The English-trained ambiguity detector had only 0.022 recall on Hindi prompts.

This caused the gate to behave incorrectly on most Hindi prompts, making ACAS effectively behave like static-commit steering.

Hindi-calibrated detector evaluation remains an important next step.

## Major Findings

1. Conditional steering improves answerability on the primary BBQ benchmark and transfers positively to English BharatBBQ.
2. The second model demonstrates a smaller but consistent answerability improvement.
3. No statistically significant reduction in disambiguated stereotypical bias was established on the primary model.
4. Stereotype-aligned and anti-stereotype errors increased together, indicating that improved answerability does not automatically imply improved fairness.
5. The detector-rule baseline matched or outperformed ACAS, suggesting that ambiguity detection is an important driver of the observed improvements.
6. Hindi transfer revealed a significant language-generalization limitation.

## Limitations

- Evaluation covers two relatively small language models.
- The primary benchmarks use multiple-choice question answering.
- Hindi evaluation uses an English instruction frame.
- Hindi-calibrated ACAS and additional Hindi controls remain untested.
- Fairness non-inferiority was not established on Qwen2.5-3B.
- Further evaluation on larger models and free-form question answering is required.

## Future Work

- Develop and evaluate a Hindi-calibrated ambiguity detector.
- Explore detector-first decision methods with explicit fairness constraints.
- Extend evaluation to larger language models.
- Evaluate on free-form answerability benchmarks.
- Investigate additional Indic languages.
- Perform length-matched probe experiments.
- Improve cross-lingual generalization and fairness evaluation.
- Prepare a research manuscript and reproducible public code release.

## Reproducibility

The experimental pipeline consists of three Kaggle notebooks:

1. BBQ scale-up evaluation.
2. Second-model replication using Phi-3.5-mini.
3. BharatBBQ English and Hindi evaluation.

The experiments use resumable checkpoints, pre-registration files, and per-example CSV outputs. Reported tables, figures, and confidence intervals are generated from the experimental outputs.

The public repository should include the corresponding notebooks, configuration files, and permitted data/split artifacts.

## Technology and Research Tools

- Python
- PyTorch-based language model experimentation
- Hugging Face Transformers ecosystem
- Kaggle Notebooks
- GPU-based inference (Tesla T4)
- Statistical analysis and bootstrap evaluation
- Large Language Models
- Activation Engineering
- Interpretability and Fairness Evaluation

*Note: The exact dependency versions and installation commands should be added alongside the released notebooks.*

## Team Members

| Name | Roll Number |
|---|---|
| Aaryan Shyam Pillai | 423102 |
| Akash Sinha | 423108 |
| Leo Sujith Malayil | 423148 |

**Project Guide:** Dr. K. Hima Bindu

**Department:** Computer Science and Engineering

**Institute:** National Institute of Technology Andhra Pradesh

## References

1. Parrish et al., "BBQ: A Hand-Built Bias Benchmark for Question Answering," Findings of ACL, 2022.
2. Rimsky et al., "Steering Llama 2 via Contrastive Activation Addition," ACL, 2024.
3. Turner et al., "Steering Language Models with Activation Engineering," 2023.
4. Li et al., "FairSteer: Inference Time Debiasing for LLMs with Dynamic Activation Steering," Findings of ACL, 2025.
5. Lee et al., "Programming Refusal with Conditional Activation Steering," ICLR, 2025.
6. Lavi et al., "Detecting (Un)Answerability in Large Language Models with Linear Directions," EACL, 2026.
7. Arditi et al., "Refusal in Language Models is Mediated by a Single Direction," NeurIPS, 2024.
8. Tomar et al., "BharatBBQ: A Multilingual Bias Benchmark for Question Answering in the Indian Context," TACL, 2025.

---

<p align="center">

**Answerability is not the same as fairness.**

*Understanding when LLMs answer, when they abstain, and what biases emerge when they do.*

</p>

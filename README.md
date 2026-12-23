# LLM-Based Grooming Detection Framework

## Project Overview
An AI-based research framework that analyses online conversations to identify potential indicators of online grooming behaviour. It combines rule-based pre-filtering, Large Language Model analysis, evidence validation and human review.

## Objectives
- Identify potential grooming indicators in online conversations.
- Analyse conversational context using an LLM.
- Reduce unnecessary LLM calls through pre-filtering.
- Display supporting evidence for model assessments.
- Support human review and evaluation.

## Technologies
- Python 3.11
- Llama 3.2 3B
- Ollama
- Streamlit
- Pandas
- Requests
- PAN12 dataset

## Architecture
1. Conversation input
2. Message preprocessing
3. Rule-based pre-filtering
4. Candidate message selection
5. Contextual LLM analysis
6. Evidence validation
7. Risk assessment
8. Human review

## Project Structure
- app/ - Streamlit dashboard
- dataset/ - PAN12 dataset
- evaluation/ - Evaluation scripts
- models/ - Model-related files
- notebooks/ - Dataset exploration
- reports/ - Evaluation results
- sample_data/ - Sample inputs
- src/ - Analyzer implementations
- requirements.txt - Python dependencies

## Installation

1. Install Python 3.11 and Ollama.
2. Create a virtual environment:

    python -m venv .venv

3. Activate it:

    .venv\Scripts\Activate.ps1

4. Install dependencies:

    pip install -r requirements.txt

5. Download the model:

    ollama pull llama3.2:3b

6. Start the dashboard:

    python -m streamlit run app/app.py

## Dashboard Features
- PAN12 conversation selection
- Conversation ID lookup
- TXT file upload
- Manual conversation input
- Risk indicators and evidence
- Human review and comments
- CSV report generation
- Research and evaluation results

## Experimental Results

### Development Test Set

| Metric | V3 | V4 |
|---|---:|---:|
| Exact matches | 52/60 | 55/60 |
| Exact match rate | 86.67% | 91.67% |
| Precision | 97.87% | 96.15% |
| Recall | 86.79% | 94.34% |
| F1-score | 92.00% | 95.24% |
| LLM calls | 45 | 60 |

### PAN12 Pilot: 20 Conversations

| Metric | V3 | V4 |
|---|---:|---:|
| Annotated messages matched | 27 | 27 |
| Exploratory coverage | 19.29% | 19.29% |
| Average processing time | 47.35 sec | 91.43 sec |

These are limited experimental results, not proof of real-world detection accuracy.

## Limitations
- Indirect or informal language may be missed.
- LLM predictions may be incorrect.
- PAN12 annotations represent predator-authored messages, not confirmed grooming behaviour.
- Unannotated messages cannot be assumed to be negative.
- Risk scores are heuristic indicators, not probabilities.
- Human review is necessary.

## Future Scope
- Improve contextual pre-filtering.
- Evaluate on larger annotated datasets.
- Explore fine-tuned transformer models.
- Improve multilingual analysis.
- Enhance evidence validation and explainability.

## Conclusion
The framework demonstrates a research approach to online grooming detection by combining rule-based filtering, local LLM analysis and human review. Further evaluation on larger independent datasets is required.

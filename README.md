# LLM-Based Grooming Detection Framework

An AI-powered research framework for identifying potential indicators of online grooming behaviour through conversational analysis using Large Language Models (LLMs), rule-based filtering, evidence validation, and human review.

## Overview

Online grooming is a serious digital safety concern involving the gradual development of trust, manipulation, and potentially exploitative relationships through online communication.

The **LLM-Based Grooming Detection Framework** analyses online conversations to identify potentially concerning behavioural patterns. It combines rule-based message filtering with contextual analysis using a locally running Large Language Model.

The framework uses **Llama 3.2 (3B)** through Ollama to analyse selected conversation segments. Detected findings are validated against the original conversation to improve evidence traceability and support human review.

## Key Features

- **Rule-Based Filtering:** Identifies potentially relevant messages using predefined patterns and rules.
- **LLM-Based Contextual Analysis:** Uses Llama 3.2 (3B) to understand messages within their conversational context.
- **Context-Window Generation:** Preserves surrounding messages to support meaningful analysis.
- **Evidence Validation:** Verifies whether LLM-generated findings correspond to the original conversation.
- **Behaviour Classification:** Examines seven potentially concerning behaviour categories.
- **Conversation Progression Analysis:** Supports examination of behavioural patterns across conversations.
- **Heuristic Risk Assessment:** Generates preliminary risk scores based on detected indicators.
- **Interactive Dashboard:** Provides a Streamlit interface for conversation analysis and result inspection.
- **Human Review:** Allows reviewers to examine flagged findings and supporting evidence.

## Behaviour Categories

The framework examines seven potentially concerning behaviour categories:

1. **Trust Building** – Attempts to establish unusual trust or emotional closeness.
2. **Manipulation** – Uses pressure, persuasion, or deceptive communication.
3. **Emotional Dependency** – Attempts to create excessive emotional dependence.
4. **Secrecy Requests** – Encourages keeping conversations or interactions secret.
5. **Sexualisation** – Introduces inappropriate sexual topics or communication.
6. **Isolation and Private Meetings** – Encourages isolation or potentially concerning private interactions.
7. **Boundary Testing and Age-Related Concerns** – Tests personal boundaries or raises age-related concerns.

## System Workflow

The framework follows a multi-stage analysis pipeline:

1. **Conversation Input:** Loads or receives conversation data.
2. **Preprocessing:** Extracts and organises message information.
3. **Rule-Based Filtering:** Identifies potentially relevant messages.
4. **Candidate Selection:** Selects messages requiring further analysis.
5. **Context Generation:** Creates context windows around selected messages.
6. **LLM Analysis:** Uses Llama 3.2 (3B) through Ollama for contextual analysis.
7. **Evidence Validation:** Checks generated findings against original messages.
8. **Behaviour Classification:** Organises findings into relevant categories.
9. **Risk Assessment:** Calculates a preliminary heuristic risk score.
10. **Result Presentation:** Displays analysis results through the Streamlit dashboard.
11. **Human Review:** Supports manual examination of identified indicators.

## Architecture

```text
        Online Conversations
                 |
                 v
        Data Preprocessing
                 |
                 v
       Rule-Based Filtering
                 |
                 v
        Candidate Selection
                 |
                 v
        Context Generation
                 |
                 v
       LLM Contextual Analysis
        (Llama 3.2 - 3B)
                 |
                 v
         Evidence Validation
                 |
                 v
       Behaviour Classification
                 |
                 v
         Heuristic Risk Score
                 |
                 v
       Streamlit Dashboard
                 |
                 v
            Human Review
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Large Language Model | Llama 3.2 (3B) |
| LLM Runtime | Ollama |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Pattern Matching | Python Regular Expressions |
| Data Formats | JSON, JSONL, CSV |
| Development Environment | Visual Studio Code |
| Operating System | Windows 11 |

## Project Structure

```text
LLM-Based-Grooming-Detection/
│
├── app/
│   ├── app.py
│   └── grooming_analyzer_fast.py
│
├── evaluation/
│   ├── analyse_pan12_misses.py
│   ├── evaluate_grooming.py
│   ├── evaluate_pan12_fast_full.py
│   ├── evaluate_pan12_fast_pilot.py
│   ├── model_comparison.py
│   ├── test_behavior_detection.py
│   └── test_conversation_level.py
│
├── scripts/
│   └── evaluate_pan12.py
│
├── src/
│   ├── grooming_analyzer.py
│   ├── grooming_analyzer_fast.py
│   ├── conversation_progression_analyzer.py
│   ├── clean_pan12.py
│   ├── preprocess_pan12.py
│   ├── analyze_conversations.py
│   └── other preprocessing and analysis modules
│
├── .gitignore
├── DATASET_ACCESS.md
├── README.md
└── requirements.txt
```

## Dataset Information

This project uses the **PAN12 (PAN 2012) dataset**, associated with the sexual predator identification task.

The dataset contains online conversation data and annotations identifying predator-authored messages.

It is used for conversation preprocessing, analysis, and evaluation.

**Dataset Availability:**
- The original dataset is not included in this repository.
- Users must obtain the dataset independently.
- Follow the original dataset's access conditions, licensing, and usage restrictions.
- Refer to `DATASET_ACCESS.md` for additional information.

## Installation and Setup

### Prerequisites

Ensure that the following are installed:

- Python 3.11
- Git
- Ollama
- Llama 3.2 (3B)

### 1. Clone the Repository

```bash
git clone https://github.com/maheshbabuv9/LLM-Based-Grooming-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd LLM-Based-Grooming-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Install the LLM

Install Ollama and download the required model:

```bash
ollama pull llama3.2:3b
```

Ensure Ollama is running locally before launching the application.

### 7. Configure Dataset

Obtain the PAN12 dataset through its authorised source and prepare the required processed conversation files according to the project's expected directory structure.

Refer to `DATASET_ACCESS.md` for dataset instructions.

### 8. Run the Application

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal to access the application.

## Expected Output

The dashboard supports:

- Conversation selection and analysis.
- Identification of potentially concerning behaviour.
- Behaviour category classification.
- Supporting message evidence.
- Preliminary heuristic risk assessment.
- Inspection of contextual analysis results.
- Human review of flagged conversations.

## Limitations

- The framework identifies potential indicators and does not establish that grooming has occurred.
- LLM-generated findings may contain errors or miss relevant context.
- The risk score is heuristic and must not be interpreted as a probability.
- PAN12 predator-authorship annotations are not direct labels for individual grooming behaviours.
- Conversations that are not flagged should not automatically be considered safe.
- Human review is necessary before drawing conclusions.
- The framework is intended for research and decision support, not autonomous enforcement.

## Future Enhancements

- Evaluation using larger and more diverse datasets.
- Improved contextual and multi-turn conversation analysis.
- Reduction of false positives and false negatives.
- Enhanced explainability and evidence presentation.
- Support for additional languages.
- Improved evaluation across different LLMs.
- Further optimisation of analysis performance.

## Disclaimer

This project is developed for research and educational purposes. It is intended to support the identification and review of potentially concerning online conversational patterns.

The framework does not provide definitive judgments or establish misconduct. All generated findings require appropriate human review and interpretation.

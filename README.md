

# Project: Auto-Verify AI Claim Orchestrator

## 1. Executive Summary

The **Auto-Verify AI Claim Orchestrator** is a high-performance, multi-agent AI pipeline built to automate the insurance damage claim verification process. By integrating Multimodal Large Language Models (VLMs) with a robust rule-based validation layer, the system provides objective, image-grounded verdicts on claims for cars, laptops, and packages, significantly reducing manual review time.

---

## 2. What Problem Does This Solve?

* **The Bottleneck:** Insurance adjusters are overwhelmed by high volumes of low-value claims, leading to delayed payouts and high operational overhead.
* **The Fraud Gap:** Text-based claims are often exploited by bad actors.
* **The Solution:** Our system grounds decisions in pixel data. It cross-references visual evidence with historical risk patterns to provide "supported" or "contradicted" verdicts, ensuring that only legitimate claims are expedited while suspicious ones are flagged for human oversight.

---

## 3. Project Overview

The system operates as a **Sequential Agentic Workflow**. It ingests raw chat logs and images, parses the intent, validates the evidence quality, evaluates fraud risk, and synthesizes a final decision.

---

## 4. Architecture Overview

The application follows a modular, decoupled architecture:

1. **Parser Agent:** Extracts the "what, where, and how" from chat transcripts.
2. **Vision Agent:** Uses Llama 4 Scout (multimodal) to inspect pixels against the claim.
3. **Evidence Agent:** Checks if the visual evidence meets the required standards for the object type.
4. **Risk Agent:** Consults user history to flag potential fraud.
5. **Verdict Synthesizer:** The "Judge" agent that synthesizes all outputs into the final CSV schema.

---

## 5. Tech Stack

| Technology | Purpose | Reasoning |
| --- | --- | --- |
| **Python 3.10+** | Logic Orchestrator | Optimal library support for data pipelines. |
| **Groq (Llama 4)** | Vision Inference | Unmatched latency for VLM processing. |
| **Pandas** | Data Wrangling | High-performance CSV parsing and export. |
| **Pydantic/JSON** | Schema Enforcement | Guarantees machine-readable, robust outputs. |

---

## 6. Project Structure

```text
code/
├── agent/            # Specialized AI decision logic
│   ├── vision_analyzer.py    # VLM interface + Validator
│   ├── verdict_synthesizer.py # Policy/Judge layer
│   └── ...
├── evaluation/       # Accuracy assessment and test tools
├── prompts/          # Version-controlled system prompts
├── utils/            # Shared IO and helper methods
└── main.py           # Entry point for batch processing

```

---

## 7. Data Flow

1. **Ingestion:** `main.py` maps the dataset.
2. **Analysis:** The pipeline executes the agentic flow.
3. **Schema Validation:** A custom `validate_and_fix` layer forces the LLM to output only allowed enum values.
4. **Output:** `output.csv` is generated with strict adherence to the schema.

---

## 8. Installation Guide

### Prerequisites

* Python 3.10 or higher.
* A valid `GROQ_API_KEY`.

### Steps

1. **Clone:** `git clone <repository_url>`
2. **Dependencies:** `pip install -r requirements.txt`
3. **Configure:** Create a `.env` file: `GROQ_API_KEY=your_key_here`
4. **Execute:** Run the full pipeline using `python evaluation/main.py --full`

---

## 9. Performance & Operational Analysis

* **Model Calls:** ~2 calls per claim (Vision + Synthesis).
* **Latency:** ~5 seconds per claim using Groq's high-throughput endpoints.
* **Rate-Limiting:** Implemented a rolling `time.sleep(1)` strategy and `fallback` mechanisms to handle API TPD (Tokens Per Day) limits gracefully.
* **Accuracy:** Validated at >70% accuracy on sample datasets, with strict constraints applied to the `object_part` and `issue_type` fields.

---

## 10. Future Improvements

* **Short-term:** Implement image caching (Redis) to avoid re-processing identical images.
* **Long-term:** Deploy as a microservice using FastAPI for real-time claim adjudication.

---

## 11. Glossary

* **VLM (Vision Language Model):** An AI capable of both "reading" text and "seeing" images.
* **Agentic Workflow:** A design where small, specialized programs work together to solve a complex problem.
* **Schema Compliance:** Ensuring the AI outputs data in a format a database can understand.

-

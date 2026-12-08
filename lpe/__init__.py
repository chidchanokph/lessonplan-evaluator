"""lpe — Lesson Plan Evaluator.

A knowledge-based AI agent that scores Thai secondary-school programming lesson
plans against 13 indicators (5E x 10 + TPACK x 3) on a 0-3 scale, using
Retrieval-Augmented Generation (RAG) with Google Gemini.

Modules
-------
kb        load + validate kb/criteria.json and kb/references/*.md
llm       thin Gemini wrapper (embed / generate_json) behind a small interface
rag       vector index of KB chunks, plan chunking, cosine top-k retrieval
evaluate  the evaluation agent (6 LLM calls per plan) + post-validation
stats     system-vs-expert agreement statistics (RMSE, MAE, Pearson r, ...)
ioc       Index of Item-Objective Congruence for the criteria
docs_io   read plans from .txt / .md / .docx / .pdf
"""

__version__ = "0.1.0"

"""
Evaluation script for the Airport Q&A Bot.
Measures retrieval accuracy and answer quality.

Usage:
    python evaluate.py
"""

import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(__file__))

from src.vector_store import load_vector_store
from src.rag_chain import build_chain
from src.config import RETRIEVER_TOP_K

# ── Test Cases ───────────────────────────────────────────────────────────────
# Each test case has: question, expected keywords in the retrieved chunks,
# and expected keywords in the answer.

TEST_CASES = [
    {
        "question": "What terminals does the airport have?",
        "expected_in_chunks": ["Terminal 1", "Terminal 2", "Terminal 3"],
        "expected_in_answer": ["T1", "T2", "T3"],
    },
    {
        "question": "What is the baggage allowance for economy class?",
        "expected_in_chunks": ["23 kg", "Economy"],
        "expected_in_answer": ["23"],
    },
    {
        "question": "How do I get to the airport by metro?",
        "expected_in_chunks": ["Metro", "Line 4", "Blue Line"],
        "expected_in_answer": ["metro", "train"],
    },
    {
        "question": "What items are prohibited in carry-on bags?",
        "expected_in_chunks": ["knives", "firearms", "Sharp"],
        "expected_in_answer": ["knives", "firearms"],
    },
    {
        "question": "How much does airport parking cost?",
        "expected_in_chunks": ["parking", "per day"],
        "expected_in_answer": ["parking"],
    },
    {
        "question": "Is free Wi-Fi available?",
        "expected_in_chunks": ["Wi-Fi", "SKP-FreeWiFi"],
        "expected_in_answer": ["Wi-Fi", "free"],
    },
    {
        "question": "Where is the lost and found office?",
        "expected_in_chunks": ["Lost and Found", "Terminal 1"],
        "expected_in_answer": ["Terminal 1"],
    },
    {
        "question": "What lounges are available?",
        "expected_in_chunks": ["Lounge", "SkyClub"],
        "expected_in_answer": ["lounge"],
    },
    {
        "question": "When do check-in counters open?",
        "expected_in_chunks": ["3 hours", "2 hours"],
        "expected_in_answer": ["hour"],
    },
    {
        "question": "Are there prayer rooms at the airport?",
        "expected_in_chunks": ["prayer", "multi-faith"],
        "expected_in_answer": ["prayer"],
    },
    {
        "question": "What is the weather like today?",
        "expected_in_chunks": [],  # Should NOT find relevant chunks
        "expected_in_answer": ["sorry", "don't have"],  # Should decline
    },
    {
        "question": "Where can I find a pharmacy?",
        "expected_in_chunks": ["Pharmacy", "AirPharm"],
        "expected_in_answer": ["pharmacy"],
    },
    {
        "question": "How much does a taxi to city center cost?",
        "expected_in_chunks": ["taxi", "$35"],
        "expected_in_answer": ["35", "50"],
    },
    {
        "question": "What are the rules for carrying liquids?",
        "expected_in_chunks": ["100 ml", "Liquids"],
        "expected_in_answer": ["100", "ml"],
    },
    {
        "question": "Can I travel with my pet?",
        "expected_in_chunks": ["Pet", "carrier"],
        "expected_in_answer": ["pet"],
    },
]


def evaluate_retrieval(retriever, test_cases):
    """Evaluate retrieval accuracy (Hit Rate @ K)."""
    print("=" * 60)
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    hits = 0
    total = 0

    for i, tc in enumerate(test_cases, 1):
        question = tc["question"]
        expected = tc["expected_in_chunks"]

        # Skip the "should not find" test case for retrieval
        if not expected:
            continue

        total += 1
        docs = retriever.invoke(question)
        all_chunk_text = " ".join(doc.page_content for doc in docs)

        # Check if at least one expected keyword is in the retrieved chunks
        found = any(kw.lower() in all_chunk_text.lower() for kw in expected)

        status = "✅ HIT" if found else "❌ MISS"
        if found:
            hits += 1

        print(f"  [{i:2d}] {status}  |  {question}")
        if not found:
            print(f"       Expected: {expected}")
            print(f"       Got: {all_chunk_text[:100]}...")

    hit_rate = (hits / total) * 100 if total > 0 else 0
    print(f"\n  Retrieval Hit Rate @ {RETRIEVER_TOP_K}: {hits}/{total} = {hit_rate:.1f}%")
    print()
    return hit_rate


def evaluate_answers(chain, retriever, test_cases):
    """Evaluate answer quality (keyword-based relevance check)."""
    print("=" * 60)
    print("ANSWER QUALITY EVALUATION")
    print("=" * 60)

    correct = 0
    faithful = 0
    total = len(test_cases)

    for i, tc in enumerate(test_cases, 1):
        question = tc["question"]
        expected = tc["expected_in_answer"]

        answer = chain.invoke(question)
        docs = retriever.invoke(question)
        all_chunk_text = " ".join(doc.page_content for doc in docs)

        # Relevance: Does the answer contain expected keywords?
        is_relevant = any(kw.lower() in answer.lower() for kw in expected)

        # Faithfulness: Is the answer grounded in retrieved chunks?
        # (Simple check: answer keywords should appear in chunks OR answer says "sorry")
        is_faithful = (
            "sorry" in answer.lower()
            or any(word.lower() in all_chunk_text.lower()
                   for word in answer.split()
                   if len(word) > 4)
        )

        if is_relevant:
            correct += 1
        if is_faithful:
            faithful += 1

        rel_status = "✅" if is_relevant else "❌"
        faith_status = "✅" if is_faithful else "⚠️"

        print(f"  [{i:2d}] Relevance: {rel_status}  Faithfulness: {faith_status}  |  {question}")
        print(f"       Answer: {answer[:120]}{'...' if len(answer) > 120 else ''}")
        print()

    relevance_pct = (correct / total) * 100
    faithfulness_pct = (faithful / total) * 100

    print(f"  Answer Relevance:   {correct}/{total} = {relevance_pct:.1f}%")
    print(f"  Answer Faithfulness: {faithful}/{total} = {faithfulness_pct:.1f}%")
    print()
    return relevance_pct, faithfulness_pct


def main():
    print("\n🔧 Loading pipeline...\n")
    vs = load_vector_store()
    result = build_chain(vs)
    chain = result["chain"]
    retriever = result["retriever"]

    hit_rate = evaluate_retrieval(retriever, TEST_CASES)
    relevance, faithfulness = evaluate_answers(chain, retriever, TEST_CASES)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("FINAL ACCURACY REPORT")
    print("=" * 60)
    print(f"  📊 Retrieval Hit Rate @ {RETRIEVER_TOP_K}:  {hit_rate:.1f}%")
    print(f"  📊 Answer Relevance:           {relevance:.1f}%")
    print(f"  📊 Answer Faithfulness:        {faithfulness:.1f}%")
    print(f"  📊 Overall Score:              {(hit_rate + relevance + faithfulness) / 3:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

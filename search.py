"""
Query interface for the chatbot's "question" intent path.

Two-stage Qwen pipeline:
    1. Cosine search → top 3 candidate chunks
    2. Qwen ranks candidates → picks the most relevant one
    3. Qwen explains the topic using the winning chunk as context

Usage as a module:
    from search import SearchEngine

    engine = SearchEngine()

    # Stage 1: cosine similarity → top 3
    results = engine.search("Kayıt yenileme nasıl yapılır?")

    # Stage 2: build prompt for Qwen to rank
    ranking_prompt = engine.build_ranking_prompt("Kayıt yenileme nasıl yapılır?", results)
    # → feed ranking_prompt to Qwen → get back "1", "2", or "3"

    # Stage 3: build prompt for Qwen to explain
    best = results[chosen_index]
    explanation_prompt = engine.build_explanation_prompt("Kayıt yenileme nasıl yapılır?", best)
    # → feed explanation_prompt to Qwen → get the final answer

Usage from CLI:
    python search.py "Sınav tarihleri ne zaman?"
    python search.py --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import DB_DIR, EMBEDDING_MODEL, TOP_K, SIMILARITY_THRESHOLD
from vectorizer import Vectorizer
from vector_store import VectorStore, SearchResult


def _format_page_info(result: SearchResult) -> str:
    """Format page range as a compact string."""
    if result.page_start == result.page_end:
        return str(result.page_start)
    return f"{result.page_start}-{result.page_end}"


class SearchEngine:
    """
    High-level search interface for the chatbot.

    Designed around a two-stage Qwen pipeline:
        search() → build_ranking_prompt() → build_explanation_prompt()
    """

    def __init__(
        self,
        db_dir: str | Path = DB_DIR,
        model_name: str = EMBEDDING_MODEL,
    ):
        self.store = VectorStore.load(db_dir)
        self.vectorizer = Vectorizer(model_name=model_name)

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[SearchResult]:
        """
        Stage 1: Cosine similarity search → top-K candidates.

        Parameters
        ----------
        query : str
            The user's question (in Turkish).
        top_k : int
            Maximum number of candidates (default: 3).
        threshold : float
            Minimum cosine similarity to include.

        Returns
        -------
        list[SearchResult]
            Up to top_k results, ranked by descending cosine similarity.
        """
        query_vector = self.vectorizer.embed_query(query)
        return self.store.search(query_vector, top_k=top_k, threshold=threshold)

    # ── Stage 2: Qwen ranking ──────────────────────────────────────────────

    def build_ranking_prompt(
        self,
        query: str,
        results: list[SearchResult],
    ) -> str:
        """
        Build a prompt for Qwen to pick the most relevant candidate.

        Qwen should respond with ONLY the number (1, 2, or 3) of the
        most relevant candidate. This keeps parsing trivial.

        Parameters
        ----------
        query : str
            The original user question.
        results : list[SearchResult]
            The top-K results from `search()`.

        Returns
        -------
        str
            A ready-to-use prompt string for Qwen 2.5.
        """
        if not results:
            return ""

        candidates = []
        for i, r in enumerate(results, 1):
            page = _format_page_info(r)
            candidates.append(
                f"--- Aday {i} ---\n"
                f"[Kaynak: {r.source_file}, Sayfa: {page}, Bölüm: {r.section_title}]\n"
                f"{r.text}"
            )

        candidates_block = "\n\n".join(candidates)

        return (
            f"Aşağıda bir kullanıcı sorusu ve {len(results)} aday metin parçası bulunmaktadır.\n"
            f"Kullanıcının sorusuna en alakalı olan aday metnin YALNIZCA numarasını yaz "
            f"(1, 2 veya 3). Başka hiçbir şey yazma.\n\n"
            f"Kullanıcı sorusu: {query}\n\n"
            f"{candidates_block}\n\n"
            f"En alakalı adayın numarası:"
        )

    @staticmethod
    def parse_ranking_response(response: str, num_candidates: int) -> int:
        """
        Parse Qwen's ranking response into a 0-based index.

        Extracts the first digit from the response and converts to 0-based.
        Falls back to 0 (the highest cosine-similarity result) on parse failure.

        Parameters
        ----------
        response : str
            Qwen's raw response (expected to be "1", "2", or "3").
        num_candidates : int
            Number of candidates that were presented.

        Returns
        -------
        int
            0-based index into the results list.
        """
        # Extract the first digit
        for char in response.strip():
            if char.isdigit():
                idx = int(char) - 1  # Convert to 0-based
                if 0 <= idx < num_candidates:
                    return idx
                break

        # Fallback: the cosine-similarity winner (index 0)
        return 0

    # ── Stage 3: Qwen explanation ──────────────────────────────────────────

    def build_explanation_prompt(
        self,
        query: str,
        result: SearchResult,
    ) -> str:
        """
        Build a prompt for Qwen to generate a full explanation.

        Takes the single winning result from stage 2 and asks Qwen to
        produce a clear, helpful answer grounded in that context.

        Parameters
        ----------
        query : str
            The original user question.
        result : SearchResult
            The single best result chosen by Qwen in stage 2.

        Returns
        -------
        str
            A ready-to-use prompt string for Qwen 2.5.
        """
        page = _format_page_info(result)

        return (
            f"Sen bir üniversite rehber asistanısın. Aşağıdaki kaynak bilgiye dayanarak "
            f"öğrencinin sorusunu açık, anlaşılır ve yardımcı bir şekilde yanıtla.\n\n"
            f"Kaynak bilgi:\n"
            f"[Dosya: {result.source_file}, Sayfa: {page}, Bölüm: {result.section_title}]\n"
            f"{result.text}\n\n"
            f"Öğrencinin sorusu: {query}\n\n"
            f"Yanıt:"
        )

    # ── Convenience: full pipeline helper ──────────────────────────────────

    def get_prompts(self, query: str) -> dict:
        """
        Convenience method that runs the cosine search and returns
        everything needed for the two Qwen stages.

        Returns
        -------
        dict with keys:
            - "results": list[SearchResult]  — the top 3 candidates
            - "ranking_prompt": str           — prompt for Qwen stage 2
            - "has_results": bool             — whether any results were found

        After getting Qwen's ranking response, call:
            idx = engine.parse_ranking_response(qwen_response, len(results))
            explanation_prompt = engine.build_explanation_prompt(query, results[idx])
        """
        results = self.search(query)
        return {
            "results": results,
            "ranking_prompt": self.build_ranking_prompt(query, results),
            "has_results": len(results) > 0,
        }



def _interactive_mode(engine: SearchEngine) -> None:
    """Run an interactive search REPL."""
    print("\n🔍 Interactive search mode (type 'q' to quit)\n")

    while True:
        try:
            query = input("Soru: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Bye!")
            break

        if not query or query.lower() in ("q", "quit", "exit", "çıkış"):
            print("👋 Bye!")
            break

        results = engine.search(query)

        if not results:
            print("  ❌ İlgili bilgi bulunamadı.\n")
            continue

        for i, r in enumerate(results, 1):
            page_info = (
                f"{r.page_start}"
                if r.page_start == r.page_end
                else f"{r.page_start}-{r.page_end}"
            )
            print(f"\n  ── Result {i} (score: {r.score:.3f}) ──")
            print(f"  📁 {r.source_file} | Sayfa {page_info} | {r.section_title}")
            # Print first ~300 chars of the chunk
            preview = r.text[:300]
            if len(r.text) > 300:
                preview += "…"
            print(f"  {preview}")

        print()


def main():
    parser = argparse.ArgumentParser(description="Search the university vector DB.")
    parser.add_argument(
        "query",
        nargs="?",
        help="Search query (omit for interactive mode)",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive REPL mode",
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=TOP_K,
        help=f"Number of results (default: {TOP_K})",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DB_DIR,
        help=f"Path to vector DB (default: {DB_DIR})",
    )
    args = parser.parse_args()

    engine = SearchEngine(db_dir=args.db_dir)

    if args.interactive or args.query is None:
        _interactive_mode(engine)
    else:
        results = engine.search(args.query, top_k=args.top_k)
        if not results:
            print("İlgili bilgi bulunamadı.")
            sys.exit(0)

        for i, r in enumerate(results, 1):
            page_info = (
                f"{r.page_start}"
                if r.page_start == r.page_end
                else f"{r.page_start}-{r.page_end}"
            )
            print(f"\n── Result {i} (score: {r.score:.3f}) ──")
            print(f"📁 {r.source_file} | Sayfa {page_info} | {r.section_title}")
            print(r.text[:500])


if __name__ == "__main__":
    main()

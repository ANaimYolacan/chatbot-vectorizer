"""
Full chatbot orchestrator.

Ties together intent classification (SVM placeholder), cosine search,
and two-stage Qwen reasoning into a single Chatbot class.

Usage:
    from chatbot import Chatbot

    bot = Chatbot()
    response = bot.respond("Kayıt yenileme nasıl yapılır?")
    print(response.answer)
    print(response.source)   # citation info

CLI:
    python chatbot.py                  # Interactive chat mode
    python chatbot.py --single "..."   # Single question
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from config import DB_DIR, QWEN_MODEL
from search import SearchEngine
from qwen_model import QwenModel


# ── Intent enum (matches your SVM output) ───────────────────────────────────────

class Intent(str, Enum):
    CHAT     = "chat"
    ABUSE    = "abuse"
    QUESTION = "question"


# ── Response dataclass ──────────────────────────────────────────────────────────

@dataclass
class ChatResponse:
    """Structured response from the chatbot."""

    intent: Intent
    answer: str
    source: Optional[str] = None       # e.g. "kayit_kilavuzu.pdf, Sayfa 2, Bölüm: Kayıt"
    confidence: Optional[float] = None # cosine similarity score of the best chunk


# ── Chatbot ─────────────────────────────────────────────────────────────────────

class Chatbot:
    """
    University chatbot orchestrator.

    Pipeline:
        User message
            → SVM intent classification (chat / abuse / question)
            → If "question":
                → Cosine search (top 3 chunks)
                → Qwen ranks the 3 candidates → picks best
                → Qwen explains the topic using the best chunk
            → If "chat":
                → Qwen generates a friendly conversational response
            → If "abuse":
                → Returns a polite warning
    """

    def __init__(
        self,
        db_dir: str = DB_DIR,
        qwen_model_name: str = QWEN_MODEL,
        intent_classifier=None,
    ):
        """
        Parameters
        ----------
        db_dir : str
            Path to the FAISS vector store.
        qwen_model_name : str
            Hugging Face model ID for Qwen 2.5.
        intent_classifier : callable or None
            A function that takes a string and returns an Intent.
            If None, a placeholder that always returns QUESTION is used.
            Replace this with your trained SVM classifier.
        """
        print("=" * 60)
        print("  UNIVERSITY CHATBOT — INITIALISING")
        print("=" * 60)

        # Load search engine (embedding model + FAISS)
        print("\nLoading search engine…")
        self.search_engine = SearchEngine(db_dir=db_dir)

        # Load Qwen 2.5
        print("\nLoading Qwen…")
        self.qwen = QwenModel(model_name=qwen_model_name)

        # Intent classifier
        if intent_classifier is not None:
            self.classify_intent = intent_classifier
        else:
            print("\nNo SVM classifier provided — defaulting all intents to QUESTION")
            print("Replace with your trained SVM by passing intent_classifier=your_svm_fn")

        print(f"\n{'=' * 60}")
        print("  ✅ CHATBOT READY")
        print(f"{'=' * 60}\n")

    # ── Intent classification (placeholder) ─────────────────────────────────

    def classify_intent(self, message: str) -> Intent:
        """
        Placeholder intent classifier.

        *** REPLACE THIS with your trained SVM ***

        Your SVM should:
            1. Vectorise the message (e.g. TF-IDF or count vectorizer)
            2. Predict one of: "chat", "abuse", "question"
            3. Return the corresponding Intent enum value

        Example integration:
            from sklearn.svm import SVC
            from sklearn.feature_extraction.text import TfidfVectorizer

            class SVMClassifier:
                def __init__(self, model_path):
                    self.vectorizer = joblib.load("tfidf.pkl")
                    self.svm = joblib.load("svm.pkl")

                def __call__(self, message: str) -> Intent:
                    X = self.vectorizer.transform([message])
                    label = self.svm.predict(X)[0]
                    return Intent(label)

            bot = Chatbot(intent_classifier=SVMClassifier("models/"))
        """
        return Intent.QUESTION

    # ── Response handlers ───────────────────────────────────────────────────

    def _handle_abuse(self, message: str) -> ChatResponse:
        """Handle abusive messages with a polite warning."""
        return ChatResponse(
            intent=Intent.ABUSE,
            answer=(
                "Bu tür mesajlara yanıt veremiyorum. "
                "Lütfen saygılı bir dil kullanarak tekrar deneyin. "
                "Size yardımcı olmaktan memnuniyet duyarım."
            ),
        )

    def _handle_chat(self, message: str) -> ChatResponse:
        """Handle casual chat with Qwen (no document lookup needed)."""
        response = self.qwen.chat(
            user_message=message,
            system_message=(
                "Sen bir üniversite asistanısın. Öğrencilerle samimi ve yardımcı "
                "bir şekilde sohbet et. Kısa ve doğal yanıtlar ver."
            ),
            max_new_tokens=256,
        )
        return ChatResponse(
            intent=Intent.CHAT,
            answer=response,
        )

    def _handle_question(self, message: str) -> ChatResponse:
        """
        Handle a university-related question using the full RAG pipeline.

        Stage 1: Cosine search → top 3 candidates
        Stage 2: Qwen ranks candidates → picks the best
        Stage 3: Qwen explains the topic using the best chunk
        """
        # ── Stage 1: Cosine similarity search ───────────────────────────────
        data = self.search_engine.get_prompts(message)

        if not data["has_results"]:
            return ChatResponse(
                intent=Intent.QUESTION,
                answer=(
                    "Üzgünüm, bu konuyla ilgili üniversite rehberlerinde "
                    "bir bilgi bulamadım. Lütfen sorunuzu farklı bir şekilde "
                    "sormayı deneyin veya öğrenci işlerine başvurun."
                ),
            )

        results = data["results"]

        # ── Stage 2: Qwen ranks the candidates ─────────────────────────────
        ranking_prompt = data["ranking_prompt"]

        # Use low temperature for deterministic ranking
        ranking_response = self.qwen.generate(
            ranking_prompt,
            max_new_tokens=8,       # We only need a single digit
            temperature=0.1,        # Near-deterministic
        )

        best_idx = SearchEngine.parse_ranking_response(
            ranking_response, len(results)
        )
        best_result = results[best_idx]

        # ── Stage 3: Qwen generates explanation ────────────────────────────
        explanation_prompt = self.search_engine.build_explanation_prompt(
            message, best_result
        )

        answer = self.qwen.generate(
            explanation_prompt,
            max_new_tokens=512,
            temperature=0.7,
        )

        # Build source citation
        page = (
            str(best_result.page_start)
            if best_result.page_start == best_result.page_end
            else f"{best_result.page_start}-{best_result.page_end}"
        )
        source = (
            f"{best_result.source_file}, Sayfa {page}, "
            f"Bölüm: {best_result.section_title}"
        )

        return ChatResponse(
            intent=Intent.QUESTION,
            answer=answer,
            source=source,
            confidence=best_result.score,
        )

    # ── Main entry point ────────────────────────────────────────────────────

    def respond(self, message: str) -> ChatResponse:
        """
        Process a user message and return a structured response.

        This is the main entry point your application should call.

        Parameters
        ----------
        message : str
            The user's input message.

        Returns
        -------
        ChatResponse
            Contains intent, answer, and optionally source citation.
        """
        message = message.strip()
        if not message:
            return ChatResponse(
                intent=Intent.CHAT,
                answer="Bir şey sormak ister misiniz?",
            )

        # Classify intent
        intent = self.classify_intent(message)

        if intent == Intent.ABUSE:
            return self._handle_abuse(message)
        elif intent == Intent.CHAT:
            return self._handle_chat(message)
        else:
            return self._handle_question(message)


# ── CLI ─────────────────────────────────────────────────────────────────────────

def _interactive_chat(bot: Chatbot) -> None:
    """Run an interactive chat session."""
    print("Üniversite Asistanı — Sohbet Modu")
    print("Çıkmak için 'q' yazın.\n")

    while True:
        try:
            user_input = input("Siz: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Görüşürüz!")
            break

        if not user_input or user_input.lower() in ("q", "quit", "exit", "çıkış"):
            print("👋 Görüşürüz!")
            break

        response = bot.respond(user_input)

        print(f"\n🤖 [{response.intent.value.upper()}] Asistan: {response.answer}")
        if response.source:
            print(f"   📄 Kaynak: {response.source}")
        if response.confidence is not None:
            print(f"   📊 Güven: {response.confidence:.3f}")
        print()


def main():
    parser = argparse.ArgumentParser(description="University chatbot with Qwen 2.5")
    parser.add_argument(
        "--single", "-s",
        type=str,
        help="Ask a single question and exit",
    )
    parser.add_argument(
        "--db-dir",
        type=str,
        default=DB_DIR,
        help=f"Path to vector DB (default: {DB_DIR})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=QWEN_MODEL,
        help=f"Qwen model name (default: {QWEN_MODEL})",
    )
    args = parser.parse_args()

    bot = Chatbot(db_dir=args.db_dir, qwen_model_name=args.model)

    if args.single:
        response = bot.respond(args.single)
        print(f"\n🤖 {response.answer}")
        if response.source:
            print(f"\n📄 Kaynak: {response.source}")
    else:
        _interactive_chat(bot)


if __name__ == "__main__":
    main()

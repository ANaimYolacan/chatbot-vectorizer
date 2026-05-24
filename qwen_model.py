"""
Qwen 2.5 local model wrapper.

Loads the model once and provides a simple generate() interface,
plus chat-aware generation using Qwen's chat template.

First run will download the model weights from Hugging Face (~3 GB for 1.5B).
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    QWEN_MODEL,
    QWEN_MAX_NEW_TOKENS,
    QWEN_TEMPERATURE,
    QWEN_TOP_P,
    QWEN_REPETITION_PENALTY,
)


class QwenModel:
    """
    Wrapper around a locally-running Qwen 2.5 Instruct model.

    Usage:
        model = QwenModel()
        response = model.generate("Merhaba, nasılsın?")
        response = model.chat("Kayıt yenileme nasıl yapılır?",
                              system="Sen bir üniversite asistanısın.")
    """

    def __init__(self, model_name: str = QWEN_MODEL, device: str | None = None):
        """
        Load the Qwen 2.5 model and tokenizer.

        Parameters
        ----------
        model_name : str
            Hugging Face model ID (e.g. "Qwen/Qwen2.5-1.5B-Instruct").
        device : str or None
            "cuda", "cpu", or None for auto-detection.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model_name = model_name

        print(f"🤖 Loading Qwen model: {model_name}")
        print(f"   Device: {device}")

        # Determine dtype based on device
        if device == "cuda":
            dtype = torch.float16
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()

        print(f"   ✅ Model loaded")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = QWEN_MAX_NEW_TOKENS,
        temperature: float = QWEN_TEMPERATURE,
        top_p: float = QWEN_TOP_P,
        repetition_penalty: float = QWEN_REPETITION_PENALTY,
    ) -> str:
        """
        Generate a completion for a raw prompt string.

        This sends the prompt directly without any chat template formatting.
        Use this for the ranking stage where the prompt is already fully
        constructed by SearchEngine.build_ranking_prompt().

        Parameters
        ----------
        prompt : str
            The full prompt text.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            Sampling temperature.
        top_p : float
            Nucleus sampling threshold.
        repetition_penalty : float
            Repetition penalty (>1.0 discourages repeats).

        Returns
        -------
        str
            The generated text (prompt stripped).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Strip the input tokens to get only the generated part
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def chat(
        self,
        user_message: str,
        system_message: str = "",
        max_new_tokens: int = QWEN_MAX_NEW_TOKENS,
        temperature: float = QWEN_TEMPERATURE,
        top_p: float = QWEN_TOP_P,
        repetition_penalty: float = QWEN_REPETITION_PENALTY,
    ) -> str:
        """
        Generate a response using Qwen's chat template.

        This applies the proper <|im_start|> / <|im_end|> formatting
        that Qwen 2.5 Instruct models expect.

        Parameters
        ----------
        user_message : str
            The user's message.
        system_message : str
            Optional system prompt to set the model's persona.
        max_new_tokens : int
            Maximum tokens to generate.

        Returns
        -------
        str
            The model's response.
        """
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        # Apply Qwen's chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        return self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

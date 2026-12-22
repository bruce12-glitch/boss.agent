import json
import os
import re
import time
from typing import Dict, Any


def _extract_json(raw_text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class UnifiedLLMClient:
    def __init__(self, backend: str, model: str, temperature: float = 0.2, sleep_sec: float = 1.6):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.sleep_sec = sleep_sec
        self.client = None
        self.genai_types = None
        self.vllm_engine = None
        self.hf_model = None
        self.tokenizer = None

        if backend == "nvidia":
            from openai import OpenAI

            api_key = os.getenv("NVIDIA_API_KEY")
            if not api_key:
                raise RuntimeError("Set NVIDIA_API_KEY (nvapi-...) in your environment first.")
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://integrate.api.nvidia.com/v1",
            )

        elif backend == "gemini":
            from google import genai
            from google.genai import types

            api_key = os.getenv("VERTEX_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
            if not api_key:
                raise RuntimeError("Set VERTEX_API_KEY or GEMINI_API_KEY in your environment first.")
            self.client = genai.Client(vertexai=api_key.startswith("AQ."), api_key=api_key)
            self.genai_types = types

        elif backend == "vllm":
            import torch
            from vllm import LLM, SamplingParams

            tp_size = int(os.getenv("BENCH_TP_SIZE", str(min(1, max(1, torch.cuda.device_count())))))
            gpu_util = float(os.getenv("BENCH_GPU_UTIL", "0.85"))
            common_kwargs = dict(
                model=model,
                tensor_parallel_size=tp_size,
                dtype="bfloat16",
                tokenizer_mode="hf",
                max_model_len=2048,
                gpu_memory_utilization=gpu_util,
                enable_prefix_caching=True,
                disable_custom_all_reduce=True,
            )
            try:
                self.vllm_engine = LLM(enforce_eager=False, **common_kwargs)
            except Exception as exc:
                print(f"[vLLM] CUDA-graph init failed ({exc}); falling back cleanly to enforce_eager=True", flush=True)
                self.vllm_engine = LLM(enforce_eager=True, **common_kwargs)
            self.sampling_cls = SamplingParams
            self.tokenizer = self.vllm_engine.get_tokenizer()

        elif backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                model,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            self.hf_model.eval()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _format_chat_prompt(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            merged = [{"role": "user", "content": f"{system}\n\n{user}"}]
            return self.tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)

    def ask_json(self, system: str, user: str, seed: int = 0) -> Dict[str, Any]:
        if self.backend == "nvidia":
            for attempt in range(5):
                try:
                    resp = self.client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        max_tokens=2048,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    )
                    choice = resp.choices[0]
                    content = (choice.message.content or "").strip()
                    if not content:
                        raise ValueError(f"Empty content (finish_reason={choice.finish_reason})")
                    time.sleep(self.sleep_sec)
                    return _extract_json(content)
                except Exception as exc:
                    msg = str(exc)
                    if any(code in msg for code in ("401", "403", "404", "410")):
                        raise RuntimeError(f"Non-retryable NVIDIA API error: {msg}") from exc
                    wait = min(30, 2 ** (attempt + 1))
                    print(f"[NVIDIA retry {attempt + 1}/5] {exc} -> sleeping {wait}s")
                    time.sleep(wait)
            raise RuntimeError("NVIDIA API failed after 5 retries.")

        if self.backend == "gemini":
            for attempt in range(5):
                try:
                    resp = self.client.models.generate_content(
                        model=self.model,
                        contents=user,
                        config=self.genai_types.GenerateContentConfig(
                            system_instruction=system,
                            temperature=self.temperature,
                            response_mime_type="application/json",
                        ),
                    )
                    if not resp.text:
                        raise ValueError("Empty model response")
                    time.sleep(self.sleep_sec)
                    return _extract_json(resp.text)
                except Exception as exc:
                    msg = str(exc)
                    if any(code in msg for code in ("401", "403", "404", "PERMISSION_DENIED", "API_KEY_INVALID")):
                        raise RuntimeError(f"Non-retryable API error: {msg}") from exc
                    wait = min(30, 2 ** (attempt + 1))
                    print(f"[Gemini retry {attempt + 1}/5] {exc} -> sleeping {wait}s")
                    time.sleep(wait)
            raise RuntimeError("Gemini API failed after 5 retries.")

        prompt = self._format_chat_prompt(system, user)

        if self.backend == "vllm":
            params = self.sampling_cls(temperature=self.temperature, max_tokens=256, seed=seed)
            outputs = self.vllm_engine.generate([prompt], params, use_tqdm=False)
            raw_text = outputs[0].outputs[0].text
            try:
                return _extract_json(raw_text)
            except Exception:
                return {"error": "parse_failed", "raw": raw_text}

        if self.backend == "hf":
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.hf_model.device)
            gen_kwargs = {
                "max_new_tokens": 256,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": True,
            }
            if self.temperature > 0:
                gen_kwargs.update({"do_sample": True, "temperature": self.temperature, "top_p": 0.95})
            else:
                gen_kwargs["do_sample"] = False
            with self.torch.inference_mode():
                out_ids = self.hf_model.generate(**inputs, **gen_kwargs)
            new_tokens = out_ids[0][inputs["input_ids"].shape[-1]:]
            raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            try:
                return _extract_json(raw_text)
            except Exception:
                return {"error": "parse_failed", "raw": raw_text}

        raise ValueError(f"Unhandled backend: {self.backend}")
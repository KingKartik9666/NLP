"""LLM/SLM stance classifier (Qwen3 + QLoRA): prompts, verbalizer, data, model, training.

Interfaces are frozen in docs/superpowers/specs/2026-11-29-llm-interfaces.md. Submodules are
imported explicitly (e.g. `from stance.llm.train import train_qlora`) so that importing the
package stays cheap.
"""

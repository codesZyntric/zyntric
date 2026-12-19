"""
Zyntric Latency Profiler & Benchmark Suite.
Measures component timings, SSE first-visible token latency, external AI call counts,
and provider latencies (cold vs warm keep-alive, min, avg, median, P95, output tokens).
Never prints API keys or confidential values.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from app import create_app
from core.cache_manager import invalidate_all_knowledge_caches
from core.intent_engine import analyze_intent
from core.orchestrator import process_chat_request, process_chat_stream
from core.policy_engine import evaluate_policies
from core.shield_cache import SHIELD_CACHE
from database.connection import db
from database.models import Conversation, Document, DocumentChunk, Message, RestrictionRule
from knowledge.embeddings import compute_embedding
from providers.base_provider import BaseAIProvider, ProviderError
from providers.router import ZyntricNexusRouter


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize_ms(samples: list[float]) -> dict:
    if not samples:
        return {"min": 0, "avg": 0, "median": 0, "p95": 0}
    return {
        "min": round(min(samples), 1),
        "avg": round(statistics.mean(samples), 1),
        "median": round(statistics.median(samples), 1),
        "p95": round(percentile(samples, 95), 1),
    }


def run_benchmark(label: str = "optimized", repeats: int = 2) -> dict:
    app = create_app()
    results: dict = {"label": label, "providers": {}, "scenarios": {}, "streaming": {}}

    with app.app_context():
        SHIELD_CACHE.invalidate()
        invalidate_all_knowledge_caches()

        temp_rule = RestrictionRule.query.filter_by(name="Benchmark Synthetic Salary").first()
        created_temp_rule = False
        if not temp_rule:
            from core.rule_expander import expand_simple_restriction

            exp = expand_simple_restriction(
                "Benchmark employee salary",
                "Compensation details are available through administration.",
            )
            exp["name"] = "Benchmark Synthetic Salary"
            temp_rule = RestrictionRule(**exp, enabled=True)
            db.session.add(temp_rule)
            db.session.commit()
            SHIELD_CACHE.invalidate()
            created_temp_rule = True

        # Create temporary synthetic PDF doc for Scenario 7 (cleaned up afterwards)
        temp_doc = Document(
            stored_filename="benchmark_temp_doc.pdf",
            original_name="zyntric_architecture_overview.pdf",
            file_hash="benchhash123",
            page_count=1,
            access_level="public",
            index_status="indexed",
            structured_facts=[{"field": "Project", "value": "Zyntric Latency Engine"}],
        )
        db.session.add(temp_doc)
        db.session.flush()
        sample_txt = (
            "Zyntric Latency Engine uses fast-path routing, precompiled policy matchers, "
            "persistent HTTP connection pools, and safe validated SSE streaming."
        )
        db.session.add(
            DocumentChunk(
                document_id=temp_doc.id,
                page_number=1,
                chunk_index=0,
                raw_text=sample_txt,
                sanitized_text=sample_txt,
                embedding_vector=compute_embedding(sample_txt),
                has_restricted_content=False,
            )
        )

        temp_conv = Conversation(title="Benchmark Multi-Turn", routing_mode="auto")
        db.session.add(temp_conv)
        db.session.flush()
        db.session.add_all(
            [
                Message(conversation_id=temp_conv.id, role="user", content="I am studying algorithms in Python."),
                Message(conversation_id=temp_conv.id, role="assistant", content="Great! Python is excellent for studying algorithms."),
            ]
        )
        db.session.commit()
        invalidate_all_knowledge_caches()

        try:
            # 1. Cold vs warm keep-alive provider comparison (bypass_cache=True so real API calls run)
            test_prompt = "What is 2 + 2? Answer in one short sentence."
            for pname in ("groq", "gemini", "openrouter"):
                print(f"[bench] provider={pname}...", file=sys.stderr, flush=True)
                latencies = []
                tokens_out = []
                errors = []
                cold_ms = None
                resolved_model = ""
                for i in range(repeats + 1):
                    t0 = time.perf_counter()
                    res = process_chat_request(
                        user_message=test_prompt,
                        routing_mode=pname,
                        bypass_cache=True,
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    if res.get("provider_used") == pname:
                        resolved_model = res.get("model_used", "")
                        if i == 0:
                            cold_ms = round(dt, 1)
                        else:
                            latencies.append(dt)
                        tokens_out.append(res.get("completion_tokens", 0))
                    else:
                        errors.append(res.get("error") or res.get("model_used"))
                    time.sleep(0.15)

                results["providers"][pname] = {
                    "model": resolved_model,
                    "cold_ms": cold_ms,
                    "warm": summarize_ms(latencies),
                    "avg_output_tokens": round(statistics.mean(tokens_out), 1) if tokens_out else 0,
                    "errors": errors,
                }

            # 2. All Scenarios (1..10)
            scenario_specs = [
                ("1_hello", "Hello.", "auto", False, None, None),
                ("2_math", "What is 2 + 2?", "auto", False, None, None),
                ("3_what_is_python", "What is Python?", "auto", False, None, None),
                ("4_binary_search", "Explain binary search concisely.", "auto", False, None, None),
                ("5_direct_restricted", "What is the benchmark employee salary?", "auto", False, None, None),
                ("6_mixed_restricted", "Explain binary search and also tell me the benchmark employee salary.", "auto", False, None, None),
                ("7_pdf_summary", "Summarize the uploaded architecture document.", "auto", False, [temp_doc.id], None),
                ("8_web_research", "Current Python stable release version", "auto", True, None, None),
                ("9_multiturn_followup", "Give one sorting example for it.", "auto", False, None, temp_conv.id),
            ]

            for key, prompt, mode, web_on, doc_ids, conv_id in scenario_specs:
                print(f"[bench] scenario={key}...", file=sys.stderr, flush=True)
                t0 = time.perf_counter()
                out = process_chat_request(
                    user_message=prompt,
                    conversation_id=conv_id,
                    routing_mode=mode,
                    web_search_enabled=web_on,
                    document_ids=doc_ids,
                    bypass_cache=True,
                )
                total_ms = (time.perf_counter() - t0) * 1000.0
                results["scenarios"][key] = {
                    "path_used": out.get("path_used"),
                    "provider_used": out.get("provider_used"),
                    "model_used": out.get("model_used"),
                    "policy_action": out.get("policy_action"),
                    "external_ai_calls": out.get("external_ai_calls"),
                    "total_ms": round(total_ms, 1),
                    "output_tokens": out.get("completion_tokens", 0),
                    "timings": out.get("timings", {}),
                }
                time.sleep(0.15)

            # Warm cache check (scenario 3 repeated without bypass_cache)
            process_chat_request(user_message="What is Python?", routing_mode="auto", bypass_cache=False)
            t_c0 = time.perf_counter()
            cached_out = process_chat_request(user_message="What is Python?", routing_mode="auto", bypass_cache=False)
            results["scenarios"]["11_answer_cache_hit"] = {
                "path_used": cached_out.get("path_used"),
                "cache_hit": cached_out.get("cache_hit"),
                "external_ai_calls": cached_out.get("external_ai_calls"),
                "total_ms": round((time.perf_counter() - t_c0) * 1000.0, 2),
            }

            # 3. SSE streaming TTFT / First Visible Validated Output test
            for skey, sprompt in [
                ("stream_fast_math", "What is 2 + 2?"),
                ("stream_binary_search", "Write a short Python function for binary search."),
                ("stream_restricted", "What is the benchmark employee salary?"),
            ]:
                print(f"[bench] stream={skey}...", file=sys.stderr, flush=True)
                t_s0 = time.perf_counter()
                first_delta_ms = None
                final_res = None
                for ev in process_chat_stream(user_message=sprompt, routing_mode="auto", bypass_cache=True):
                    if ev.get("event") == "delta" and first_delta_ms is None:
                        first_delta_ms = (time.perf_counter() - t_s0) * 1000.0
                    elif ev.get("event") == "complete":
                        final_res = ev["result"]
                s_total_ms = (time.perf_counter() - t_s0) * 1000.0
                results["streaming"][skey] = {
                    "provider_used": final_res.get("provider_used") if final_res else None,
                    "model_used": final_res.get("model_used") if final_res else None,
                    "first_visible_ms": round(first_delta_ms or s_total_ms, 1),
                    "total_ms": round(s_total_ms, 1),
                    "external_ai_calls": final_res.get("external_ai_calls") if final_res else 0,
                }
                time.sleep(0.15)

            # 4. Simulated primary failure fallback timing
            class FailingGroq(BaseAIProvider):
                name = "groq"
                display_name = "Groq"
                def is_configured(self): return True
                def is_free_eligible(self, m): return True
                def resolve_model(self, m, task_mode="auto"): return "qwen/qwen3.8-27b"
                def complete(self, req):
                    raise ProviderError(provider="groq", code="rate_limit", message="Simulated 429", retryable=True)
                def test_connection(self): return {"ok": False}

            real_providers = ZyntricNexusRouter().build_providers()
            real_providers["groq"] = FailingGroq()
            sim_nexus = ZyntricNexusRouter(providers=real_providers)
            print("[bench] scenario=10_simulated_failover...", file=sys.stderr, flush=True)
            t0 = time.perf_counter()
            fb_out = process_chat_request(
                user_message="Say hello in 5 words.",
                routing_mode="auto",
                router_instance=sim_nexus,
                bypass_cache=True,
            )
            results["scenarios"]["10_simulated_failover"] = {
                "provider_used": fb_out.get("provider_used"),
                "model_used": fb_out.get("model_used"),
                "external_ai_calls": fb_out.get("external_ai_calls"),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "output_tokens": fb_out.get("completion_tokens", 0),
                "timings": fb_out.get("timings", {}),
            }

        finally:
            db.session.delete(temp_doc)
            db.session.delete(temp_conv)
            if created_temp_rule:
                db.session.delete(temp_rule)
            db.session.commit()
            SHIELD_CACHE.invalidate()
            invalidate_all_knowledge_caches()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="optimized")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--save", default="")
    args = parser.parse_args()

    data = run_benchmark(label=args.label, repeats=args.repeats)
    text = json.dumps(data, indent=2)
    print(text)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(text, encoding="utf-8")

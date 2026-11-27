"""Unit tests for non-destructive runtime ablation switches."""
from __future__ import annotations

import pytest

from app.services.orm_schema.ablation_config import (
    VALID_ABLATION_FLAGS,
    AblationConfig,
    ablation_scope,
    get_ablation_config,
    parse_ablation_flags,
)
from app.services.orm_schema.fts_field_weights import match_bm25_score_sql


def test_default_ablation_is_all_false():
    cfg = get_ablation_config()
    assert not cfg.any_active()
    assert cfg.active_flags() == ()
    sql = match_bm25_score_sql()
    assert "5.0 * coalesce" in sql
    assert "2.0 * coalesce" in sql
    assert "1.0 * coalesce" in sql


def test_parse_and_scope_toggles_and_resets():
    flags = parse_ablation_flags("flat_bm25, no_dir_weights")
    assert set(flags) == {"flat_bm25", "no_dir_weights"}

    with ablation_scope(["flat_bm25", "no_dir_weights"]) as active:
        assert active.flat_bm25 is True
        assert active.no_dir_weights is True
        assert active.no_role_tag is False
        sql = match_bm25_score_sql()
        assert sql.count("1.0 * coalesce") == 3
        assert "5.0 * coalesce" not in sql

    # ContextVar resets cleanly after exiting scope
    assert not get_ablation_config().any_active()
    assert "5.0 * coalesce" in match_bm25_score_sql()


def test_unknown_flag_raises():
    with pytest.raises(ValueError, match="Unknown ablation flag"):
        AblationConfig.from_flags("not_a_real_flag")


def test_all_valid_flags_instantiate():
    cfg = AblationConfig.from_flags(VALID_ABLATION_FLAGS)
    assert set(cfg.active_flags()) == set(VALID_ABLATION_FLAGS)


def test_offline_bpe_tokenizer_and_ledger_consistency():
    from app.core.tokenizer import count_tokens
    from app.services.orm_schema.render_schema_catalog import _est_tokens as est_main
    from tests.orm_code_graph.tools.render_schema_catalog import _est_tokens as est_base
    from tests.orm_mart.harness.run_mart_agent import build_mart_system_messages
    from benchmarks.run_operator_ablations import run_table3a_token_and_gate_ledger

    sample = "SELECT store_no, SUM(sales_amount) FROM sales_order WHERE 销售='面品'"
    tok = count_tokens(sample)
    assert tok > 0
    assert est_main(sample) == tok
    assert est_base(sample) == tok

    ledger = run_table3a_token_and_gate_ledger()
    stages = ledger["prompt_compression_stages"]
    assert len(stages) == 4
    prev_tot = float("inf")
    for s in stages:
        part_sum = (
            s["nld_policy_tokens"]
            + s["s2_tokens"]
            + s["sbiz_tokens"]
            + s["s3_pdmap_tokens"]
            + s["s4_tokens"]
            + s["s5_tokens"]
            + s["s7_tokens"]
        )
        assert part_sum == s["total_persistent_tokens"]
        assert s["total_persistent_tokens"] < prev_tot
        prev_tot = s["total_persistent_tokens"]

    # Stage 3 must match the exact persistent system messages emitted by build_mart_system_messages()
    # (first 7 messages: NLD, Policy, S2, SBIZ, S4, S5, MART_SLIM_MAP; optional runtime msg[7] is board_ask_context).
    msgs = build_mart_system_messages()
    persistent_texts = [
        "".join(str(getattr(c, "text", "") or "") for c in (m.contents or []))
        for m in msgs[:7]
    ]
    assert sum(count_tokens(t) for t in persistent_texts) == stages[-1]["total_persistent_tokens"]

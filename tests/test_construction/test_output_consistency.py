"""Deterministic output-consistency evaluations for data construction."""

from .test_data_construction import (
    _assert_construction_output_contract_is_consistent_across_kinds,
    _assert_student_query_pipeline_output_consistency,
)


def test_student_query_pipeline_output_consistency(tmp_path):
    """Five mocked pipeline runs must produce one stable semantic signature."""
    _assert_student_query_pipeline_output_consistency(tmp_path)


def test_construction_output_contract_is_consistent_across_kinds(tmp_path):
    """Every output kind must share one normalized record contract."""
    _assert_construction_output_contract_is_consistent_across_kinds(tmp_path)

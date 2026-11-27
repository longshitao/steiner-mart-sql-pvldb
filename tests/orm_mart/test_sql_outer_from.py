"""VG-5b: outermost FROM driving table, CTE inner FROM ignored."""

from tests.orm_mart.harness.sql_outer_from import outer_from_table, with_cte_names

_A13_CTE = """
WITH lm AS (
  SELECT last_month_start, last_month_end FROM slice_meta
),
visit_cnt AS (
  SELECT ve.store_no, COUNT(*) AS visit_cnt
  FROM visit_event ve, lm
  WHERE CAST(ve.event_date AS DATE) BETWEEN lm.last_month_start AND lm.last_month_end
  GROUP BY ve.store_no
)
SELECT s.store_no, s.store_name, COALESCE(v.visit_cnt, 0) AS visit_cnt
FROM store s
LEFT JOIN visit_cnt v ON v.store_no = s.store_no
ORDER BY visit_cnt DESC
LIMIT 1
"""


def test_outer_from_cte_visit_event_driver_is_store():
    assert outer_from_table(_A13_CTE) == "store"


def test_outer_from_visit_event_as_driver():
    sql = "SELECT store_no, COUNT(*) FROM visit_event GROUP BY store_no"
    assert outer_from_table(sql) == "visit_event"


def test_outer_from_store_join_visit_event():
    sql = "SELECT s.store_no FROM store s LEFT JOIN visit_event ve ON ve.store_no = s.store_no"
    assert outer_from_table(sql) == "store"


def test_with_cte_names_a5_style():
    sql = """
    WITH base AS (
      SELECT r.employee_no FROM metric_rep_asof r JOIN person p ON p.employee_no = r.employee_no
    ),
    top_dormant AS (
      SELECT person_name FROM base
    )
    SELECT * FROM top_dormant
    """
    assert with_cte_names(sql) == {"base", "top_dormant"}
    assert outer_from_table(sql) == "top_dormant"


def test_outer_from_ignores_string_and_comment():
    sql = """
    -- FROM visit_event
    SELECT s.store_no FROM store s WHERE s.store_name = 'FROM visit_event'
    """
    assert outer_from_table(sql) == "store"

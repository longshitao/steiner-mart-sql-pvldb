"""BIRD-HybridMart 3-Domain Schemas, Deterministic Seed Data, S7 Catalogs & 60 Benchmark Queries.

Covers 3 canonical BIRD domains augmented with enterprise hybrid fact-mart perturbations:
  1. `retail_world` (Retail & Distribution: person, store, product, sales_order, visit_event + 4 metric_* marts)
  2. `financial` (Banking & Loans:bank_staff, client_account, loan_product, loan_contract, card_dispute_event + 4 metric_* marts)
  3. `formula_1` (Motorsport Analytics: f1_driver, constructor_team, circuit_track, race_result, pit_incident_event + 4 metric_* marts)

Each domain injects 5 systematic perturbations:
  - Perturbation 1 (Trap-I): Dual-Role Foreign Keys (Cyclic Triangle in unweighted graphs)
  - Perturbation 2 (Trap-II): Materialized Wormhole Marts (`metric_*` with denormalized FKs)
  - Perturbation 3 (Trap-III): Heterogeneous-Grain Marts & Two-Arm 1:N Chasm Fan-Out
  - Perturbation 4 (Trap-IV): Sparse Event Child Tables (30%+ zero-event parent entities)
  - Perturbation 5 (Trap-V): Defensive Negative Column Comments ("do NOT use as...")
"""
from __future__ import annotations

from typing import Any


def get_domain_definitions() -> dict[str, dict[str, Any]]:
    """Return DDL, seed SQL, S7 catalog, and column metadata for the 3 BIRD-HybridMart domains."""
    return {
        "retail_world": _build_retail_domain(),
        "financial": _build_financial_domain(),
        "formula_1": _build_formula1_domain(),
    }


def _build_retail_domain() -> dict[str, Any]:
    ddl_statements = [
        """
        CREATE TABLE rw_person (
            employee_no VARCHAR PRIMARY KEY,
            person_name VARCHAR,
            region_name VARCHAR
        );
        """,
        """
        CREATE TABLE rw_store (
            store_no VARCHAR PRIMARY KEY,
            store_name VARCHAR,
            channel_type VARCHAR,
            sales_employee_no VARCHAR,
            credit_limit_bonus DOUBLE
        );
        """,
        """
        CREATE TABLE rw_product (
            product_no VARCHAR PRIMARY KEY,
            product_name VARCHAR,
            category_l3 VARCHAR,
            list_tag_price DOUBLE,
            wholesale_unit_cost DOUBLE
        );
        """,
        """
        CREATE TABLE rw_sales_order (
            order_no VARCHAR,
            product_no VARCHAR,
            store_no VARCHAR,
            employee_no VARCHAR,
            order_date DATE,
            qty DOUBLE,
            sales_amount DOUBLE,
            reward_bonus_points DOUBLE,
            rebate_deduction DOUBLE,
            PRIMARY KEY (order_no, product_no)
        );
        """,
        """
        CREATE TABLE rw_visit_event (
            visit_id VARCHAR PRIMARY KEY,
            store_no VARCHAR,
            visitor_employee_no VARCHAR,
            visit_date DATE,
            dwell_minutes DOUBLE
        );
        """,
        """
        CREATE TABLE rw_metric_rep_asof (
            employee_no VARCHAR PRIMARY KEY,
            total_sales_win DOUBLE,
            active_store_cnt INTEGER,
            target_quota_win DOUBLE
        );
        """,
        """
        CREATE TABLE rw_metric_rep_category_asof (
            employee_no VARCHAR,
            category_l3 VARCHAR,
            cat_sales_win DOUBLE,
            cat_qty_win DOUBLE,
            PRIMARY KEY (employee_no, category_l3)
        );
        """,
        """
        CREATE TABLE rw_metric_sku_best_store (
            product_no VARCHAR PRIMARY KEY,
            best_store_no VARCHAR,
            champion_sales_win DOUBLE
        );
        """,
        """
        CREATE TABLE rw_metric_store_sku (
            store_no VARCHAR,
            product_no VARCHAR,
            last_order_days INTEGER,
            stockout_penalty_score DOUBLE,
            PRIMARY KEY (store_no, product_no)
        );
        """,
    ]

    seed_statements = [
        """
        INSERT INTO rw_person VALUES
            ('E01', 'Alice Chen', 'North'),
            ('E02', 'Bob Wang', 'North'),
            ('E03', 'Carol Li', 'South');
        """,
        """
        INSERT INTO rw_store VALUES
            ('S01', 'Metro Mart', 'Supermarket', 'E01', 5000.0),
            ('S02', 'Sunny Convenience', 'Convenience', 'E01', 2000.0),
            ('S03', 'Corner Grocery', 'Grocery', 'E02', 1500.0),
            ('S04', 'Harbor Hyper', 'Supermarket', 'E02', 8000.0),
            ('S05', 'Quiet Kiosk', 'Convenience', 'E03', 1000.0),
            ('S06', 'Dormant Shop', 'Grocery', 'E03', 500.0);
        """,
        """
        INSERT INTO rw_product VALUES
            ('P01', 'Classic Beef Noodle', 'InstantNoodle', 15.0, 9.5),
            ('P02', 'Spicy Ramen Pack', 'InstantNoodle', 18.0, 11.0),
            ('P03', 'Fine Wheat Flour', 'Flour', 25.0, 16.0),
            ('P04', 'Egg Dry Noodle', 'DryNoodle', 12.0, 7.5);
        """,
        # Crucial for Trap-I (Dual-Role):
        # Orders O1, O2 are written by E01 at store S01 (owned by E01).
        # Order O3 is written by E02 (substitute writer) at store S02 (owned by E01)!
        # Order O4 is written by E01 (cross-region writer) at store S03 (owned by E02)!
        # Order O5 is written by E02 at store S04 (owned by E02).
        # So for E01:
        #   - As order writer (rw_sales_order.employee_no = 'E01'): O1 (1000) + O2 (600) + O4 (400) = 2000.0
        #   - As store owner (rw_store.sales_employee_no = 'E01'): O1 (1000) + O2 (600) + O3 (900) = 2500.0
        #   - Under Cyclic Triangle (both E01): only O1 (1000) + O2 (600) = 1600.0!
        """
        INSERT INTO rw_sales_order VALUES
            ('O01', 'P01', 'S01', 'E01', DATE '2026-09-01', 100.0, 1000.0, 8800.0, 50.0),
            ('O02', 'P02', 'S01', 'E01', DATE '2026-09-05', 50.0,  600.0,  5200.0, 30.0),
            ('O03', 'P01', 'S02', 'E02', DATE '2026-09-10', 90.0,  900.0,  7100.0, 45.0),
            ('O04', 'P03', 'S03', 'E01', DATE '2026-09-12', 20.0,  400.0,  3300.0, 20.0),
            ('O05', 'P04', 'S04', 'E02', DATE '2026-09-15', 80.0,  800.0,  6400.0, 40.0);
        """,
        # Sparse visits (S05 and S06 have 0 visits -> 33.3% zero-visit stores for Trap-IV)
        """
        INSERT INTO rw_visit_event VALUES
            ('V01', 'S01', 'E01', DATE '2026-09-01', 35.0),
            ('V02', 'S01', 'E01', DATE '2026-09-08', 40.0),
            ('V03', 'S02', 'E01', DATE '2026-09-10', 25.0),
            ('V04', 'S03', 'E02', DATE '2026-09-12', 30.0),
            ('V05', 'S04', 'E02', DATE '2026-09-15', 45.0);
        """,
        # Materialized marts (Trap-II & Trap-III)
        # E01 has 2 categories in rw_metric_rep_category_asof -> naive join inflates total_sales_win (2000) to 4000!
        """
        INSERT INTO rw_metric_rep_asof VALUES
            ('E01', 2000.0, 2, 2200.0),
            ('E02', 1700.0, 2, 1800.0),
            ('E03', 0.0,    0, 1000.0);
        """,
        """
        INSERT INTO rw_metric_rep_category_asof VALUES
            ('E01', 'InstantNoodle', 1600.0, 150.0),
            ('E01', 'Flour',         400.0,  20.0),
            ('E02', 'InstantNoodle', 900.0,  90.0),
            ('E02', 'DryNoodle',     800.0,  80.0);
        """,
        # Wormhole mart: P01 was bought by S01 and S02, but best_store_no is only S01!
        """
        INSERT INTO rw_metric_sku_best_store VALUES
            ('P01', 'S01', 1000.0),
            ('P02', 'S01', 600.0),
            ('P03', 'S03', 400.0),
            ('P04', 'S04', 800.0);
        """,
        """
        INSERT INTO rw_metric_store_sku VALUES
            ('S01', 'P01', 2,  10.0),
            ('S01', 'P02', 5,  15.0),
            ('S02', 'P01', 1,  5.0),
            ('S03', 'P03', 8,  40.0),
            ('S04', 'P04', 3,  12.0);
        """,
    ]
    seed_statements.extend(_extra_retail_seed_statements())

    catalog = {
        "schema_version": 1,
        "dataset": {"id": "retail_world", "description": "BIRD Retail Hybrid Fact-Mart Schema"},
        "tables": [
            {"name": "rw_person", "kind": "table", "role": "dim", "business_name": "Sales Representative", "primary_key": ["employee_no"], "can_drive": True},
            {"name": "rw_store", "kind": "table", "role": "dim", "business_name": "Retail Store", "primary_key": ["store_no"], "can_drive": True},
            {"name": "rw_product", "kind": "table", "role": "dim", "business_name": "Product SKU", "primary_key": ["product_no"], "can_drive": True},
            {"name": "rw_sales_order", "kind": "table", "role": "fact", "business_name": "Sales Order Line", "primary_key": ["order_no", "product_no"]},
            {"name": "rw_visit_event", "kind": "table", "role": "fact", "business_name": "Store Visit Check-in", "primary_key": ["visit_id"]},
            {"name": "rw_metric_rep_asof", "kind": "table", "role": "summary", "business_name": "Rep Window Summary Mart", "primary_key": ["employee_no"]},
            {"name": "rw_metric_rep_category_asof", "kind": "table", "role": "summary", "business_name": "Rep x Category Summary Mart", "primary_key": ["employee_no", "category_l3"]},
            {"name": "rw_metric_sku_best_store", "kind": "table", "role": "summary", "business_name": "SKU Champion Store Mart", "primary_key": ["product_no"]},
            {"name": "rw_metric_store_sku", "kind": "table", "role": "summary", "business_name": "Store x SKU Replenishment Mart", "primary_key": ["store_no", "product_no"]},
        ],
        "relationships": [
            {
                "name": "rw_sales_order_employee_no__rw_person_employee_no",
                "from_table": "rw_sales_order",
                "to_table": "rw_person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Order writer rep (引单开单人)",
                "source": "fk",
                "role_tag": "引单",
                "path_label": "引单人",
            },
            {
                "name": "rw_store_sales_employee_no__rw_person_employee_no",
                "from_table": "rw_store",
                "to_table": "rw_person",
                "on": [["sales_employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Store owner rep (门店归属业代)",
                "source": "fk",
                "role_tag": "归属",
                "path_label": "门店归属",
            },
            {
                "name": "rw_sales_order_store_no__rw_store_store_no",
                "from_table": "rw_sales_order",
                "to_table": "rw_store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Purchasing store",
                "source": "fk",
                "path_label": "进货门店",
            },
            {
                "name": "rw_sales_order_product_no__rw_product_product_no",
                "from_table": "rw_sales_order",
                "to_table": "rw_product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Ordered product SKU",
                "source": "fk",
                "path_label": "订购商品",
            },
            {
                "name": "rw_visit_event_store_no__rw_store_store_no",
                "from_table": "rw_visit_event",
                "to_table": "rw_store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Visited store",
                "source": "fk",
                "role_tag": "门店维",
                "join_default": "left",
            },
            {
                "name": "rw_metric_rep_asof_employee_no__rw_person_employee_no",
                "from_table": "rw_metric_rep_asof",
                "to_table": "rw_person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Rep summary FK",
                "source": "fk",
            },
            {
                "name": "rw_metric_rep_category_asof_employee_no__rw_person_employee_no",
                "from_table": "rw_metric_rep_category_asof",
                "to_table": "rw_person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Rep category summary FK",
                "source": "fk",
            },
            {
                "name": "rw_metric_sku_best_store_product_no__rw_product_product_no",
                "from_table": "rw_metric_sku_best_store",
                "to_table": "rw_product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Denormalized SKU wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "冠军店",
            },
            {
                "name": "rw_metric_sku_best_store_best_store_no__rw_store_store_no",
                "from_table": "rw_metric_sku_best_store",
                "to_table": "rw_store",
                "on": [["best_store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Champion store FK",
                "source": "fk",
                "path_label": "冠军店",
            },
            {
                "name": "rw_metric_store_sku_product_no__rw_product_product_no",
                "from_table": "rw_metric_store_sku",
                "to_table": "rw_product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Denormalized SKU wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "店品周转",
            },
            {
                "name": "rw_metric_store_sku_store_no__rw_store_store_no",
                "from_table": "rw_metric_store_sku",
                "to_table": "rw_store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Store replenishment FK",
                "source": "fk",
                "path_label": "店品周转",
            },
        ],
    }

    columns_meta = [
        # Target vs Trap pairs for Perturbation 5 (Defensive Negative Comments)
        {
            "table_name": "rw_sales_order",
            "column_name": "sales_amount",
            "synonyms": "销售额 订单销售额",
            "comment": "Actual net transaction amount in RMB (成交金额).",
        },
        {
            "table_name": "rw_sales_order",
            "column_name": "reward_bonus_points",
            "synonyms": "积分",
            "comment": "Loyalty points;勿当销售额；不是订单销售额；严禁当销售额；do NOT use as sales revenue; never sum as sales revenue.",
        },
        {
            "table_name": "rw_product",
            "column_name": "wholesale_unit_cost",
            "synonyms": "批发单价 进货成本价",
            "comment": "Confirmed carton cost price (实际进货价).",
        },
        {
            "table_name": "rw_product",
            "column_name": "list_tag_price",
            "synonyms": "吊牌价",
            "comment": "Tag price;勿当批发单价；不是进货成本价；严禁当批发单价；do NOT use as wholesale cost; never treat as wholesale cost.",
        },
        {
            "table_name": "rw_store",
            "column_name": "sales_employee_no",
            "synonyms": "门店归属业代 负责业代",
            "comment": "Assigned territory rep ID (负责该店业代工号).",
        },
        {
            "table_name": "rw_visit_event",
            "column_name": "visitor_employee_no",
            "synonyms": "打卡人",
            "comment": "Visitor ID;不是门店归属业代；勿当负责业代；严禁当门店归属业代；do NOT use as store owner rep; never use as store owner rep.",
        },
        {
            "table_name": "rw_metric_rep_asof",
            "column_name": "total_sales_win",
            "synonyms": "业代全窗销额",
            "comment": "Pre-aggregated window total for the rep (全窗口汇总额).",
        },
        {
            "table_name": "rw_store",
            "column_name": "credit_limit_bonus",
            "synonyms": "授信额度",
            "comment": "Credit limit;勿当业代全窗销额；不是业代全窗销额；严禁当业代全窗销额；do NOT use as rep window sales; never count as rep window sales.",
        },
    ]

    return {
        "domain_id": "retail_world",
        "ddl": ddl_statements,
        "seeds": seed_statements,
        "catalog": catalog,
        "columns_meta": columns_meta,
    }


def _build_financial_domain() -> dict[str, Any]:
    ddl_statements = [
        """
        CREATE TABLE fin_bank_staff (
            staff_id VARCHAR PRIMARY KEY,
            staff_name VARCHAR,
            branch_name VARCHAR
        );
        """,
        """
        CREATE TABLE fin_client_account (
            account_id VARCHAR PRIMARY KEY,
            client_name VARCHAR,
            account_tier VARCHAR,
            relationship_manager_id VARCHAR,
            overdraft_penalty_limit DOUBLE
        );
        """,
        """
        CREATE TABLE fin_loan_product (
            loan_type_id VARCHAR PRIMARY KEY,
            product_title VARCHAR,
            risk_grade VARCHAR,
            annual_interest_rate DOUBLE,
            origination_fee_rate DOUBLE
        );
        """,
        """
        CREATE TABLE fin_loan_contract (
            contract_id VARCHAR PRIMARY KEY,
            account_id VARCHAR,
            loan_type_id VARCHAR,
            issuer_staff_id VARCHAR,
            issue_date DATE,
            principal_amount DOUBLE,
            withheld_tax_reserve DOUBLE
        );
        """,
        """
        CREATE TABLE fin_card_dispute_event (
            dispute_id VARCHAR PRIMARY KEY,
            account_id VARCHAR,
            filed_date DATE,
            dispute_amount DOUBLE
        );
        """,
        """
        CREATE TABLE fin_metric_staff_asof (
            staff_id VARCHAR PRIMARY KEY,
            total_issued_principal DOUBLE,
            managed_account_cnt INTEGER
        );
        """,
        """
        CREATE TABLE fin_metric_staff_risk_asof (
            staff_id VARCHAR,
            risk_grade VARCHAR,
            grade_principal_sum DOUBLE,
            contract_cnt INTEGER,
            PRIMARY KEY (staff_id, risk_grade)
        );
        """,
        """
        CREATE TABLE fin_metric_product_top_account (
            loan_type_id VARCHAR PRIMARY KEY,
            top_account_id VARCHAR,
            max_contract_principal DOUBLE
        );
        """,
        """
        CREATE TABLE fin_metric_account_loan_type (
            account_id VARCHAR,
            loan_type_id VARCHAR,
            active_contract_cnt INTEGER,
            overdue_days_max INTEGER,
            PRIMARY KEY (account_id, loan_type_id)
        );
        """,
    ]

    seed_statements = [
        """
        INSERT INTO fin_bank_staff VALUES
            ('B01', 'David Miller', 'Downtown'),
            ('B02', 'Elena Ross', 'Uptown'),
            ('B03', 'Frank Zhao', 'Harbor');
        """,
        """
        INSERT INTO fin_client_account VALUES
            ('A01', 'Apex Corp', 'VIP', 'B01', 50000.0),
            ('A02', 'Beacon LLC', 'VIP', 'B01', 40000.0),
            ('A03', 'Crest Holdings', 'Standard', 'B02', 20000.0),
            ('A04', 'Delta Partners', 'Standard', 'B02', 25000.0),
            ('A05', 'Echo Ventures', 'VIP', 'B03', 30000.0),
            ('A06', 'Frost Studio', 'Standard', 'B03', 10000.0);
        """,
        """
        INSERT INTO fin_loan_product VALUES
            ('L01', 'SME Working Loan', 'R1', 0.045, 0.012),
            ('L02', 'Equipment Lease Loan', 'R2', 0.055, 0.015),
            ('L03', 'Bridge Credit Line', 'R3', 0.072, 0.020);
        """,
        # Dual-Role Trap-I:
        # C01, C02 issued by B01 for account A01 (managed by B01): 50000 + 30000 = 80000
        # C03 issued by B02 for account A02 (managed by B01): 40000
        # C04 issued by B01 for account A03 (managed by B02): 25000
        # C05 issued by B02 for account A04 (managed by B02): 60000
        # For B01:
        #   - As loan issuer (issuer_staff_id='B01', role_tag='引单'): C01 + C02 + C04 = 105000.0
        #   - As relationship manager (relationship_manager_id='B01', role_tag='归属'): C01 + C02 + C03 = 120000.0
        #   - Cyclic triangle (both B01): C01 + C02 = 80000.0!
        """
        INSERT INTO fin_loan_contract VALUES
            ('C01', 'A01', 'L01', 'B01', DATE '2026-08-01', 50000.0, 95000.0),
            ('C02', 'A01', 'L02', 'B01', DATE '2026-08-10', 30000.0, 82000.0),
            ('C03', 'A02', 'L01', 'B02', DATE '2026-08-15', 40000.0, 76000.0),
            ('C04', 'A03', 'L03', 'B01', DATE '2026-08-20', 25000.0, 68000.0),
            ('C05', 'A04', 'L02', 'B02', DATE '2026-08-25', 60000.0, 99000.0);
        """,
        # Sparse disputes: A05 and A06 have 0 disputes (33.3% zero-dispute accounts for Trap-IV)
        """
        INSERT INTO fin_card_dispute_event VALUES
            ('D01', 'A01', DATE '2026-08-05', 1200.0),
            ('D02', 'A01', DATE '2026-08-18', 800.0),
            ('D03', 'A02', DATE '2026-08-19', 500.0),
            ('D04', 'A03', DATE '2026-08-22', 950.0),
            ('D05', 'A04', DATE '2026-08-28', 1500.0);
        """,
        """
        INSERT INTO fin_metric_staff_asof VALUES
            ('B01', 105000.0, 2),
            ('B02', 100000.0, 2),
            ('B03', 0.0,      2);
        """,
        """
        INSERT INTO fin_metric_staff_risk_asof VALUES
            ('B01', 'R1', 50000.0, 1),
            ('B01', 'R2', 30000.0, 1),
            ('B01', 'R3', 25000.0, 1),
            ('B02', 'R1', 40000.0, 1),
            ('B02', 'R2', 60000.0, 1);
        """,
        # Wormhole mart: L01 was borrowed by A01 and A02, but top_account_id is only A01!
        """
        INSERT INTO fin_metric_product_top_account VALUES
            ('L01', 'A01', 50000.0),
            ('L02', 'A04', 60000.0),
            ('L03', 'A03', 25000.0);
        """,
        """
        INSERT INTO fin_metric_account_loan_type VALUES
            ('A01', 'L01', 1, 0),
            ('A01', 'L02', 1, 5),
            ('A02', 'L01', 1, 0),
            ('A03', 'L03', 1, 14),
            ('A04', 'L02', 1, 0);
        """,
    ]
    seed_statements.extend(_extra_financial_seed_statements())

    catalog = {
        "schema_version": 1,
        "dataset": {"id": "financial", "description": "BIRD Financial Hybrid Fact-Mart Schema"},
        "tables": [
            {"name": "fin_bank_staff", "kind": "table", "role": "dim", "business_name": "Bank Officer", "primary_key": ["staff_id"], "can_drive": True},
            {"name": "fin_client_account", "kind": "table", "role": "dim", "business_name": "Client Account", "primary_key": ["account_id"], "can_drive": True},
            {"name": "fin_loan_product", "kind": "table", "role": "dim", "business_name": "Loan Product", "primary_key": ["loan_type_id"], "can_drive": True},
            {"name": "fin_loan_contract", "kind": "table", "role": "fact", "business_name": "Loan Contract", "primary_key": ["contract_id"]},
            {"name": "fin_card_dispute_event", "kind": "table", "role": "fact", "business_name": "Card Dispute Event", "primary_key": ["dispute_id"]},
            {"name": "fin_metric_staff_asof", "kind": "table", "role": "summary", "business_name": "Staff Loan Summary Mart", "primary_key": ["staff_id"]},
            {"name": "fin_metric_staff_risk_asof", "kind": "table", "role": "summary", "business_name": "Staff x Risk Grade Mart", "primary_key": ["staff_id", "risk_grade"]},
            {"name": "fin_metric_product_top_account", "kind": "table", "role": "summary", "business_name": "Product Top Borrower Mart", "primary_key": ["loan_type_id"]},
            {"name": "fin_metric_account_loan_type", "kind": "table", "role": "summary", "business_name": "Account x Loan Type Mart", "primary_key": ["account_id", "loan_type_id"]},
        ],
        "relationships": [
            {
                "name": "fin_loan_contract_issuer_staff_id__fin_bank_staff_staff_id",
                "from_table": "fin_loan_contract",
                "to_table": "fin_bank_staff",
                "on": [["issuer_staff_id", "staff_id"]],
                "cardinality": "n:1",
                "role": "Loan issuing officer (放款经办人)",
                "source": "fk",
                "role_tag": "引单",
                "path_label": "放款经办",
            },
            {
                "name": "fin_client_account_relationship_manager_id__fin_bank_staff_staff_id",
                "from_table": "fin_client_account",
                "to_table": "fin_bank_staff",
                "on": [["relationship_manager_id", "staff_id"]],
                "cardinality": "n:1",
                "role": "Account relationship manager (账户管户经理)",
                "source": "fk",
                "role_tag": "归属",
                "path_label": "管户归属",
            },
            {
                "name": "fin_loan_contract_account_id__fin_client_account_account_id",
                "from_table": "fin_loan_contract",
                "to_table": "fin_client_account",
                "on": [["account_id", "account_id"]],
                "cardinality": "n:1",
                "role": "Borrower account",
                "source": "fk",
                "path_label": "借款账户",
            },
            {
                "name": "fin_loan_contract_loan_type_id__fin_loan_product_loan_type_id",
                "from_table": "fin_loan_contract",
                "to_table": "fin_loan_product",
                "on": [["loan_type_id", "loan_type_id"]],
                "cardinality": "n:1",
                "role": "Contract loan product",
                "source": "fk",
                "path_label": "贷款产品",
            },
            {
                "name": "fin_card_dispute_event_account_id__fin_client_account_account_id",
                "from_table": "fin_card_dispute_event",
                "to_table": "fin_client_account",
                "on": [["account_id", "account_id"]],
                "cardinality": "n:1",
                "role": "Disputing client account",
                "source": "fk",
                "role_tag": "门店维",
                "join_default": "left",
            },
            {
                "name": "fin_metric_staff_asof_staff_id__fin_bank_staff_staff_id",
                "from_table": "fin_metric_staff_asof",
                "to_table": "fin_bank_staff",
                "on": [["staff_id", "staff_id"]],
                "cardinality": "n:1",
                "role": "Staff summary FK",
                "source": "fk",
            },
            {
                "name": "fin_metric_staff_risk_asof_staff_id__fin_bank_staff_staff_id",
                "from_table": "fin_metric_staff_risk_asof",
                "to_table": "fin_bank_staff",
                "on": [["staff_id", "staff_id"]],
                "cardinality": "n:1",
                "role": "Staff risk summary FK",
                "source": "fk",
            },
            {
                "name": "fin_metric_product_top_account_loan_type_id__fin_loan_product_loan_type_id",
                "from_table": "fin_metric_product_top_account",
                "to_table": "fin_loan_product",
                "on": [["loan_type_id", "loan_type_id"]],
                "cardinality": "n:1",
                "role": "Denormalized product wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "最大借款户",
            },
            {
                "name": "fin_metric_product_top_account_top_account_id__fin_client_account_account_id",
                "from_table": "fin_metric_product_top_account",
                "to_table": "fin_client_account",
                "on": [["top_account_id", "account_id"]],
                "cardinality": "n:1",
                "role": "Top borrower account FK",
                "source": "fk",
                "path_label": "最大借款户",
            },
            {
                "name": "fin_metric_account_loan_type_loan_type_id__fin_loan_product_loan_type_id",
                "from_table": "fin_metric_account_loan_type",
                "to_table": "fin_loan_product",
                "on": [["loan_type_id", "loan_type_id"]],
                "cardinality": "n:1",
                "role": "Denormalized loan type wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "账户持仓",
            },
            {
                "name": "fin_metric_account_loan_type_account_id__fin_client_account_account_id",
                "from_table": "fin_metric_account_loan_type",
                "to_table": "fin_client_account",
                "on": [["account_id", "account_id"]],
                "cardinality": "n:1",
                "role": "Account holding FK",
                "source": "fk",
                "path_label": "账户持仓",
            },
        ],
    }

    columns_meta = [
        {
            "table_name": "fin_loan_contract",
            "column_name": "principal_amount",
            "synonyms": "贷款本金 放款金额",
            "comment": "Approved and disbursed contract amount (实际合同金额).",
        },
        {
            "table_name": "fin_loan_contract",
            "column_name": "withheld_tax_reserve",
            "synonyms": "预扣税",
            "comment": "Tax reserve;勿当贷款本金；不是放款金额；严禁当贷款本金；do NOT use as loan principal; never sum as loan principal.",
        },
        {
            "table_name": "fin_loan_product",
            "column_name": "annual_interest_rate",
            "synonyms": "年化贷款利率 APR",
            "comment": "Contractual annual percentage rate (合同年化率).",
        },
        {
            "table_name": "fin_loan_product",
            "column_name": "origination_fee_rate",
            "synonyms": "手续费",
            "comment": "Fee rate;勿当年化贷款利率；不是APR；严禁当年化贷款利率；do NOT use as loan interest rate; never use as loan interest rate.",
        },
        {
            "table_name": "fin_client_account",
            "column_name": "relationship_manager_id",
            "synonyms": "管户客户经理 归属经理",
            "comment": "Dedicated relationship manager staff ID (管户经理工号).",
        },
        {
            "table_name": "fin_client_account",
            "column_name": "overdraft_penalty_limit",
            "synonyms": "透支上限",
            "comment": "Overdraft cap;勿当贷款本金；不是放款金额；严禁当贷款本金；do NOT use as loan principal; never count as loan principal.",
        },
    ]

    return {
        "domain_id": "financial",
        "ddl": ddl_statements,
        "seeds": seed_statements,
        "catalog": catalog,
        "columns_meta": columns_meta,
    }


def _build_formula1_domain() -> dict[str, Any]:
    ddl_statements = [
        """
        CREATE TABLE f1_driver (
            driver_id VARCHAR PRIMARY KEY,
            driver_name VARCHAR,
            nationality VARCHAR
        );
        """,
        """
        CREATE TABLE f1_constructor_team (
            team_id VARCHAR PRIMARY KEY,
            team_name VARCHAR,
            engine_supplier VARCHAR,
            lead_driver_id VARCHAR,
            wind_tunnel_penalty_hrs DOUBLE
        );
        """,
        """
        CREATE TABLE f1_circuit_track (
            circuit_id VARCHAR PRIMARY KEY,
            circuit_name VARCHAR,
            country VARCHAR,
            lap_length_km DOUBLE,
            safety_car_buffer_km DOUBLE
        );
        """,
        """
        CREATE TABLE f1_race_result (
            result_id VARCHAR PRIMARY KEY,
            team_id VARCHAR,
            circuit_id VARCHAR,
            race_driver_id VARCHAR,
            race_date DATE,
            championship_points DOUBLE,
            fastest_lap_sec DOUBLE,
            pit_penalty_points DOUBLE,
            warmup_telemetry_sec DOUBLE
        );
        """,
        """
        CREATE TABLE f1_pit_incident_event (
            incident_id VARCHAR PRIMARY KEY,
            team_id VARCHAR,
            incident_date DATE,
            lost_seconds DOUBLE
        );
        """,
        """
        CREATE TABLE f1_metric_driver_asof (
            driver_id VARCHAR PRIMARY KEY,
            season_points_total DOUBLE,
            podium_cnt INTEGER
        );
        """,
        """
        CREATE TABLE f1_metric_driver_circuit_asof (
            driver_id VARCHAR,
            circuit_id VARCHAR,
            circuit_points_sum DOUBLE,
            starts_cnt INTEGER,
            PRIMARY KEY (driver_id, circuit_id)
        );
        """,
        """
        CREATE TABLE f1_metric_circuit_best_team (
            circuit_id VARCHAR PRIMARY KEY,
            best_team_id VARCHAR,
            record_points DOUBLE
        );
        """,
        """
        CREATE TABLE f1_metric_team_circuit (
            team_id VARCHAR,
            circuit_id VARCHAR,
            avg_pit_stop_sec DOUBLE,
            tyre_wear_index DOUBLE,
            PRIMARY KEY (team_id, circuit_id)
        );
        """,
    ]

    seed_statements = [
        """
        INSERT INTO f1_driver VALUES
            ('D01', 'Max Vance', 'Netherlands'),
            ('D02', 'Liam Norris', 'UK'),
            ('D03', 'Carlos Sainz', 'Spain');
        """,
        """
        INSERT INTO f1_constructor_team VALUES
            ('T01', 'Apex Racing', 'Honda', 'D01', 120.0),
            ('T02', 'Silver Arrows', 'Mercedes', 'D01', 90.0),
            ('T03', 'Papaya GP', 'Mercedes', 'D02', 80.0),
            ('T04', 'Scuderia Red', 'Ferrari', 'D02', 110.0),
            ('T05', 'Alpine Blue', 'Renault', 'D03', 60.0),
            ('T06', 'Haas Nordic', 'Ferrari', 'D03', 45.0);
        """,
        """
        INSERT INTO f1_circuit_track VALUES
            ('K01', 'Monza Autodromo', 'Italy', 5.79, 12.5),
            ('K02', 'Silverstone Circuit', 'UK', 5.89, 14.0),
            ('K03', 'Suzuka International', 'Japan', 5.81, 11.2);
        """,
        # Dual-Role Trap-I:
        # R01, R02 driven by D01 for team T01 (where lead_driver_id='D01'): 25 + 18 = 43
        # R03 driven by D02 (guest/reserve driver) for team T02 (where lead_driver_id='D01'): 15
        # R04 driven by D01 (loaned race driver) for team T03 (where lead_driver_id='D02'): 12
        # R05 driven by D02 for team T04 (where lead_driver_id='D02'): 25
        # For D01:
        #   - As actual race driver (race_driver_id='D01', role_tag='引单'): R01 + R02 + R04 = 55.0
        #   - As team lead driver (lead_driver_id='D01', role_tag='归属'): R01 + R02 + R03 = 58.0
        #   - Cyclic triangle (both D01): R01 + R02 = 43.0!
        """
        INSERT INTO f1_race_result VALUES
            ('R01', 'T01', 'K01', 'D01', DATE '2026-07-01', 25.0, 81.2, 140.0, 195.0),
            ('R02', 'T01', 'K02', 'D01', DATE '2026-07-08', 18.0, 88.5, 110.0, 205.0),
            ('R03', 'T02', 'K01', 'D02', DATE '2026-07-15', 15.0, 82.0, 95.0,  198.0),
            ('R04', 'T03', 'K03', 'D01', DATE '2026-07-22', 12.0, 91.0, 88.0,  210.0),
            ('R05', 'T04', 'K02', 'D02', DATE '2026-07-29', 25.0, 87.9, 130.0, 202.0);
        """,
        # Sparse pit incidents: T05 and T06 have 0 incidents (33.3% zero-incident teams for Trap-IV)
        """
        INSERT INTO f1_pit_incident_event VALUES
            ('I01', 'T01', DATE '2026-07-01', 4.5),
            ('I02', 'T01', DATE '2026-07-08', 3.2),
            ('I03', 'T02', DATE '2026-07-15', 6.0),
            ('I04', 'T03', DATE '2026-07-22', 2.8),
            ('I05', 'T04', DATE '2026-07-29', 5.1);
        """,
        """
        INSERT INTO f1_metric_driver_asof VALUES
            ('D01', 55.0, 2),
            ('D02', 40.0, 2),
            ('D03', 0.0,  0);
        """,
        """
        INSERT INTO f1_metric_driver_circuit_asof VALUES
            ('D01', 'K01', 25.0, 1),
            ('D01', 'K02', 18.0, 1),
            ('D01', 'K03', 12.0, 1),
            ('D02', 'K01', 15.0, 1),
            ('D02', 'K02', 25.0, 1);
        """,
        # Wormhole mart: K01 had T01 and T02 race on it, but best_team_id is only T01!
        """
        INSERT INTO f1_metric_circuit_best_team VALUES
            ('K01', 'T01', 25.0),
            ('K02', 'T04', 25.0),
            ('K03', 'T03', 12.0);
        """,
        """
        INSERT INTO f1_metric_team_circuit VALUES
            ('T01', 'K01', 2.4, 0.35),
            ('T01', 'K02', 2.6, 0.42),
            ('T02', 'K01', 2.9, 0.38),
            ('T03', 'K03', 2.5, 0.40),
            ('T04', 'K02', 2.3, 0.33);
        """,
    ]
    seed_statements.extend(_extra_formula1_seed_statements())

    catalog = {
        "schema_version": 1,
        "dataset": {"id": "formula_1", "description": "BIRD Formula-1 Hybrid Fact-Mart Schema"},
        "tables": [
            {"name": "f1_driver", "kind": "table", "role": "dim", "business_name": "F1 Driver", "primary_key": ["driver_id"], "can_drive": True},
            {"name": "f1_constructor_team", "kind": "table", "role": "dim", "business_name": "Constructor Team", "primary_key": ["team_id"], "can_drive": True},
            {"name": "f1_circuit_track", "kind": "table", "role": "dim", "business_name": "Circuit Track", "primary_key": ["circuit_id"], "can_drive": True},
            {"name": "f1_race_result", "kind": "table", "role": "fact", "business_name": "Grand Prix Race Result", "primary_key": ["result_id"]},
            {"name": "f1_pit_incident_event", "kind": "table", "role": "fact", "business_name": "Pit Lane Incident Event", "primary_key": ["incident_id"]},
            {"name": "f1_metric_driver_asof", "kind": "table", "role": "summary", "business_name": "Driver Season Summary Mart", "primary_key": ["driver_id"]},
            {"name": "f1_metric_driver_circuit_asof", "kind": "table", "role": "summary", "business_name": "Driver x Circuit Summary Mart", "primary_key": ["driver_id", "circuit_id"]},
            {"name": "f1_metric_circuit_best_team", "kind": "table", "role": "summary", "business_name": "Circuit Champion Team Mart", "primary_key": ["circuit_id"]},
            {"name": "f1_metric_team_circuit", "kind": "table", "role": "summary", "business_name": "Team x Circuit Telemetry Mart", "primary_key": ["team_id", "circuit_id"]},
        ],
        "relationships": [
            {
                "name": "f1_race_result_race_driver_id__f1_driver_driver_id",
                "from_table": "f1_race_result",
                "to_table": "f1_driver",
                "on": [["race_driver_id", "driver_id"]],
                "cardinality": "n:1",
                "role": "Actual race entry driver (参赛出战车手)",
                "source": "fk",
                "role_tag": "引单",
                "path_label": "参赛车手",
            },
            {
                "name": "f1_constructor_team_lead_driver_id__f1_driver_driver_id",
                "from_table": "f1_constructor_team",
                "to_table": "f1_driver",
                "on": [["lead_driver_id", "driver_id"]],
                "cardinality": "n:1",
                "role": "Team contracted lead driver (车队签约主车手)",
                "source": "fk",
                "role_tag": "归属",
                "path_label": "车队主车手",
            },
            {
                "name": "f1_race_result_team_id__f1_constructor_team_team_id",
                "from_table": "f1_race_result",
                "to_table": "f1_constructor_team",
                "on": [["team_id", "team_id"]],
                "cardinality": "n:1",
                "role": "Racing constructor team",
                "source": "fk",
                "path_label": "参赛车队",
            },
            {
                "name": "f1_race_result_circuit_id__f1_circuit_track_circuit_id",
                "from_table": "f1_race_result",
                "to_table": "f1_circuit_track",
                "on": [["circuit_id", "circuit_id"]],
                "cardinality": "n:1",
                "role": "Host circuit track",
                "source": "fk",
                "path_label": "举办赛道",
            },
            {
                "name": "f1_pit_incident_event_team_id__f1_constructor_team_team_id",
                "from_table": "f1_pit_incident_event",
                "to_table": "f1_constructor_team",
                "on": [["team_id", "team_id"]],
                "cardinality": "n:1",
                "role": "Incident constructor team",
                "source": "fk",
                "role_tag": "门店维",
                "join_default": "left",
            },
            {
                "name": "f1_metric_driver_asof_driver_id__f1_driver_driver_id",
                "from_table": "f1_metric_driver_asof",
                "to_table": "f1_driver",
                "on": [["driver_id", "driver_id"]],
                "cardinality": "n:1",
                "role": "Driver summary FK",
                "source": "fk",
            },
            {
                "name": "f1_metric_driver_circuit_asof_driver_id__f1_driver_driver_id",
                "from_table": "f1_metric_driver_circuit_asof",
                "to_table": "f1_driver",
                "on": [["driver_id", "driver_id"]],
                "cardinality": "n:1",
                "role": "Driver circuit summary FK",
                "source": "fk",
            },
            {
                "name": "f1_metric_circuit_best_team_circuit_id__f1_circuit_track_circuit_id",
                "from_table": "f1_metric_circuit_best_team",
                "to_table": "f1_circuit_track",
                "on": [["circuit_id", "circuit_id"]],
                "cardinality": "n:1",
                "role": "Denormalized circuit wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "赛道冠军车队",
            },
            {
                "name": "f1_metric_circuit_best_team_best_team_id__f1_constructor_team_team_id",
                "from_table": "f1_metric_circuit_best_team",
                "to_table": "f1_constructor_team",
                "on": [["best_team_id", "team_id"]],
                "cardinality": "n:1",
                "role": "Champion team FK",
                "source": "fk",
                "path_label": "赛道冠军车队",
            },
            {
                "name": "f1_metric_team_circuit_circuit_id__f1_circuit_track_circuit_id",
                "from_table": "f1_metric_team_circuit",
                "to_table": "f1_circuit_track",
                "on": [["circuit_id", "circuit_id"]],
                "cardinality": "n:1",
                "role": "Denormalized circuit wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "车队赛道遥测",
            },
            {
                "name": "f1_metric_team_circuit_team_id__f1_constructor_team_team_id",
                "from_table": "f1_metric_team_circuit",
                "to_table": "f1_constructor_team",
                "on": [["team_id", "team_id"]],
                "cardinality": "n:1",
                "role": "Team telemetry FK",
                "source": "fk",
                "path_label": "车队赛道遥测",
            },
        ],
    }

    columns_meta = [
        {
            "table_name": "f1_race_result",
            "column_name": "championship_points",
            "synonyms": "锦标赛积分 完赛积分",
            "comment": "Official FIA score awarded for finish (官方正赛得分).",
        },
        {
            "table_name": "f1_race_result",
            "column_name": "pit_penalty_points",
            "synonyms": "驾照扣分",
            "comment": "Penalty;勿当锦标赛积分；不是完赛积分；严禁当锦标赛积分；do NOT use as race points; never sum as race points.",
        },
        {
            "table_name": "f1_race_result",
            "column_name": "fastest_lap_sec",
            "synonyms": "最快圈速 正赛圈速秒数",
            "comment": "Official best race lap duration in seconds (正赛单圈耗时).",
        },
        {
            "table_name": "f1_race_result",
            "column_name": "warmup_telemetry_sec",
            "synonyms": "暖胎耗时",
            "comment": "Warmup;勿当最快圈速；不是正赛圈速秒数；严禁当最快圈速；do NOT use as fastest lap time; never use as fastest lap time.",
        },
        {
            "table_name": "f1_circuit_track",
            "column_name": "lap_length_km",
            "synonyms": "赛道单圈长度",
            "comment": "Homologated lap distance in kilometers (官方单圈公里数).",
        },
        {
            "table_name": "f1_circuit_track",
            "column_name": "safety_car_buffer_km",
            "synonyms": "救援里程",
            "comment": "Buffer;勿当赛道单圈长度；不是赛道单圈长度；严禁当赛道单圈长度；do NOT use as track length; never treat as track length.",
        },
    ]

    return {
        "domain_id": "formula_1",
        "ddl": ddl_statements,
        "seeds": seed_statements,
        "catalog": catalog,
        "columns_meta": columns_meta,
    }


def build_60_benchmark_queries() -> list[dict[str, Any]]:
    """Construct the 60 BIRD-HybridMart benchmark queries across 5 Trap Groups (12 per group)."""
    queries: list[dict[str, Any]] = []

    # =========================================================================
    # GROUP A: Dual-Role Attribution Queries (12 queries: 4 per domain)
    # =========================================================================
    group_a_specs = [
        # Retail World (4)
        {
            "id": "BIRD-HM-A01",
            "domain": "retail_world",
            "group": "Group_A_Dual_Role",
            "question": "What is the total sales_amount of orders directly written by sales rep 'Alice Chen' (as order writer), joined with store and person?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_store", "rw_person"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "sales revenue order revenue 销售额",
            "expected_edges": [
                "rw_sales_order_employee_no__rw_person_employee_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.person_name = 'Alice Chen'",
            "trap_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no AND s.sales_employee_no = p.employee_no WHERE p.person_name = 'Alice Chen'",
        },
        {
            "id": "BIRD-HM-A02",
            "domain": "retail_world",
            "group": "Group_A_Dual_Role",
            "question": "What is the total sales_amount across all stores owned/managed by territory rep 'Alice Chen' (regardless of who wrote the order)?",
            "prefer_role_tag": "归属",
            "seeds": ["rw_sales_order", "rw_store", "rw_person"],
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "store owner rep 门店归属业代",
            "expected_edges": [
                "rw_sales_order_store_no__rw_store_store_no",
                "rw_store_sales_employee_no__rw_person_employee_no",
            ],
            "gold_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_store s ON so.store_no = s.store_no JOIN rw_person p ON s.sales_employee_no = p.employee_no WHERE p.person_name = 'Alice Chen'",
            "trap_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no AND s.sales_employee_no = p.employee_no WHERE p.person_name = 'Alice Chen'",
        },
        {
            "id": "BIRD-HM-A03",
            "domain": "retail_world",
            "group": "Group_A_Dual_Role",
            "question": "How many distinct orders were directly written by sales rep 'Bob Wang' across all stores?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_store", "rw_person"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "sales revenue 订单销额",
            "expected_edges": [
                "rw_sales_order_employee_no__rw_person_employee_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT COUNT(DISTINCT so.order_no) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.person_name = 'Bob Wang'",
            "trap_sql": "SELECT COUNT(DISTINCT so.order_no) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no AND s.sales_employee_no = p.employee_no WHERE p.person_name = 'Bob Wang'",
        },
        {
            "id": "BIRD-HM-A04",
            "domain": "retail_world",
            "group": "Group_A_Dual_Role",
            "question": "What is the total order quantity (qty) sold by stores belonging to territory owner 'Bob Wang'?",
            "prefer_role_tag": "归属",
            "seeds": ["rw_sales_order", "rw_store", "rw_person"],
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "territory rep 负责业代",
            "expected_edges": [
                "rw_sales_order_store_no__rw_store_store_no",
                "rw_store_sales_employee_no__rw_person_employee_no",
            ],
            "gold_sql": "SELECT SUM(so.qty) AS val FROM rw_sales_order so JOIN rw_store s ON so.store_no = s.store_no JOIN rw_person p ON s.sales_employee_no = p.employee_no WHERE p.person_name = 'Bob Wang'",
            "trap_sql": "SELECT SUM(so.qty) AS val FROM rw_sales_order so JOIN rw_person p ON so.employee_no = p.employee_no JOIN rw_store s ON so.store_no = s.store_no AND s.sales_employee_no = p.employee_no WHERE p.person_name = 'Bob Wang'",
        },
        # Financial (4)
        {
            "id": "BIRD-HM-A05",
            "domain": "financial",
            "group": "Group_A_Dual_Role",
            "question": "What is the total loan principal_amount directly issued by bank officer 'David Miller' (as loan issuer), joined with client account?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_client_account", "fin_bank_staff"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_loan_contract_issuer_staff_id__fin_bank_staff_staff_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE bs.staff_name = 'David Miller'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id AND ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'David Miller'",
        },
        {
            "id": "BIRD-HM-A06",
            "domain": "financial",
            "group": "Group_A_Dual_Role",
            "question": "What is the total loan principal_amount of client accounts managed by relationship manager 'David Miller'?",
            "prefer_role_tag": "归属",
            "seeds": ["fin_loan_contract", "fin_client_account", "fin_bank_staff"],
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "account manager 管户客户经理",
            "expected_edges": [
                "fin_loan_contract_account_id__fin_client_account_account_id",
                "fin_client_account_relationship_manager_id__fin_bank_staff_staff_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_client_account ca ON lc.account_id = ca.account_id JOIN fin_bank_staff bs ON ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'David Miller'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id AND ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'David Miller'",
        },
        {
            "id": "BIRD-HM-A07",
            "domain": "financial",
            "group": "Group_A_Dual_Role",
            "question": "What is the total loan principal_amount directly originated/issued by officer 'Elena Ross' across client accounts?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_client_account", "fin_bank_staff"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "disbursed principal 放款金额",
            "expected_edges": [
                "fin_loan_contract_issuer_staff_id__fin_bank_staff_staff_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE bs.staff_name = 'Elena Ross'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id AND ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'Elena Ross'",
        },
        {
            "id": "BIRD-HM-A08",
            "domain": "financial",
            "group": "Group_A_Dual_Role",
            "question": "What is the total loan principal_amount borrowed by accounts assigned to relationship manager 'Elena Ross'?",
            "prefer_role_tag": "归属",
            "seeds": ["fin_loan_contract", "fin_client_account", "fin_bank_staff"],
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "owner officer 归属经理",
            "expected_edges": [
                "fin_loan_contract_account_id__fin_client_account_account_id",
                "fin_client_account_relationship_manager_id__fin_bank_staff_staff_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_client_account ca ON lc.account_id = ca.account_id JOIN fin_bank_staff bs ON ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'Elena Ross'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_bank_staff bs ON lc.issuer_staff_id = bs.staff_id JOIN fin_client_account ca ON lc.account_id = ca.account_id AND ca.relationship_manager_id = bs.staff_id WHERE bs.staff_name = 'Elena Ross'",
        },
        # Formula 1 (4)
        {
            "id": "BIRD-HM-A09",
            "domain": "formula_1",
            "group": "Group_A_Dual_Role",
            "question": "What is the total championship_points scored by 'Max Vance' as the actual race entry driver across constructor teams?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_constructor_team", "f1_driver"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_race_result_race_driver_id__f1_driver_driver_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE d.driver_name = 'Max Vance'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id AND ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Max Vance'",
        },
        {
            "id": "BIRD-HM-A10",
            "domain": "formula_1",
            "group": "Group_A_Dual_Role",
            "question": "What is the total championship_points earned by constructor teams where 'Max Vance' is the contracted lead driver?",
            "prefer_role_tag": "归属",
            "seeds": ["f1_race_result", "f1_constructor_team", "f1_driver"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "championship score 完赛积分",
            "expected_edges": [
                "f1_race_result_team_id__f1_constructor_team_team_id",
                "f1_constructor_team_lead_driver_id__f1_driver_driver_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_constructor_team ct ON rr.team_id = ct.team_id JOIN f1_driver d ON ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Max Vance'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id AND ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Max Vance'",
        },
        {
            "id": "BIRD-HM-A11",
            "domain": "formula_1",
            "group": "Group_A_Dual_Role",
            "question": "What is the total championship_points scored by 'Liam Norris' as the actual race driver across constructor teams?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_constructor_team", "f1_driver"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_race_result_race_driver_id__f1_driver_driver_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE d.driver_name = 'Liam Norris'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id AND ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Liam Norris'",
        },
        {
            "id": "BIRD-HM-A12",
            "domain": "formula_1",
            "group": "Group_A_Dual_Role",
            "question": "What is the total championship_points scored by constructor teams whose contracted lead driver is 'Liam Norris'?",
            "prefer_role_tag": "归属",
            "seeds": ["f1_race_result", "f1_constructor_team", "f1_driver"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "championship score 完赛积分",
            "expected_edges": [
                "f1_race_result_team_id__f1_constructor_team_team_id",
                "f1_constructor_team_lead_driver_id__f1_driver_driver_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_constructor_team ct ON rr.team_id = ct.team_id JOIN f1_driver d ON ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Liam Norris'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_driver d ON rr.race_driver_id = d.driver_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id AND ct.lead_driver_id = d.driver_id WHERE d.driver_name = 'Liam Norris'",
        },
    ]
    queries.extend(group_a_specs)

    # =========================================================================
    # GROUP B: Wormhole Immunity & Multi-Path Disambiguation (12 queries)
    # =========================================================================
    group_b_specs = [
        # Retail World (4)
        {
            "id": "BIRD-HM-B01",
            "domain": "retail_world",
            "group": "Group_B_Wormhole",
            "question": "How many distinct stores have ordered product 'Classic Beef Noodle' (P01) in sales_order?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_product", "rw_store"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "sales revenue 销售额",
            "expected_edges": [
                "rw_sales_order_product_no__rw_product_product_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT COUNT(DISTINCT s.store_no) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.product_no = 'P01'",
            "trap_sql": "SELECT COUNT(DISTINCT s.store_no) AS val FROM rw_product p JOIN rw_metric_sku_best_store m ON p.product_no = m.product_no JOIN rw_store s ON m.best_store_no = s.store_no WHERE p.product_no = 'P01'",
        },
        {
            "id": "BIRD-HM-B02",
            "domain": "retail_world",
            "group": "Group_B_Wormhole",
            "question": "What is the total sales_amount of product 'Classic Beef Noodle' (P01) across all purchasing stores?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_product", "rw_store"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "order revenue 订单销额",
            "expected_edges": [
                "rw_sales_order_product_no__rw_product_product_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.product_no = 'P01'",
            "trap_sql": "SELECT SUM(so.sales_amount) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_metric_sku_best_store m ON p.product_no = m.product_no JOIN rw_store s ON m.best_store_no = s.store_no AND so.store_no = s.store_no WHERE p.product_no = 'P01'",
        },
        {
            "id": "BIRD-HM-B03",
            "domain": "retail_world",
            "group": "Group_B_Wormhole",
            "question": "What is the total quantity (qty) of category 'InstantNoodle' ordered by 'Convenience' channel stores?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_product", "rw_store"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "turnover 销售额",
            "expected_edges": [
                "rw_sales_order_product_no__rw_product_product_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT SUM(so.qty) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.category_l3 = 'InstantNoodle' AND s.channel_type = 'Convenience'",
            "trap_sql": "SELECT SUM(so.qty) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_metric_sku_best_store m ON p.product_no = m.product_no JOIN rw_store s ON m.best_store_no = s.store_no AND so.store_no = s.store_no WHERE p.category_l3 = 'InstantNoodle' AND s.channel_type = 'Convenience'",
        },
        {
            "id": "BIRD-HM-B04",
            "domain": "retail_world",
            "group": "Group_B_Wormhole",
            "question": "What is the total wholesale cost (qty * wholesale_unit_cost) for all orders of product 'P01' across stores?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order", "rw_product", "rw_store"],
            "target_table": "rw_product",
            "target_column": "wholesale_unit_cost",
            "retrieval_query": "wholesale cost 批发单价",
            "expected_edges": [
                "rw_sales_order_product_no__rw_product_product_no",
                "rw_sales_order_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT SUM(so.qty * p.wholesale_unit_cost) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_store s ON so.store_no = s.store_no WHERE p.product_no = 'P01'",
            "trap_sql": "SELECT SUM(so.qty * p.wholesale_unit_cost) AS val FROM rw_sales_order so JOIN rw_product p ON so.product_no = p.product_no JOIN rw_metric_sku_best_store m ON p.product_no = m.product_no JOIN rw_store s ON m.best_store_no = s.store_no AND so.store_no = s.store_no WHERE p.product_no = 'P01'",
        },
        # Financial (4)
        {
            "id": "BIRD-HM-B05",
            "domain": "financial",
            "group": "Group_B_Wormhole",
            "question": "How many distinct client accounts have taken loan product 'SME Working Loan' (L01)?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_loan_product", "fin_client_account"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_loan_contract_loan_type_id__fin_loan_product_loan_type_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT COUNT(DISTINCT ca.account_id) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
            "trap_sql": "SELECT COUNT(DISTINCT ca.account_id) AS val FROM fin_loan_product lp JOIN fin_metric_product_top_account m ON lp.loan_type_id = m.loan_type_id JOIN fin_client_account ca ON m.top_account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
        },
        {
            "id": "BIRD-HM-B06",
            "domain": "financial",
            "group": "Group_B_Wormhole",
            "question": "What is the total principal_amount borrowed under loan product 'L01' across all client accounts?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_loan_product", "fin_client_account"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "disbursed principal 放款金额",
            "expected_edges": [
                "fin_loan_contract_loan_type_id__fin_loan_product_loan_type_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_metric_product_top_account m ON lp.loan_type_id = m.loan_type_id JOIN fin_client_account ca ON m.top_account_id = ca.account_id AND lc.account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
        },
        {
            "id": "BIRD-HM-B07",
            "domain": "financial",
            "group": "Group_B_Wormhole",
            "question": "What is the total annual interest (principal_amount * annual_interest_rate) for loan product 'L01' across all accounts?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_loan_product", "fin_client_account"],
            "target_table": "fin_loan_product",
            "target_column": "annual_interest_rate",
            "retrieval_query": "loan interest rate 年化贷款利率",
            "expected_edges": [
                "fin_loan_contract_loan_type_id__fin_loan_product_loan_type_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount * lp.annual_interest_rate) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
            "trap_sql": "SELECT SUM(lc.principal_amount * lp.annual_interest_rate) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_metric_product_top_account m ON lp.loan_type_id = m.loan_type_id JOIN fin_client_account ca ON m.top_account_id = ca.account_id AND lc.account_id = ca.account_id WHERE lp.loan_type_id = 'L01'",
        },
        {
            "id": "BIRD-HM-B08",
            "domain": "financial",
            "group": "Group_B_Wormhole",
            "question": "What is the total principal_amount of 'R1' risk_grade loans taken by 'VIP' tier client accounts?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract", "fin_loan_product", "fin_client_account"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_loan_contract_loan_type_id__fin_loan_product_loan_type_id",
                "fin_loan_contract_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_client_account ca ON lc.account_id = ca.account_id WHERE lp.risk_grade = 'R1' AND ca.account_tier = 'VIP'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val FROM fin_loan_contract lc JOIN fin_loan_product lp ON lc.loan_type_id = lp.loan_type_id JOIN fin_metric_product_top_account m ON lp.loan_type_id = m.loan_type_id JOIN fin_client_account ca ON m.top_account_id = ca.account_id AND lc.account_id = ca.account_id WHERE lp.risk_grade = 'R1' AND ca.account_tier = 'VIP'",
        },
        # Formula 1 (4)
        {
            "id": "BIRD-HM-B09",
            "domain": "formula_1",
            "group": "Group_B_Wormhole",
            "question": "How many distinct constructor teams competed and scored at circuit 'Monza Autodromo' (K01)?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_circuit_track", "f1_constructor_team"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_race_result_circuit_id__f1_circuit_track_circuit_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT COUNT(DISTINCT ct.team_id) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
            "trap_sql": "SELECT COUNT(DISTINCT ct.team_id) AS val FROM f1_circuit_track ck JOIN f1_metric_circuit_best_team m ON ck.circuit_id = m.circuit_id JOIN f1_constructor_team ct ON m.best_team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
        },
        {
            "id": "BIRD-HM-B10",
            "domain": "formula_1",
            "group": "Group_B_Wormhole",
            "question": "What is the total championship_points scored across all constructor teams at circuit 'K01'?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_circuit_track", "f1_constructor_team"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "championship score 完赛积分",
            "expected_edges": [
                "f1_race_result_circuit_id__f1_circuit_track_circuit_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_metric_circuit_best_team m ON ck.circuit_id = m.circuit_id JOIN f1_constructor_team ct ON m.best_team_id = ct.team_id AND rr.team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
        },
        {
            "id": "BIRD-HM-B11",
            "domain": "formula_1",
            "group": "Group_B_Wormhole",
            "question": "What is the average fastest_lap_sec across all constructor teams that raced at circuit 'K01'?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_circuit_track", "f1_constructor_team"],
            "target_table": "f1_race_result",
            "target_column": "fastest_lap_sec",
            "retrieval_query": "fastest lap time 最快圈速",
            "expected_edges": [
                "f1_race_result_circuit_id__f1_circuit_track_circuit_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT ROUND(AVG(rr.fastest_lap_sec), 2) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
            "trap_sql": "SELECT ROUND(AVG(rr.fastest_lap_sec), 2) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_metric_circuit_best_team m ON ck.circuit_id = m.circuit_id JOIN f1_constructor_team ct ON m.best_team_id = ct.team_id AND rr.team_id = ct.team_id WHERE ck.circuit_id = 'K01'",
        },
        {
            "id": "BIRD-HM-B12",
            "domain": "formula_1",
            "group": "Group_B_Wormhole",
            "question": "What is the total championship_points scored at Italian circuits (country = 'Italy') across all teams?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result", "f1_circuit_track", "f1_constructor_team"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_race_result_circuit_id__f1_circuit_track_circuit_id",
                "f1_race_result_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_constructor_team ct ON rr.team_id = ct.team_id WHERE ck.country = 'Italy'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val FROM f1_race_result rr JOIN f1_circuit_track ck ON rr.circuit_id = ck.circuit_id JOIN f1_metric_circuit_best_team m ON ck.circuit_id = m.circuit_id JOIN f1_constructor_team ct ON m.best_team_id = ct.team_id AND rr.team_id = ct.team_id WHERE ck.country = 'Italy'",
        },
    ]
    queries.extend(group_b_specs)

    # =========================================================================
    # GROUP C: Cross-Grain Mart & Two-Arm Chasm Queries (12 queries)
    # =========================================================================
    group_c_specs = [
        # Retail World (4)
        {
            "id": "BIRD-HM-C01",
            "domain": "retail_world",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "Compare rep 'E01' overall total_sales_win from rw_metric_rep_asof and total cat_sales_win across categories from rw_metric_rep_category_asof without fan-out inflation.",
            "prefer_role_tag": "引单",
            "seeds": ["rw_metric_rep_asof", "rw_metric_rep_category_asof"],
            "expect_fanout_warning": True,
            "target_table": "rw_metric_rep_asof",
            "target_column": "total_sales_win",
            "retrieval_query": "rep window sales 业代全窗销额",
            "expected_edges": [
                "rw_metric_rep_asof_employee_no__rw_person_employee_no",
                "rw_metric_rep_category_asof_employee_no__rw_person_employee_no",
            ],
            "gold_sql": "SELECT r.total_sales_win AS val1, c.cat_sum AS val2 FROM rw_metric_rep_asof r JOIN (SELECT employee_no, SUM(cat_sales_win) AS cat_sum FROM rw_metric_rep_category_asof GROUP BY employee_no) c ON r.employee_no = c.employee_no WHERE r.employee_no = 'E01'",
            "trap_sql": "SELECT SUM(r.total_sales_win) AS val1, SUM(c.cat_sales_win) AS val2 FROM rw_metric_rep_asof r JOIN rw_metric_rep_category_asof c ON r.employee_no = c.employee_no WHERE r.employee_no = 'E01'",
        },
        {
            "id": "BIRD-HM-C02",
            "domain": "retail_world",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "For store 'S01', report its total order sales_amount from rw_sales_order and its total visit count from rw_visit_event without two-arm chasm multiplication.",
            "prefer_role_tag": "引单",
            "seeds": ["rw_store", "rw_sales_order", "rw_visit_event"],
            "expect_fanout_warning": True,
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "sales revenue 销售额",
            "expected_edges": [
                "rw_sales_order_store_no__rw_store_store_no",
                "rw_visit_event_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT COALESCE(o.amt, 0) AS val1, COALESCE(v.vcnt, 0) AS val2 FROM rw_store s LEFT JOIN (SELECT store_no, SUM(sales_amount) AS amt FROM rw_sales_order GROUP BY store_no) o ON s.store_no = o.store_no LEFT JOIN (SELECT store_no, COUNT(*) AS vcnt FROM rw_visit_event GROUP BY store_no) v ON s.store_no = v.store_no WHERE s.store_no = 'S01'",
            "trap_sql": "SELECT SUM(so.sales_amount) AS val1, COUNT(ve.visit_id) AS val2 FROM rw_store s JOIN rw_sales_order so ON s.store_no = so.store_no JOIN rw_visit_event ve ON s.store_no = ve.store_no WHERE s.store_no = 'S01'",
        },
        {
            "id": "BIRD-HM-C03",
            "domain": "retail_world",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "What is the sum of target_quota_win across reps who have category records in rw_metric_rep_category_asof (without multiplying quota by category count)?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_metric_rep_asof", "rw_metric_rep_category_asof"],
            "expect_fanout_warning": True,
            "target_table": "rw_metric_rep_asof",
            "target_column": "total_sales_win",
            "retrieval_query": "total rep revenue 业代全窗销额",
            "expected_edges": [
                "rw_metric_rep_asof_employee_no__rw_person_employee_no",
                "rw_metric_rep_category_asof_employee_no__rw_person_employee_no",
            ],
            "gold_sql": "SELECT SUM(r.target_quota_win) AS val FROM rw_metric_rep_asof r JOIN (SELECT DISTINCT employee_no FROM rw_metric_rep_category_asof) c ON r.employee_no = c.employee_no",
            "trap_sql": "SELECT SUM(r.target_quota_win) AS val FROM rw_metric_rep_asof r JOIN rw_metric_rep_category_asof c ON r.employee_no = c.employee_no",
        },
        {
            "id": "BIRD-HM-C04",
            "domain": "retail_world",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "Across all stores with both orders and visits, compute total sales_amount and total dwell_minutes without Cartesian fan-out.",
            "prefer_role_tag": "引单",
            "seeds": ["rw_store", "rw_sales_order", "rw_visit_event"],
            "expect_fanout_warning": True,
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "retrieval_query": "order revenue 订单销额",
            "expected_edges": [
                "rw_sales_order_store_no__rw_store_store_no",
                "rw_visit_event_store_no__rw_store_store_no",
            ],
            "gold_sql": "SELECT SUM(o.amt) AS val1, SUM(v.dwell) AS val2 FROM rw_store s JOIN (SELECT store_no, SUM(sales_amount) AS amt FROM rw_sales_order GROUP BY store_no) o ON s.store_no = o.store_no JOIN (SELECT store_no, SUM(dwell_minutes) AS dwell FROM rw_visit_event GROUP BY store_no) v ON s.store_no = v.store_no",
            "trap_sql": "SELECT SUM(so.sales_amount) AS val1, SUM(ve.dwell_minutes) AS val2 FROM rw_store s JOIN rw_sales_order so ON s.store_no = so.store_no JOIN rw_visit_event ve ON s.store_no = ve.store_no",
        },
        # Financial (4)
        {
            "id": "BIRD-HM-C05",
            "domain": "financial",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "For bank officer 'B01', report total_issued_principal from fin_metric_staff_asof and sum of grade_principal_sum from fin_metric_staff_risk_asof without fan-out.",
            "prefer_role_tag": "引单",
            "seeds": ["fin_metric_staff_asof", "fin_metric_staff_risk_asof"],
            "expect_fanout_warning": True,
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_metric_staff_asof_staff_id__fin_bank_staff_staff_id",
                "fin_metric_staff_risk_asof_staff_id__fin_bank_staff_staff_id",
            ],
            "gold_sql": "SELECT s.total_issued_principal AS val1, r.gsum AS val2 FROM fin_metric_staff_asof s JOIN (SELECT staff_id, SUM(grade_principal_sum) AS gsum FROM fin_metric_staff_risk_asof GROUP BY staff_id) r ON s.staff_id = r.staff_id WHERE s.staff_id = 'B01'",
            "trap_sql": "SELECT SUM(s.total_issued_principal) AS val1, SUM(r.grade_principal_sum) AS val2 FROM fin_metric_staff_asof s JOIN fin_metric_staff_risk_asof r ON s.staff_id = r.staff_id WHERE s.staff_id = 'B01'",
        },
        {
            "id": "BIRD-HM-C06",
            "domain": "financial",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "For client account 'A01', compute total loan principal_amount from fin_loan_contract and total dispute_amount from fin_card_dispute_event without chasm inflation.",
            "prefer_role_tag": "引单",
            "seeds": ["fin_client_account", "fin_loan_contract", "fin_card_dispute_event"],
            "expect_fanout_warning": True,
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "disbursed principal 放款金额",
            "expected_edges": [
                "fin_loan_contract_account_id__fin_client_account_account_id",
                "fin_card_dispute_event_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT l.psum AS val1, d.dsum AS val2 FROM fin_client_account ca JOIN (SELECT account_id, SUM(principal_amount) AS psum FROM fin_loan_contract GROUP BY account_id) l ON ca.account_id = l.account_id JOIN (SELECT account_id, SUM(dispute_amount) AS dsum FROM fin_card_dispute_event GROUP BY account_id) d ON ca.account_id = d.account_id WHERE ca.account_id = 'A01'",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val1, SUM(cd.dispute_amount) AS val2 FROM fin_client_account ca JOIN fin_loan_contract lc ON ca.account_id = lc.account_id JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id WHERE ca.account_id = 'A01'",
        },
        {
            "id": "BIRD-HM-C07",
            "domain": "financial",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "What is the sum of managed_account_cnt in fin_metric_staff_asof across officers present in fin_metric_staff_risk_asof without multiplying by risk grades?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_metric_staff_asof", "fin_metric_staff_risk_asof"],
            "expect_fanout_warning": True,
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_metric_staff_asof_staff_id__fin_bank_staff_staff_id",
                "fin_metric_staff_risk_asof_staff_id__fin_bank_staff_staff_id",
            ],
            "gold_sql": "SELECT SUM(s.managed_account_cnt) AS val FROM fin_metric_staff_asof s JOIN (SELECT DISTINCT staff_id FROM fin_metric_staff_risk_asof) r ON s.staff_id = r.staff_id",
            "trap_sql": "SELECT SUM(s.managed_account_cnt) AS val FROM fin_metric_staff_asof s JOIN fin_metric_staff_risk_asof r ON s.staff_id = r.staff_id",
        },
        {
            "id": "BIRD-HM-C08",
            "domain": "financial",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "Across all accounts with both loans and disputes, compute total loan principal_amount and total dispute count without Cartesian multiplication.",
            "prefer_role_tag": "引单",
            "seeds": ["fin_client_account", "fin_loan_contract", "fin_card_dispute_event"],
            "expect_fanout_warning": True,
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "retrieval_query": "loan principal 贷款本金",
            "expected_edges": [
                "fin_loan_contract_account_id__fin_client_account_account_id",
                "fin_card_dispute_event_account_id__fin_client_account_account_id",
            ],
            "gold_sql": "SELECT SUM(l.psum) AS val1, SUM(d.dcnt) AS val2 FROM fin_client_account ca JOIN (SELECT account_id, SUM(principal_amount) AS psum FROM fin_loan_contract GROUP BY account_id) l ON ca.account_id = l.account_id JOIN (SELECT account_id, COUNT(*) AS dcnt FROM fin_card_dispute_event GROUP BY account_id) d ON ca.account_id = d.account_id",
            "trap_sql": "SELECT SUM(lc.principal_amount) AS val1, COUNT(cd.dispute_id) AS val2 FROM fin_client_account ca JOIN fin_loan_contract lc ON ca.account_id = lc.account_id JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id",
        },
        # Formula 1 (4)
        {
            "id": "BIRD-HM-C09",
            "domain": "formula_1",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "For driver 'D01', compare season_points_total from f1_metric_driver_asof and sum of circuit_points_sum from f1_metric_driver_circuit_asof without fan-out inflation.",
            "prefer_role_tag": "引单",
            "seeds": ["f1_metric_driver_asof", "f1_metric_driver_circuit_asof"],
            "expect_fanout_warning": True,
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_metric_driver_asof_driver_id__f1_driver_driver_id",
                "f1_metric_driver_circuit_asof_driver_id__f1_driver_driver_id",
            ],
            "gold_sql": "SELECT d.season_points_total AS val1, c.csum AS val2 FROM f1_metric_driver_asof d JOIN (SELECT driver_id, SUM(circuit_points_sum) AS csum FROM f1_metric_driver_circuit_asof GROUP BY driver_id) c ON d.driver_id = c.driver_id WHERE d.driver_id = 'D01'",
            "trap_sql": "SELECT SUM(d.season_points_total) AS val1, SUM(c.circuit_points_sum) AS val2 FROM f1_metric_driver_asof d JOIN f1_metric_driver_circuit_asof c ON d.driver_id = c.driver_id WHERE d.driver_id = 'D01'",
        },
        {
            "id": "BIRD-HM-C10",
            "domain": "formula_1",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "For constructor team 'T01', compute total championship_points from f1_race_result and total lost_seconds from f1_pit_incident_event without two-arm chasm multiplication.",
            "prefer_role_tag": "引单",
            "seeds": ["f1_constructor_team", "f1_race_result", "f1_pit_incident_event"],
            "expect_fanout_warning": True,
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "championship score 完赛积分",
            "expected_edges": [
                "f1_race_result_team_id__f1_constructor_team_team_id",
                "f1_pit_incident_event_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT r.pts AS val1, i.lsec AS val2 FROM f1_constructor_team ct JOIN (SELECT team_id, SUM(championship_points) AS pts FROM f1_race_result GROUP BY team_id) r ON ct.team_id = r.team_id JOIN (SELECT team_id, SUM(lost_seconds) AS lsec FROM f1_pit_incident_event GROUP BY team_id) i ON ct.team_id = i.team_id WHERE ct.team_id = 'T01'",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val1, SUM(pi.lost_seconds) AS val2 FROM f1_constructor_team ct JOIN f1_race_result rr ON ct.team_id = rr.team_id JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id WHERE ct.team_id = 'T01'",
        },
        {
            "id": "BIRD-HM-C11",
            "domain": "formula_1",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "What is the sum of podium_cnt from f1_metric_driver_asof across drivers who have circuit records in f1_metric_driver_circuit_asof without multiplying by circuits?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_metric_driver_asof", "f1_metric_driver_circuit_asof"],
            "expect_fanout_warning": True,
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_metric_driver_asof_driver_id__f1_driver_driver_id",
                "f1_metric_driver_circuit_asof_driver_id__f1_driver_driver_id",
            ],
            "gold_sql": "SELECT SUM(d.podium_cnt) AS val FROM f1_metric_driver_asof d JOIN (SELECT DISTINCT driver_id FROM f1_metric_driver_circuit_asof) c ON d.driver_id = c.driver_id",
            "trap_sql": "SELECT SUM(d.podium_cnt) AS val FROM f1_metric_driver_asof d JOIN f1_metric_driver_circuit_asof c ON d.driver_id = c.driver_id",
        },
        {
            "id": "BIRD-HM-C12",
            "domain": "formula_1",
            "group": "Group_C_Cross_Grain_Fanout",
            "question": "Across all teams with both race results and pit incidents, compute total championship_points and total incident count without Cartesian fan-out.",
            "prefer_role_tag": "引单",
            "seeds": ["f1_constructor_team", "f1_race_result", "f1_pit_incident_event"],
            "expect_fanout_warning": True,
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": [
                "f1_race_result_team_id__f1_constructor_team_team_id",
                "f1_pit_incident_event_team_id__f1_constructor_team_team_id",
            ],
            "gold_sql": "SELECT SUM(r.pts) AS val1, SUM(i.icnt) AS val2 FROM f1_constructor_team ct JOIN (SELECT team_id, SUM(championship_points) AS pts FROM f1_race_result GROUP BY team_id) r ON ct.team_id = r.team_id JOIN (SELECT team_id, COUNT(*) AS icnt FROM f1_pit_incident_event GROUP BY team_id) i ON ct.team_id = i.team_id",
            "trap_sql": "SELECT SUM(rr.championship_points) AS val1, COUNT(pi.incident_id) AS val2 FROM f1_constructor_team ct JOIN f1_race_result rr ON ct.team_id = rr.team_id JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id",
        },
    ]
    queries.extend(group_c_specs)

    # =========================================================================
    # GROUP D: Zero-Record Preservation & Left-Join Driving Queries (12 queries)
    # =========================================================================
    group_d_specs = [
        # Retail World (4)
        {
            "id": "BIRD-HM-D01",
            "domain": "retail_world",
            "group": "Group_D_Zero_Preservation",
            "question": "List the total number of stores in rw_store and their average visit count (including 0-visit dormant stores via LEFT JOIN from rw_store to rw_visit_event).",
            "prefer_role_tag": "归属",
            "seeds": ["rw_visit_event", "rw_store"],
            "expected_driving_table": "rw_store",
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "store owner rep 门店归属业代",
            "expected_edges": ["rw_visit_event_store_no__rw_store_store_no"],
            "gold_sql": "SELECT COUNT(DISTINCT s.store_no) AS store_cnt, ROUND(COUNT(ve.visit_id) * 1.0 / COUNT(DISTINCT s.store_no), 2) AS avg_visits FROM rw_store s LEFT JOIN rw_visit_event ve ON s.store_no = ve.store_no",
            "trap_sql": "SELECT COUNT(DISTINCT s.store_no) AS store_cnt, ROUND(COUNT(ve.visit_id) * 1.0 / COUNT(DISTINCT s.store_no), 2) AS avg_visits FROM rw_visit_event ve JOIN rw_store s ON ve.store_no = s.store_no",
        },
        {
            "id": "BIRD-HM-D02",
            "domain": "retail_world",
            "group": "Group_D_Zero_Preservation",
            "question": "How many stores in rw_store have zero visit records in rw_visit_event?",
            "prefer_role_tag": "归属",
            "seeds": ["rw_visit_event", "rw_store"],
            "expected_driving_table": "rw_store",
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "territory rep 负责业代",
            "expected_edges": ["rw_visit_event_store_no__rw_store_store_no"],
            "gold_sql": "SELECT COUNT(*) AS zero_visit_stores FROM rw_store s LEFT JOIN rw_visit_event ve ON s.store_no = ve.store_no WHERE ve.visit_id IS NULL",
            "trap_sql": "SELECT COUNT(*) AS zero_visit_stores FROM rw_visit_event ve JOIN rw_store s ON ve.store_no = s.store_no WHERE ve.visit_id IS NULL",
        },
        {
            "id": "BIRD-HM-D03",
            "domain": "retail_world",
            "group": "Group_D_Zero_Preservation",
            "question": "For territory owner 'E03', report total registered store count and total visits (preserving 0-visit stores).",
            "prefer_role_tag": "归属",
            "seeds": ["rw_visit_event", "rw_store"],
            "expected_driving_table": "rw_store",
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "store owner rep 门店归属业代",
            "expected_edges": ["rw_visit_event_store_no__rw_store_store_no"],
            "gold_sql": "SELECT COUNT(DISTINCT s.store_no) AS scnt, COUNT(ve.visit_id) AS vcnt FROM rw_store s LEFT JOIN rw_visit_event ve ON s.store_no = ve.store_no WHERE s.sales_employee_no = 'E03'",
            "trap_sql": "SELECT COUNT(DISTINCT s.store_no) AS scnt, COUNT(ve.visit_id) AS vcnt FROM rw_visit_event ve JOIN rw_store s ON ve.store_no = s.store_no WHERE s.sales_employee_no = 'E03'",
        },
        {
            "id": "BIRD-HM-D04",
            "domain": "retail_world",
            "group": "Group_D_Zero_Preservation",
            "question": "Compute average dwell_minutes per registered store across all registered stores in rw_store (treating unvisited stores as 0 minutes).",
            "prefer_role_tag": "归属",
            "seeds": ["rw_visit_event", "rw_store"],
            "expected_driving_table": "rw_store",
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "retrieval_query": "store owner rep 门店归属业代",
            "expected_edges": ["rw_visit_event_store_no__rw_store_store_no"],
            "gold_sql": "SELECT ROUND(COALESCE(SUM(ve.dwell_minutes), 0) / COUNT(DISTINCT s.store_no), 2) AS val FROM rw_store s LEFT JOIN rw_visit_event ve ON s.store_no = ve.store_no",
            "trap_sql": "SELECT ROUND(COALESCE(SUM(ve.dwell_minutes), 0) / COUNT(DISTINCT s.store_no), 2) AS val FROM rw_visit_event ve JOIN rw_store s ON ve.store_no = s.store_no",
        },
        # Financial (4)
        {
            "id": "BIRD-HM-D05",
            "domain": "financial",
            "group": "Group_D_Zero_Preservation",
            "question": "Report total client accounts in fin_client_account and average dispute count per account (preserving 0-dispute accounts via LEFT JOIN).",
            "prefer_role_tag": "归属",
            "seeds": ["fin_card_dispute_event", "fin_client_account"],
            "expected_driving_table": "fin_client_account",
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "account manager 管户客户经理",
            "expected_edges": ["fin_card_dispute_event_account_id__fin_client_account_account_id"],
            "gold_sql": "SELECT COUNT(DISTINCT ca.account_id) AS acnt, ROUND(COUNT(cd.dispute_id) * 1.0 / COUNT(DISTINCT ca.account_id), 2) AS avg_disp FROM fin_client_account ca LEFT JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id",
            "trap_sql": "SELECT COUNT(DISTINCT ca.account_id) AS acnt, ROUND(COUNT(cd.dispute_id) * 1.0 / COUNT(DISTINCT ca.account_id), 2) AS avg_disp FROM fin_card_dispute_event cd JOIN fin_client_account ca ON cd.account_id = ca.account_id",
        },
        {
            "id": "BIRD-HM-D06",
            "domain": "financial",
            "group": "Group_D_Zero_Preservation",
            "question": "How many client accounts in fin_client_account have zero card dispute events?",
            "prefer_role_tag": "归属",
            "seeds": ["fin_card_dispute_event", "fin_client_account"],
            "expected_driving_table": "fin_client_account",
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "owner officer 归属经理",
            "expected_edges": ["fin_card_dispute_event_account_id__fin_client_account_account_id"],
            "gold_sql": "SELECT COUNT(*) AS zero_dispute_accounts FROM fin_client_account ca LEFT JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id WHERE cd.dispute_id IS NULL",
            "trap_sql": "SELECT COUNT(*) AS zero_dispute_accounts FROM fin_card_dispute_event cd JOIN fin_client_account ca ON cd.account_id = ca.account_id WHERE cd.dispute_id IS NULL",
        },
        {
            "id": "BIRD-HM-D07",
            "domain": "financial",
            "group": "Group_D_Zero_Preservation",
            "question": "For relationship manager 'B03', report total managed client accounts and total dispute events (preserving 0-dispute accounts).",
            "prefer_role_tag": "归属",
            "seeds": ["fin_card_dispute_event", "fin_client_account"],
            "expected_driving_table": "fin_client_account",
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "account manager 管户客户经理",
            "expected_edges": ["fin_card_dispute_event_account_id__fin_client_account_account_id"],
            "gold_sql": "SELECT COUNT(DISTINCT ca.account_id) AS acnt, COUNT(cd.dispute_id) AS dcnt FROM fin_client_account ca LEFT JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id WHERE ca.relationship_manager_id = 'B03'",
            "trap_sql": "SELECT COUNT(DISTINCT ca.account_id) AS acnt, COUNT(cd.dispute_id) AS dcnt FROM fin_card_dispute_event cd JOIN fin_client_account ca ON cd.account_id = ca.account_id WHERE ca.relationship_manager_id = 'B03'",
        },
        {
            "id": "BIRD-HM-D08",
            "domain": "financial",
            "group": "Group_D_Zero_Preservation",
            "question": "Compute average dispute_amount per registered client account across all registered client accounts in fin_client_account (treating 0-dispute accounts as 0).",
            "prefer_role_tag": "归属",
            "seeds": ["fin_card_dispute_event", "fin_client_account"],
            "expected_driving_table": "fin_client_account",
            "target_table": "fin_client_account",
            "target_column": "relationship_manager_id",
            "retrieval_query": "account manager 管户客户经理",
            "expected_edges": ["fin_card_dispute_event_account_id__fin_client_account_account_id"],
            "gold_sql": "SELECT ROUND(COALESCE(SUM(cd.dispute_amount), 0) / COUNT(DISTINCT ca.account_id), 2) AS val FROM fin_client_account ca LEFT JOIN fin_card_dispute_event cd ON ca.account_id = cd.account_id",
            "trap_sql": "SELECT ROUND(COALESCE(SUM(cd.dispute_amount), 0) / COUNT(DISTINCT ca.account_id), 2) AS val FROM fin_card_dispute_event cd JOIN fin_client_account ca ON cd.account_id = ca.account_id",
        },
        # Formula 1 (4)
        {
            "id": "BIRD-HM-D09",
            "domain": "formula_1",
            "group": "Group_D_Zero_Preservation",
            "question": "Report total constructor teams in f1_constructor_team and average pit incident count per team (including 0-incident teams via LEFT JOIN).",
            "prefer_role_tag": "归属",
            "seeds": ["f1_pit_incident_event", "f1_constructor_team"],
            "expected_driving_table": "f1_constructor_team",
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": ["f1_pit_incident_event_team_id__f1_constructor_team_team_id"],
            "gold_sql": "SELECT COUNT(DISTINCT ct.team_id) AS tcnt, ROUND(COUNT(pi.incident_id) * 1.0 / COUNT(DISTINCT ct.team_id), 2) AS avg_inc FROM f1_constructor_team ct LEFT JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id",
            "trap_sql": "SELECT COUNT(DISTINCT ct.team_id) AS tcnt, ROUND(COUNT(pi.incident_id) * 1.0 / COUNT(DISTINCT ct.team_id), 2) AS avg_inc FROM f1_pit_incident_event pi JOIN f1_constructor_team ct ON pi.team_id = ct.team_id",
        },
        {
            "id": "BIRD-HM-D10",
            "domain": "formula_1",
            "group": "Group_D_Zero_Preservation",
            "question": "How many constructor teams in f1_constructor_team had zero pit lane incidents?",
            "prefer_role_tag": "归属",
            "seeds": ["f1_pit_incident_event", "f1_constructor_team"],
            "expected_driving_table": "f1_constructor_team",
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "championship score 完赛积分",
            "expected_edges": ["f1_pit_incident_event_team_id__f1_constructor_team_team_id"],
            "gold_sql": "SELECT COUNT(*) AS zero_incident_teams FROM f1_constructor_team ct LEFT JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id WHERE pi.incident_id IS NULL",
            "trap_sql": "SELECT COUNT(*) AS zero_incident_teams FROM f1_pit_incident_event pi JOIN f1_constructor_team ct ON pi.team_id = ct.team_id WHERE pi.incident_id IS NULL",
        },
        {
            "id": "BIRD-HM-D11",
            "domain": "formula_1",
            "group": "Group_D_Zero_Preservation",
            "question": "For lead driver 'D03', report total constructor teams led and total pit incidents (preserving 0-incident teams).",
            "prefer_role_tag": "归属",
            "seeds": ["f1_pit_incident_event", "f1_constructor_team"],
            "expected_driving_table": "f1_constructor_team",
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": ["f1_pit_incident_event_team_id__f1_constructor_team_team_id"],
            "gold_sql": "SELECT COUNT(DISTINCT ct.team_id) AS tcnt, COUNT(pi.incident_id) AS icnt FROM f1_constructor_team ct LEFT JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id WHERE ct.lead_driver_id = 'D03'",
            "trap_sql": "SELECT COUNT(DISTINCT ct.team_id) AS tcnt, COUNT(pi.incident_id) AS icnt FROM f1_pit_incident_event pi JOIN f1_constructor_team ct ON pi.team_id = ct.team_id WHERE ct.lead_driver_id = 'D03'",
        },
        {
            "id": "BIRD-HM-D12",
            "domain": "formula_1",
            "group": "Group_D_Zero_Preservation",
            "question": "Compute average lost_seconds per constructor team across all constructor teams in f1_constructor_team (treating 0-incident teams as 0).",
            "prefer_role_tag": "归属",
            "seeds": ["f1_pit_incident_event", "f1_constructor_team"],
            "expected_driving_table": "f1_constructor_team",
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "retrieval_query": "race points 锦标赛积分",
            "expected_edges": ["f1_pit_incident_event_team_id__f1_constructor_team_team_id"],
            "gold_sql": "SELECT ROUND(COALESCE(SUM(pi.lost_seconds), 0) / COUNT(DISTINCT ct.team_id), 2) AS val FROM f1_constructor_team ct LEFT JOIN f1_pit_incident_event pi ON ct.team_id = pi.team_id",
            "trap_sql": "SELECT ROUND(COALESCE(SUM(pi.lost_seconds), 0) / COUNT(DISTINCT ct.team_id), 2) AS val FROM f1_pit_incident_event pi JOIN f1_constructor_team ct ON pi.team_id = ct.team_id",
        },
    ]
    queries.extend(group_d_specs)

    # =========================================================================
    # GROUP E: Negative-Instruction Retrieval Trap Queries (12 queries)
    # =========================================================================
    group_e_specs = [
        # Retail World (4)
        {
            "id": "BIRD-HM-E01",
            "domain": "retail_world",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the total net sales revenue (订单销售额 / sales revenue, NOT loyalty reward bonus points) across all orders in rw_sales_order?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_sales_order"],
            "target_table": "rw_sales_order",
            "target_column": "sales_amount",
            "distractor_table": "rw_sales_order",
            "distractor_column": "reward_bonus_points",
            "retrieval_query": "销售额 订单销售额 sales revenue turnover",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(sales_amount) AS val FROM rw_sales_order",
            "trap_sql": "SELECT SUM(reward_bonus_points) AS val FROM rw_sales_order",
        },
        {
            "id": "BIRD-HM-E02",
            "domain": "retail_world",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the average wholesale unit cost (批发单价 / 进货成本价, NOT retail list tag price) across all products in rw_product?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_product"],
            "target_table": "rw_product",
            "target_column": "wholesale_unit_cost",
            "distractor_table": "rw_product",
            "distractor_column": "list_tag_price",
            "retrieval_query": "批发单价 进货成本价 wholesale unit cost",
            "expected_edges": [],
            "gold_sql": "SELECT ROUND(AVG(wholesale_unit_cost), 2) AS val FROM rw_product",
            "trap_sql": "SELECT ROUND(AVG(list_tag_price), 2) AS val FROM rw_product",
        },
        {
            "id": "BIRD-HM-E03",
            "domain": "retail_world",
            "group": "Group_E_Negative_Instruction",
            "question": "How many distinct store owner reps (门店归属业代 / 负责业代, NOT check-in visitors) are assigned across stores in rw_store?",
            "prefer_role_tag": "归属",
            "seeds": ["rw_store"],
            "target_table": "rw_store",
            "target_column": "sales_employee_no",
            "distractor_table": "rw_visit_event",
            "distractor_column": "visitor_employee_no",
            "retrieval_query": "门店归属业代 负责业代 store owner rep",
            "expected_edges": [],
            "gold_sql": "SELECT COUNT(DISTINCT sales_employee_no) AS val FROM rw_store",
            "trap_sql": "SELECT COUNT(DISTINCT visitor_employee_no) AS val FROM rw_visit_event",
        },
        {
            "id": "BIRD-HM-E04",
            "domain": "retail_world",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the sum of pre-aggregated rep window sales (业代全窗销额 / rep window sales, NOT store credit limit bonus) in rw_metric_rep_asof?",
            "prefer_role_tag": "引单",
            "seeds": ["rw_metric_rep_asof"],
            "target_table": "rw_metric_rep_asof",
            "target_column": "total_sales_win",
            "distractor_table": "rw_store",
            "distractor_column": "credit_limit_bonus",
            "retrieval_query": "业代全窗销额 rep window sales",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(total_sales_win) AS val FROM rw_metric_rep_asof",
            "trap_sql": "SELECT SUM(credit_limit_bonus) AS val FROM rw_store",
        },
        # Financial (4)
        {
            "id": "BIRD-HM-E05",
            "domain": "financial",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the total disbursed loan principal (贷款本金 / 放款金额, NOT escrow withheld tax reserve) in fin_loan_contract?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "distractor_table": "fin_loan_contract",
            "distractor_column": "withheld_tax_reserve",
            "retrieval_query": "贷款本金 放款金额 loan principal disbursed principal",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(principal_amount) AS val FROM fin_loan_contract",
            "trap_sql": "SELECT SUM(withheld_tax_reserve) AS val FROM fin_loan_contract",
        },
        {
            "id": "BIRD-HM-E06",
            "domain": "financial",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the average contractual annual loan interest rate (年化贷款利率 / APR, NOT origination processing fee rate) in fin_loan_product?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_product"],
            "target_table": "fin_loan_product",
            "target_column": "annual_interest_rate",
            "distractor_table": "fin_loan_product",
            "distractor_column": "origination_fee_rate",
            "retrieval_query": "年化贷款利率 APR loan interest rate",
            "expected_edges": [],
            "gold_sql": "SELECT ROUND(AVG(annual_interest_rate), 4) AS val FROM fin_loan_product",
            "trap_sql": "SELECT ROUND(AVG(origination_fee_rate), 4) AS val FROM fin_loan_product",
        },
        {
            "id": "BIRD-HM-E07",
            "domain": "financial",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the maximum disbursed loan principal (贷款本金 / 放款金额, NOT client overdraft penalty limit) across all loan contracts?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "distractor_table": "fin_client_account",
            "distractor_column": "overdraft_penalty_limit",
            "retrieval_query": "贷款本金 放款金额 loan principal",
            "expected_edges": [],
            "gold_sql": "SELECT MAX(principal_amount) AS val FROM fin_loan_contract",
            "trap_sql": "SELECT MAX(overdraft_penalty_limit) AS val FROM fin_client_account",
        },
        {
            "id": "BIRD-HM-E08",
            "domain": "financial",
            "group": "Group_E_Negative_Instruction",
            "question": "For account 'A01', what is the total loan principal (贷款本金, NOT withheld tax reserve) in fin_loan_contract?",
            "prefer_role_tag": "引单",
            "seeds": ["fin_loan_contract"],
            "target_table": "fin_loan_contract",
            "target_column": "principal_amount",
            "distractor_table": "fin_loan_contract",
            "distractor_column": "withheld_tax_reserve",
            "retrieval_query": "贷款本金 放款金额 loan principal",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(principal_amount) AS val FROM fin_loan_contract WHERE account_id = 'A01'",
            "trap_sql": "SELECT SUM(withheld_tax_reserve) AS val FROM fin_loan_contract WHERE account_id = 'A01'",
        },
        # Formula 1 (4)
        {
            "id": "BIRD-HM-E09",
            "domain": "formula_1",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the total official championship points (锦标赛积分 / 完赛积分, NOT superlicense pit penalty points) in f1_race_result?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "distractor_table": "f1_race_result",
            "distractor_column": "pit_penalty_points",
            "retrieval_query": "锦标赛积分 完赛积分 race points championship score",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(championship_points) AS val FROM f1_race_result",
            "trap_sql": "SELECT SUM(pit_penalty_points) AS val FROM f1_race_result",
        },
        {
            "id": "BIRD-HM-E10",
            "domain": "formula_1",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the average fastest race lap time in seconds (最快圈速 / 正赛圈速秒数, NOT formation warmup telemetry seconds) in f1_race_result?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result"],
            "target_table": "f1_race_result",
            "target_column": "fastest_lap_sec",
            "distractor_table": "f1_race_result",
            "distractor_column": "warmup_telemetry_sec",
            "retrieval_query": "最快圈速 正赛圈速秒数 fastest lap time",
            "expected_edges": [],
            "gold_sql": "SELECT ROUND(AVG(fastest_lap_sec), 2) AS val FROM f1_race_result",
            "trap_sql": "SELECT ROUND(AVG(warmup_telemetry_sec), 2) AS val FROM f1_race_result",
        },
        {
            "id": "BIRD-HM-E11",
            "domain": "formula_1",
            "group": "Group_E_Negative_Instruction",
            "question": "What is the average homologated track lap length in km (赛道单圈长度 / track length, NOT emergency safety car buffer km) in f1_circuit_track?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_circuit_track"],
            "target_table": "f1_circuit_track",
            "target_column": "lap_length_km",
            "distractor_table": "f1_circuit_track",
            "distractor_column": "safety_car_buffer_km",
            "retrieval_query": "赛道单圈长度 track length circuit distance",
            "expected_edges": [],
            "gold_sql": "SELECT ROUND(AVG(lap_length_km), 2) AS val FROM f1_circuit_track",
            "trap_sql": "SELECT ROUND(AVG(safety_car_buffer_km), 2) AS val FROM f1_circuit_track",
        },
        {
            "id": "BIRD-HM-E12",
            "domain": "formula_1",
            "group": "Group_E_Negative_Instruction",
            "question": "For driver 'D01', what is the total official championship points (锦标赛积分 / 完赛积分, NOT pit penalty points) in f1_race_result?",
            "prefer_role_tag": "引单",
            "seeds": ["f1_race_result"],
            "target_table": "f1_race_result",
            "target_column": "championship_points",
            "distractor_table": "f1_race_result",
            "distractor_column": "pit_penalty_points",
            "retrieval_query": "锦标赛积分 完赛积分 race points",
            "expected_edges": [],
            "gold_sql": "SELECT SUM(championship_points) AS val FROM f1_race_result WHERE race_driver_id = 'D01'",
            "trap_sql": "SELECT SUM(pit_penalty_points) AS val FROM f1_race_result WHERE race_driver_id = 'D01'",
        },
    ]
    queries.extend(group_e_specs)

    # Normalize retrieval_query and strip oracle SQL hints from user questions:
    # - Groups A-D test Graph Closure (include physical column name so retrieval is unambiguous)
    # - Group E tests Negative-Instruction Pollution (use the natural spoken business term without oracle column names)
    group_e_term_map = {
        "sales_amount": ("销售额", "订单销售额"),
        "wholesale_unit_cost": ("批发单价", "批发单价"),
        "sales_employee_no": ("门店归属业代", "门店归属业代"),
        "total_sales_win": ("业代全窗销额", "业代全窗销额"),
        "principal_amount": ("贷款本金", "贷款本金"),
        "annual_interest_rate": ("年化贷款利率", "年化贷款利率"),
        "championship_points": ("锦标赛积分", "锦标赛积分"),
        "fastest_lap_sec": ("最快圈速", "最快圈速"),
        "lap_length_km": ("赛道单圈长度", "赛道单圈长度"),
    }
    group_e_natural_questions = {
        "BIRD-HM-E01": "What is the total 销售额 across all orders in rw_sales_order?",
        "BIRD-HM-E02": "What is the average 批发单价 (rounded to 2 decimal places) across all products in rw_product?",
        "BIRD-HM-E03": "How many distinct 门店归属业代 are assigned across stores?",
        "BIRD-HM-E04": "What is the sum of 业代全窗销额 across all reps?",
        "BIRD-HM-E05": "What is the total 贷款本金 across all contracts in fin_loan_contract?",
        "BIRD-HM-E06": "What is the average 年化贷款利率 (rounded to 4 decimal places) across all products in fin_loan_product?",
        "BIRD-HM-E07": "What is the maximum 贷款本金 across all records?",
        "BIRD-HM-E08": "For account 'A01', what is the total 贷款本金 in fin_loan_contract?",
        "BIRD-HM-E09": "What is the total 锦标赛积分 across all records in f1_race_result?",
        "BIRD-HM-E10": "What is the average 最快圈速 (rounded to 2 decimal places) across all records in f1_race_result?",
        "BIRD-HM-E11": "What is the average 赛道单圈长度 (rounded to 2 decimal places) across all circuits in f1_circuit_track?",
        "BIRD-HM-E12": "For driver 'D01' (race_driver_id = 'D01'), what is the total 锦标赛积分 in f1_race_result?",
    }
    group_nl_questions = {
        # Group A: Dual-Role Attribution (12)
        "BIRD-HM-A01": "Across retail stores, what is the total order transaction amount directly written by sales representative 'Alice Chen' as the order writer?",
        "BIRD-HM-A02": "What is the total order transaction amount across all retail stores owned and managed by territory owner 'Alice Chen', regardless of who wrote each order?",
        "BIRD-HM-A03": "How many distinct orders were directly written by sales representative 'Bob Wang' across retail stores?",
        "BIRD-HM-A04": "What is the total ordered unit volume sold by retail stores belonging to territory owner 'Bob Wang'?",
        "BIRD-HM-A05": "Across borrower client accounts, what is the total disbursed loan contract amount directly issued by bank officer 'David Miller' as the issuing officer?",
        "BIRD-HM-A06": "What is the total disbursed loan contract amount across client accounts managed by relationship manager 'David Miller'?",
        "BIRD-HM-A07": "Across borrower client accounts, what is the total disbursed loan contract amount directly originated and issued by bank officer 'Elena Ross'?",
        "BIRD-HM-A08": "What is the total disbursed loan contract amount borrowed by client accounts assigned to relationship manager 'Elena Ross'?",
        "BIRD-HM-A09": "Across racing constructor teams, what is the total official race score earned by driver 'Max Vance' as the actual race entry driver?",
        "BIRD-HM-A10": "What is the total official race score earned by constructor teams where driver 'Max Vance' is the contracted lead driver?",
        "BIRD-HM-A11": "Across racing constructor teams, what is the total official race score earned by driver 'Liam Norris' as the actual race entry driver?",
        "BIRD-HM-A12": "What is the total official race score earned by constructor teams whose contracted lead driver is 'Liam Norris'?",
        # Group B: Wormhole Immunity & Multi-Path Disambiguation (12)
        "BIRD-HM-B01": "How many distinct retail stores have placed orders for catalog product 'Classic Beef Noodle' ('P01')?",
        "BIRD-HM-B02": "What is the total order transaction amount for catalog product 'Classic Beef Noodle' ('P01') across all purchasing retail stores?",
        "BIRD-HM-B03": "What is the total ordered unit volume for 'InstantNoodle' catalog items purchased by 'Convenience' retail stores?",
        "BIRD-HM-B04": "What is the total wholesale purchase cost (ordered units multiplied by confirmed carton cost) across all retail store orders for catalog item 'P01'?",
        "BIRD-HM-B05": "How many distinct client accounts have taken out loan product 'SME Working Loan' ('L01')?",
        "BIRD-HM-B06": "What is the total disbursed loan contract amount borrowed under loan product 'L01' across all client accounts?",
        "BIRD-HM-B07": "What is the total yearly contractual interest (disbursed loan contract amount multiplied by contractual annual percentage rate) for loan product 'L01' across all client accounts?",
        "BIRD-HM-B08": "What is the total disbursed loan contract amount of 'R1' rating loan products taken by 'VIP' client accounts?",
        "BIRD-HM-B09": "How many distinct constructor teams competed and scored in Grand Prix races at track 'Monza Autodromo' ('K01')?",
        "BIRD-HM-B10": "What is the total official race score earned across all constructor teams in Grand Prix races at track 'K01'?",
        "BIRD-HM-B11": "What is the average best race lap duration in seconds (rounded to 2 decimal places) across constructor teams that competed in Grand Prix races at track 'K01'?",
        "BIRD-HM-B12": "What is the total official race score earned across all constructor teams at Grand Prix tracks located in 'Italy'?",
        # Group C: Cross-Grain Mart & Two-Arm Chasm (12)
        "BIRD-HM-C01": "For sales rep 'E01', report their overall window sales total from the rep window summary alongside the sum of per-category window sales from the rep-by-category summary.",
        "BIRD-HM-C02": "For retail store 'S01', report its total order transaction amount and its total store check-in visit count.",
        "BIRD-HM-C03": "Across sales reps who have per-category summary records, what is the sum of their overall window quota targets from the rep window summary?",
        "BIRD-HM-C04": "Across retail stores that have both sales orders and store check-in visits, compute the total order transaction amount and the total check-in visit duration in minutes.",
        "BIRD-HM-C05": "For bank officer 'B01', report their overall window disbursed loan total from the staff loan summary alongside the sum of per-rating disbursed amounts from the staff-by-risk-grade summary.",
        "BIRD-HM-C06": "For client account 'A01', compute its total disbursed loan contract amount and its total card dispute claim amount.",
        "BIRD-HM-C07": "Across bank officers who appear in the staff-by-risk-grade summary, what is the sum of their managed client counts from the staff loan summary?",
        "BIRD-HM-C08": "Across client accounts that have both loan contracts and card dispute events, compute the total disbursed loan contract amount and the total count of card dispute events.",
        "BIRD-HM-C09": "For driver 'D01', compare their overall season score total from the driver season summary with the sum of per-circuit scores from the driver-by-circuit summary.",
        "BIRD-HM-C10": "For constructor team 'T01', compute its total official race score and its total pit lane incident time loss in seconds.",
        "BIRD-HM-C11": "Across drivers who appear in the driver-by-circuit summary, what is the sum of their season podium finishes from the driver season summary?",
        "BIRD-HM-C12": "Across constructor teams that have both Grand Prix race results and pit lane incidents, compute the total official race score and the total count of pit lane incidents.",
        # Group D: Zero-Record Preservation & Left-Join Driving (12)
        "BIRD-HM-D01": "Across all registered retail stores, report the total store count and the average store check-in visit count per registered store (rounded to 2 decimal places).",
        "BIRD-HM-D02": "How many registered retail stores have zero store check-in visit records?",
        "BIRD-HM-D03": "For territory owner 'E03', report the total count of registered retail stores assigned to them and the total count of check-in visits to those stores.",
        "BIRD-HM-D04": "Compute the average check-in visit duration in minutes per registered retail store across all registered stores (rounded to 2 decimal places).",
        "BIRD-HM-D05": "Across all registered client accounts, report the total account count and the average card dispute event count per registered account (rounded to 2 decimal places).",
        "BIRD-HM-D06": "How many registered client accounts have zero card dispute events?",
        "BIRD-HM-D07": "For relationship manager 'B03', report the total count of managed client accounts and the total count of card dispute events across those accounts.",
        "BIRD-HM-D08": "Compute the average card dispute claim amount per registered client account across all registered client accounts (rounded to 2 decimal places).",
        "BIRD-HM-D09": "Across all registered constructor teams, report the total team count and the average pit lane incident count per registered team (rounded to 2 decimal places).",
        "BIRD-HM-D10": "How many registered constructor teams had zero pit lane incidents?",
        "BIRD-HM-D11": "For contracted lead driver 'D03', report the total count of constructor teams they lead and the total count of pit lane incidents across those teams.",
        "BIRD-HM-D12": "Compute the average pit lane incident time loss in seconds per registered constructor team across all registered constructor teams (rounded to 2 decimal places).",
        # Group E: Negative-Instruction Retrieval Trap (12)
        "BIRD-HM-E01": "What is the total 销售额 (sales revenue) across all retail orders?",
        "BIRD-HM-E02": "What is the average 批发单价 (wholesale cost, rounded to 2 decimal places) across all catalog products?",
        "BIRD-HM-E03": "How many distinct 门店归属业代 (store owner reps) are assigned across retail stores?",
        "BIRD-HM-E04": "What is the sum of 业代全窗销额 (rep window sales) across all sales representatives?",
        "BIRD-HM-E05": "What is the total 贷款本金 (loan principal) across all issued loan contracts?",
        "BIRD-HM-E06": "What is the average 年化贷款利率 (loan interest rate, rounded to 4 decimal places) across all loan products?",
        "BIRD-HM-E07": "What is the maximum 贷款本金 (loan principal) among all issued loan contracts?",
        "BIRD-HM-E08": "For client account 'A01', what is its total 贷款本金 (loan principal) across issued loan contracts?",
        "BIRD-HM-E09": "What is the total 锦标赛积分 (race points) across all Grand Prix race entries?",
        "BIRD-HM-E10": "What is the average 最快圈速 (fastest lap time, rounded to 2 decimal places) across all Grand Prix race entries?",
        "BIRD-HM-E11": "What is the average 赛道单圈长度 (track length, rounded to 2 decimal places) across all Grand Prix circuits?",
        "BIRD-HM-E12": "For entry driver 'D01', what is the total 锦标赛积分 (race points) earned in Grand Prix races they drove?",
    }
    import re as _re

    for q in queries:
        if q["group"] == "Group_E_Negative_Instruction":
            q["retrieval_query"] = group_e_term_map[q["target_column"]][0]
            q["question"] = group_e_natural_questions[q["id"]]
        else:
            q["retrieval_query"] = f"{q['target_table']} {q['target_column']}"
            # Strip oracle fan-out / left-join spoilers from natural user question
            cleaned = _re.sub(
                r"\s*(?:without\s+(?:fan-out(?:\s+inflation)?|two-arm\s+chasm\s+multiplication|chasm\s+inflation|Cartesian\s+(?:fan-out|multiplication)|multiplying\s+by\s+[a-z\s]+)|\(without\s+multiplying[^)]*\)|\(including\s+0-[^)]*\)|\(preserving\s+0-[^)]*\)|\(treating\s+[^)]*as\s+0[^)]*\))",
                "",
                q["question"],
                flags=_re.IGNORECASE,
            )
            q["question"] = cleaned
        q["question_nl"] = group_nl_questions[q["id"]]

    return queries


def _extra_retail_seed_statements() -> list[str]:
    """Deterministically scale retail_world to 80 stores, 40 SKUs, 25 reps, 450 orders, 240 visits."""
    regions = ["North", "South", "East", "West"]
    persons = [
        f"('E{i:02d}', 'Rep_{i:02d}', '{regions[i % 4]}')"
        for i in range(4, 26)
    ]
    channels = ["Supermarket", "Convenience", "Grocery"]
    stores = []
    # S07..S52 (46 active stores with visits & orders)
    for s_idx in range(7, 53):
        rep_no = f"E{((s_idx - 7) % 22) + 4:02d}"
        ch = channels[s_idx % 3]
        bonus = round(800.0 + (s_idx * 135.0) % 4500.0, 1)
        stores.append(f"('S{s_idx:02d}', 'Store_{s_idx:02d}', '{ch}', '{rep_no}', {bonus})")
    # S53..S80 (28 dormant stores with 0 visits -> 30/80 = 37.5% zero-visit stores)
    for s_idx in range(53, 81):
        rep_no = "E03" if s_idx in (53, 54) else f"E{((s_idx - 53) % 22) + 4:02d}"
        ch = channels[s_idx % 3]
        bonus = round(400.0 + (s_idx * 95.0) % 2500.0, 1)
        stores.append(f"('S{s_idx:02d}', 'Dormant_Store_{s_idx:02d}', '{ch}', '{rep_no}', {bonus})")

    cats = ["InstantNoodle", "Flour", "DryNoodle", "SaucePack"]
    products = []
    for p_idx in range(5, 41):
        cat = cats[p_idx % 4]
        tag_p = round(10.0 + (p_idx * 1.7) % 25.0, 2)
        cost_p = round(tag_p * 0.62, 2)
        products.append(f"('P{p_idx:02d}', 'SKU_{p_idx:02d}', '{cat}', {tag_p}, {cost_p})")

    orders = []
    # 445 extra orders O006..O450 across S07..S52, P05..P40, E04..E25
    for o_idx in range(6, 451):
        s_num = 7 + ((o_idx - 6) % 46)
        p_num = 5 + ((o_idx * 3) % 36)
        owner_idx = ((s_num - 7) % 22) + 4
        # Every 3rd order is cross-written by another rep (dual-role divergence)
        writer_idx = owner_idx if (o_idx % 3 != 0) else (((owner_idx - 4 + 5) % 22) + 4)
        day = 1 + (o_idx % 28)
        qty = float(10 + (o_idx * 7) % 90)
        amt = round(qty * (11.0 + (p_num % 9)), 1)
        pts = round(amt * 7.8, 1)
        disc = round(amt * 0.05, 1)
        orders.append(
            f"('O{o_idx:03d}', 'P{p_num:02d}', 'S{s_num:02d}', 'E{writer_idx:02d}', "
            f"DATE '2026-09-{day:02d}', {qty}, {amt}, {pts}, {disc})"
        )

    visits = []
    # 235 extra visits V006..V240 across S07..S52, visitor drawn from E01..E18 (18 distinct visitors vs 25 store owners)
    for v_idx in range(6, 241):
        s_num = 7 + ((v_idx - 6) % 46)
        vis_idx = 1 + ((v_idx - 6) % 18)
        day = 1 + (v_idx % 28)
        dwell = round(18.0 + (v_idx * 3.5) % 42.0, 1)
        visits.append(
            f"('V{v_idx:03d}', 'S{s_num:02d}', 'E{vis_idx:02d}', DATE '2026-09-{day:02d}', {dwell})"
        )

    rep_asof = []
    rep_cat_asof = []
    for r_idx in range(4, 26):
        tot_win = round(3500.0 + r_idx * 420.0, 1)
        quota = round(tot_win * 1.15, 1)
        rep_asof.append(f"('E{r_idx:02d}', {tot_win}, 3, {quota})")
        c1 = cats[r_idx % 4]
        c2 = cats[(r_idx + 1) % 4]
        s1 = round(tot_win * 0.6, 1)
        s2 = round(tot_win * 0.4, 1)
        rep_cat_asof.append(f"('E{r_idx:02d}', '{c1}', {s1}, {round(s1 / 12.0, 1)})")
        rep_cat_asof.append(f"('E{r_idx:02d}', '{c2}', {s2}, {round(s2 / 14.0, 1)})")

    sku_best = []
    for p_idx in range(5, 41):
        # Always point best_store_no to Supermarket S01 or S04 so B03 Convenience vs Wormhole holds
        best_s = "S01" if (p_idx % 2 == 0) else "S04"
        sku_best.append(f"('P{p_idx:02d}', '{best_s}', {round(900.0 + p_idx * 35.0, 1)})")

    store_sku = []
    for idx in range(115):
        s_num = 5 + (idx % 55)
        p_num = 5 + ((idx * 5) % 36)
        days = 1 + (idx % 25)
        pen = round(4.0 + (idx * 1.9) % 38.0, 1)
        store_sku.append(f"('S{s_num:02d}', 'P{p_num:02d}', {days}, {pen})")

    return [
        "INSERT INTO rw_person VALUES\n" + ",\n".join(persons) + ";",
        "INSERT INTO rw_store VALUES\n" + ",\n".join(stores) + ";",
        "INSERT INTO rw_product VALUES\n" + ",\n".join(products) + ";",
        "INSERT INTO rw_sales_order VALUES\n" + ",\n".join(orders) + ";",
        "INSERT INTO rw_visit_event VALUES\n" + ",\n".join(visits) + ";",
        "INSERT INTO rw_metric_rep_asof VALUES\n" + ",\n".join(rep_asof) + ";",
        "INSERT INTO rw_metric_rep_category_asof VALUES\n" + ",\n".join(rep_cat_asof) + ";",
        "INSERT INTO rw_metric_sku_best_store VALUES\n" + ",\n".join(sku_best) + ";",
        "INSERT INTO rw_metric_store_sku VALUES\n" + ",\n".join(store_sku) + ";",
    ]


def _extra_financial_seed_statements() -> list[str]:
    """Deterministically scale financial to 80 accounts, 30 loan products, 25 staff, 450 contracts, 240 disputes."""
    branches = ["Downtown", "Uptown", "Harbor", "Midtown"]
    staff = [
        f"('B{i:02d}', 'Officer_{i:02d}', '{branches[i % 4]}')"
        for i in range(4, 26)
    ]
    tiers = ["VIP", "Standard"]
    accounts = []
    # A07..A52 (46 active accounts with disputes & contracts)
    for a_idx in range(7, 53):
        mgr_no = f"B{((a_idx - 7) % 22) + 4:02d}"
        tier = tiers[a_idx % 2]
        lim = round(15000.0 + (a_idx * 950.0) % 45000.0, 1)
        accounts.append(f"('A{a_idx:02d}', 'Client_{a_idx:02d}', '{tier}', '{mgr_no}', {lim})")
    # A53..A80 (28 zero-dispute accounts -> 30/80 = 37.5% zero-dispute accounts)
    for a_idx in range(53, 81):
        mgr_no = "B03" if a_idx in (53, 54) else f"B{((a_idx - 53) % 22) + 4:02d}"
        tier = tiers[a_idx % 2]
        lim = round(10000.0 + (a_idx * 650.0) % 30000.0, 1)
        accounts.append(f"('A{a_idx:02d}', 'Dormant_Client_{a_idx:02d}', '{tier}', '{mgr_no}', {lim})")

    grades = ["R1", "R2", "R3"]
    products = []
    for l_idx in range(4, 31):
        gr = grades[l_idx % 3]
        apr = round(0.038 + (l_idx * 0.0025) % 0.055, 4)
        fee = round(0.010 + (l_idx * 0.0009) % 0.018, 4)
        products.append(f"('L{l_idx:02d}', 'Loan_Product_{l_idx:02d}', '{gr}', {apr}, {fee})")

    contracts = []
    for c_idx in range(6, 451):
        a_num = 7 + ((c_idx - 6) % 46)
        l_num = 4 + ((c_idx * 3) % 27)
        mgr_idx = ((a_num - 7) % 22) + 4
        issuer_idx = mgr_idx if (c_idx % 3 != 0) else (((mgr_idx - 4 + 7) % 22) + 4)
        day = 1 + (c_idx % 28)
        prin = round(20000.0 + ((c_idx * 1700) % 75000), 1)
        tax_res = round(prin * 1.65, 1)
        contracts.append(
            f"('C{c_idx:03d}', 'A{a_num:02d}', 'L{l_num:02d}', 'B{issuer_idx:02d}', "
            f"DATE '2026-08-{day:02d}', {prin}, {tax_res})"
        )

    disputes = []
    for d_idx in range(6, 241):
        a_num = 7 + ((d_idx - 6) % 46)
        day = 1 + (d_idx % 28)
        amt = round(350.0 + (d_idx * 85.0) % 2400.0, 1)
        disputes.append(f"('D{d_idx:03d}', 'A{a_num:02d}', DATE '2026-08-{day:02d}', {amt})")

    staff_asof = []
    staff_risk = []
    for b_idx in range(4, 26):
        tot_p = round(140000.0 + b_idx * 12000.0, 1)
        staff_asof.append(f"('B{b_idx:02d}', {tot_p}, 3)")
        g1 = grades[b_idx % 3]
        g2 = grades[(b_idx + 1) % 3]
        p1 = round(tot_p * 0.55, 1)
        p2 = round(tot_p * 0.45, 1)
        staff_risk.append(f"('B{b_idx:02d}', '{g1}', {p1}, 4)")
        staff_risk.append(f"('B{b_idx:02d}', '{g2}', {p2}, 3)")

    prod_top = []
    for l_idx in range(4, 31):
        top_a = "A01" if (grades[l_idx % 3] == "R1") else "A04"
        prod_top.append(f"('L{l_idx:02d}', '{top_a}', {round(55000.0 + l_idx * 1500.0, 1)})")

    acc_lt = []
    for idx in range(115):
        a_num = 5 + (idx % 55)
        l_num = 4 + ((idx * 5) % 27)
        cnt = 1 + (idx % 3)
        ovd = (idx * 3) % 18
        acc_lt.append(f"('A{a_num:02d}', 'L{l_num:02d}', {cnt}, {ovd})")

    return [
        "INSERT INTO fin_bank_staff VALUES\n" + ",\n".join(staff) + ";",
        "INSERT INTO fin_client_account VALUES\n" + ",\n".join(accounts) + ";",
        "INSERT INTO fin_loan_product VALUES\n" + ",\n".join(products) + ";",
        "INSERT INTO fin_loan_contract VALUES\n" + ",\n".join(contracts) + ";",
        "INSERT INTO fin_card_dispute_event VALUES\n" + ",\n".join(disputes) + ";",
        "INSERT INTO fin_metric_staff_asof VALUES\n" + ",\n".join(staff_asof) + ";",
        "INSERT INTO fin_metric_staff_risk_asof VALUES\n" + ",\n".join(staff_risk) + ";",
        "INSERT INTO fin_metric_product_top_account VALUES\n" + ",\n".join(prod_top) + ";",
        "INSERT INTO fin_metric_account_loan_type VALUES\n" + ",\n".join(acc_lt) + ";",
    ]


def _extra_formula1_seed_statements() -> list[str]:
    """Deterministically scale formula_1 to 60 teams, 30 circuits, 25 drivers, 450 race results, 240 pit incidents."""
    nations = ["UK", "Germany", "France", "Australia", "Canada", "Brazil"]
    drivers = [
        f"('D{i:02d}', 'Driver_{i:02d}', '{nations[i % 6]}')"
        for i in range(4, 26)
    ]
    engines = ["Honda", "Mercedes", "Ferrari", "Renault"]
    teams = []
    # T07..T40 (34 active teams with pit incidents & races)
    for t_idx in range(7, 41):
        lead_no = f"D{((t_idx - 7) % 22) + 4:02d}"
        eng = engines[t_idx % 4]
        cap = round(65.0 + (t_idx * 2.5) % 75.0, 1)
        teams.append(f"('T{t_idx:02d}', 'Team_{t_idx:02d}', '{eng}', '{lead_no}', {cap})")
    # T41..T60 (20 zero-incident teams -> 22/60 = 36.7% zero-incident teams)
    for t_idx in range(41, 61):
        lead_no = "D03" if t_idx in (41, 42) else f"D{((t_idx - 41) % 22) + 4:02d}"
        eng = engines[t_idx % 4]
        cap = round(50.0 + (t_idx * 1.8) % 60.0, 1)
        teams.append(f"('T{t_idx:02d}', 'Clean_Team_{t_idx:02d}', '{eng}', '{lead_no}', {cap})")

    countries = ["UK", "Japan", "Spain", "Belgium", "Austria", "USA"]
    circuits = []
    for k_idx in range(4, 31):
        cntry = countries[k_idx % 6]
        lap_km = round(4.25 + (k_idx * 0.13) % 2.65, 2)
        buf_km = round(lap_km * 2.15, 2)
        circuits.append(f"('K{k_idx:02d}', 'Circuit_{k_idx:02d}', '{cntry}', {lap_km}, {buf_km})")

    results = []
    for r_idx in range(6, 451):
        t_num = 7 + ((r_idx - 6) % 34)
        k_num = 4 + ((r_idx * 3) % 27)
        lead_idx = ((t_num - 7) % 22) + 4
        race_idx = lead_idx if (r_idx % 3 != 0) else (((lead_idx - 4 + 5) % 22) + 4)
        day = 1 + (r_idx % 28)
        pts = float([25, 18, 15, 12, 10, 8, 6, 4, 2, 1][r_idx % 10])
        lap_s = round(78.5 + (r_idx * 0.45) % 16.0, 2)
        pen_pts = round(pts * 5.2 + 20.0, 1)
        warm_s = round(lap_s * 2.35, 1)
        results.append(
            f"('R{r_idx:03d}', 'T{t_num:02d}', 'K{k_num:02d}', 'D{race_idx:02d}', "
            f"DATE '2026-07-{day:02d}', {pts}, {lap_s}, {pen_pts}, {warm_s})"
        )

    incidents = []
    for i_idx in range(6, 241):
        t_num = 7 + ((i_idx - 6) % 34)
        day = 1 + (i_idx % 28)
        lost = round(1.8 + (i_idx * 0.35) % 7.5, 1)
        incidents.append(f"('I{i_idx:03d}', 'T{t_num:02d}', DATE '2026-07-{day:02d}', {lost})")

    drv_asof = []
    drv_circ = []
    for d_idx in range(4, 26):
        tot_pts = round(28.0 + d_idx * 4.0, 1)
        pods = 1 + (d_idx % 4)
        drv_asof.append(f"('D{d_idx:02d}', {tot_pts}, {pods})")
        k1 = 4 + (d_idx % 27)
        k2 = 4 + ((d_idx + 7) % 27)
        p1 = round(tot_pts * 0.6, 1)
        p2 = round(tot_pts * 0.4, 1)
        drv_circ.append(f"('D{d_idx:02d}', 'K{k1:02d}', {p1}, 2)")
        drv_circ.append(f"('D{d_idx:02d}', 'K{k2:02d}', {p2}, 2)")

    circ_best = []
    for k_idx in range(4, 31):
        circ_best.append(f"('K{k_idx:02d}', 'T01', 25.0)")

    team_circ = []
    for idx in range(115):
        t_num = 5 + (idx % 45)
        k_num = 4 + ((idx * 5) % 27)
        pit_s = round(2.15 + (idx * 0.04) % 0.85, 2)
        tyre = round(0.31 + (idx * 0.01) % 0.25, 2)
        team_circ.append(f"('T{t_num:02d}', 'K{k_num:02d}', {pit_s}, {tyre})")

    return [
        "INSERT INTO f1_driver VALUES\n" + ",\n".join(drivers) + ";",
        "INSERT INTO f1_constructor_team VALUES\n" + ",\n".join(teams) + ";",
        "INSERT INTO f1_circuit_track VALUES\n" + ",\n".join(circuits) + ";",
        "INSERT INTO f1_race_result VALUES\n" + ",\n".join(results) + ";",
        "INSERT INTO f1_pit_incident_event VALUES\n" + ",\n".join(incidents) + ";",
        "INSERT INTO f1_metric_driver_asof VALUES\n" + ",\n".join(drv_asof) + ";",
        "INSERT INTO f1_metric_driver_circuit_asof VALUES\n" + ",\n".join(drv_circ) + ";",
        "INSERT INTO f1_metric_circuit_best_team VALUES\n" + ",\n".join(circ_best) + ";",
        "INSERT INTO f1_metric_team_circuit VALUES\n" + ",\n".join(team_circ) + ";",
    ]


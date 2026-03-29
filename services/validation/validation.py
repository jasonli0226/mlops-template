# services/validation/validation.py
"""
Data validation using Great Expectations.
Validates input data against expectation suite.
"""

import argparse
import sys

import pandas as pd
import great_expectations as gx
from great_expectations.core.expectation_suite import ExpectationSuite


def create_expectation_suite() -> ExpectationSuite:
    """Create expectation suite for Telco Churn dataset"""
    suite = ExpectationSuite(name="telco_churn_expectations")

    # Expected columns
    expected_columns = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchSet(column_set=expected_columns)
    )

    # customerID - unique, not null
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="customerID")
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeUnique(column="customerID")
    )

    # Gender - valid values
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="gender", value_set=["Male", "Female"]
        )
    )

    # SeniorCitizen - binary
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="SeniorCitizen", value_set=[0, 1]
        )
    )

    # Partner, Dependents, PhoneService, PaperlessBilling - Yes/No
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(
                column=col, value_set=["Yes", "No"]
            )
        )

    # Tenure - range
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="tenure", min_value=0, max_value=100
        )
    )

    # MonthlyCharges - positive
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges", min_value=0, max_value=200
        )
    )

    # Contract - valid values
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Contract",
            value_set=["Month-to-month", "One year", "Two year"],
        )
    )

    # InternetService - valid values
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="InternetService", value_set=["DSL", "Fiber optic", "No"]
        )
    )

    # MultipleLines - valid values
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="MultipleLines",
            value_set=["Yes", "No", "No phone service"],
        )
    )

    # Online services - valid values
    for col in [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]:
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(
                column=col, value_set=["Yes", "No", "No internet service"]
            )
        )

    # PaymentMethod - valid values
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="PaymentMethod",
            value_set=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
    )

    # Churn - target variable
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Churn", value_set=["Yes", "No"]
        )
    )

    return suite


def validate_data(data_path: str, raise_on_failure: bool = True) -> bool:
    """Validate data against expectation suite"""
    print(f"Validating data from: {data_path}")

    # Load data
    df = pd.read_csv(data_path)
    print(f"   Loaded {len(df)} rows, {len(df.columns)} columns")

    # Create context
    context = gx.get_context()

    # Create datasource
    datasource = context.sources.add_pandas("telco_datasource")
    data_asset = datasource.add_dataframe_asset("telco_data")

    # Build batch request
    batch_request = data_asset.build_batch_request(dataframe=df)

    # Create or get expectation suite
    try:
        suite = context.get_expectation_suite("telco_churn_expectations")
    except Exception:
        suite = create_expectation_suite()
        context.add_expectation_suite(suite)

    # Create validator
    validator = context.get_validator(
        batch_request=batch_request, expectation_suite=suite
    )

    # Run validation
    results = validator.validate()

    # Print results
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    passed = 0
    failed = 0

    for result in results.results:
        if result.success:
            passed += 1
            print(f"[PASS] {result.expectation_config.type}")
        else:
            failed += 1
            print(f"[FAIL] {result.expectation_config.type}")
            if result.result.get("partial_unexpected_list"):
                unexpected = result.result["partial_unexpected_list"][:5]
                print(f"   Unexpected values: {unexpected}")

    print("=" * 60)
    print(f"Passed: {passed}, Failed: {failed}")
    print("=" * 60)

    if results.success:
        print("\n[PASS] Data validation PASSED")
    else:
        print("\n[FAIL] Data validation FAILED")
        if raise_on_failure:
            sys.exit(1)

    return results.success


def main():
    parser = argparse.ArgumentParser(description="Validate Telco Churn data")
    parser.add_argument("--data-path", required=True, help="Path to CSV file")
    parser.add_argument("--raise-on-failure", action="store_true", default=True)
    args = parser.parse_args()

    validate_data(args.data_path, args.raise_on_failure)


if __name__ == "__main__":
    main()

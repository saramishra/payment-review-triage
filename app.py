import json
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation import rank_transactions
from models import load_model, predict
from transactions import DAY, ID, read_transactions, transform


ROOT = Path(__file__).resolve().parent
MODEL_LABELS = {
    "lightgbm": "LightGBM", "keras": "TensorFlow / Keras",
    "logistic": "Logistic regression", "fifo": "First in, first out",
}


@st.cache_resource
def scoring_model(name, run):
    return load_model(name, run)


def show_benchmark(report, run):
    budget = report["daily_budget"]
    selected = MODEL_LABELS[report["selected_model"]]
    period = "six-hour window" if report["dataset"] == "ulb" else "relative day"
    st.subheader("Held-out performance")
    st.caption(f"Validation selected {selected} at {budget:,} reviews per {period}.")
    test = report["windows"]["test"]
    st.caption(f"Test windows {test['first_day']}–{test['last_day']} · "
               f"{test['transactions']:,} transactions · {test['fraud']:,} labeled frauds")
    rows = []
    for name, result in report["metrics"]["test"].items():
        rows.append({"Model": MODEL_LABELS[name], "Average precision": f"{result['average_precision']:.3f}",
                     "Review precision": f"{result['precision_at_budget']:.1%}",
                     "Fraud recall": f"{result['recall_at_budget']:.1%}",
                     "Frauds caught": result["fraud_caught"], "Reviewed": result["reviews"]})
    st.dataframe(rows, hide_index=True, width="stretch")
    curves = pd.read_csv(run / "review_curves.csv").query("split == 'test'")
    recall = curves.pivot(index="daily_budget", columns="model", values="recall_at_budget")
    st.line_chart(recall.rename(columns=MODEL_LABELS) * 100,
                  x_label=f"Reviews per {period}", y_label="Fraud caught (%)")


def show_queue(report, run):
    schema = json.loads((run / "preprocessing.json").read_text(encoding="utf-8"))
    features = [*schema["numeric"], *schema["categories"]]
    is_ulb = report["dataset"] == "ulb"
    period = "six-hour window" if is_ulb else "relative day"
    local_csv = ROOT / "data" / "creditcard.csv"
    st.subheader("Rank a batch for review")
    st.caption(f"Include all transactions for each {period} you want ranked. Scores prioritize human review.")
    with st.expander("CSV requirements"):
        if is_ulb:
            st.write("Required headers: Time, Amount, and V1 through V28. Time is elapsed seconds. "
                     "Transaction IDs are original row positions starting at 1.")
        else:
            st.write(f"Required headers: TransactionID, TransactionDT, {', '.join(features)}.")
            st.write("TransactionDT is elapsed seconds. Feature values may be blank.")
    use_local = False
    if is_ulb and local_csv.is_file():
        local_option = "Use local creditcard.csv"
        source_option = st.radio("Transaction source", [local_option, "Upload a CSV"], key=f"source-{run.name}")
        use_local = source_option == local_option
    with st.form(f"score-{run.name}"):
        initial = report["selected_model"]
        challenger = "lightgbm" if initial == "keras" else "keras"
        model_name = st.selectbox("Scoring model", [initial, challenger], format_func=MODEL_LABELS.__getitem__)
        budget = st.number_input(f"Reviews per {period}", min_value=1, value=report["daily_budget"], step=1)
        source = local_csv if use_local else st.file_uploader("Upload transaction CSV", type="csv")
        submitted = st.form_submit_button("Build review queue", type="primary")

    result_key = f"queue-{run.name}"
    if submitted:
        st.session_state.pop(result_key, None)
        if source is None:
            st.info("Upload a transaction CSV to build the review queue.")
        else:
            try:
                with st.spinner("Scoring transactions…"):
                    frame = read_transactions(source, features=features, layout="ulb" if is_ulb else "ieee")
                    predictions = predict(model_name, scoring_model(model_name, run), transform(frame, schema))
                    display = [ID, DAY, *(["TransactionAmt"] if "TransactionAmt" in frame else [])]
                    ranked = rank_transactions(frame[display], predictions)
                    queue = ranked.loc[ranked["review_rank"] <= budget]
                    if is_ulb:
                        queue = queue.rename(columns={DAY: "review_window"})
                    st.session_state[result_key] = (model_name, budget, len(frame), frame[DAY].nunique(), queue)
            except (OSError, ValueError) as error:
                st.error(f"Could not score the batch. {error}")

    if result_key in st.session_state:
        model_name, budget, count, day_count, queue = st.session_state[result_key]
        st.caption(f"{MODEL_LABELS[model_name]} · {count:,} scored across {day_count:,} windows · "
                   f"{budget:,} reviews per {period} · {len(queue):,} queued")
        st.dataframe(queue, hide_index=True, width="stretch")
        st.download_button("Download review queue", queue.to_csv(index=False), "review_queue.csv", "text/csv")


def main():
    st.set_page_config(page_title="Fraud Review Queue", layout="wide")
    st.title("Fraud Review Queue")
    runs = {}
    for path in sorted((ROOT / "runs").glob("*/report.json")):
        if path.parent.name.startswith("."):
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["dataset"] in {"ulb", "uploaded labeled CSV"}:
            runs[path.parent] = report
    if not runs:
        st.info("Train the ULB models from this project folder, then refresh this page.")
        st.markdown("[Download the ULB dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) "
                    "and save it as `data/creditcard.csv`.")
        st.code(r".\.venv\Scripts\python.exe train.py --ulb data\creditcard.csv", language="powershell")
        st.stop()
    choices = sorted(runs, key=lambda path: (path.name != "ulb", runs[path]["dataset"] != "ulb", path.name))
    run = st.sidebar.selectbox("Model run", choices, format_func=lambda path: path.name)
    report = runs[run]
    if report["dataset"] == "ulb":
        st.caption("ULB / Worldline credit card transactions · September 2013")
    queue_tab, benchmark_tab = st.tabs(["Review queue", "Model benchmark"])
    with queue_tab:
        show_queue(report, run)
    with benchmark_tab:
        show_benchmark(report, run)


if __name__ == "__main__":
    main()

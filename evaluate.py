"""
evaluate.py  -  STEP 6: score each method against YOUR labels
==============================================================

THE IDEA IN ONE SENTENCE
    For every document, compare what a method said ("personal data: yes")
    with what you labelled, count the hits and mistakes, and turn the
    counts into precision, recall and F1.

THE FOUR POSSIBLE OUTCOMES FOR ONE DOCUMENT
                              YOUR LABEL says yes     YOUR LABEL says no
    METHOD says yes           True Positive (TP)      False Positive (FP)
                              "correct alarm"         "false alarm"
    METHOD says no            False Negative (FN)     True Negative (TN)
                              "missed it"             "correctly quiet"

THE SCORES (all between 0 and 1, higher is better)
    Precision = TP / (TP + FP)
        "When the method raised an alarm, how often was it right?"
    Recall    = TP / (TP + FN)
        "Of all documents that really had personal data, how many did it find?"
    F1        = 2 x Precision x Recall / (Precision + Recall)
        "One number that balances the two" (it is low if EITHER is low)

    For a privacy tool, RECALL matters most: a missed document with
    personal data is worse than a false alarm that a human quickly checks.

WHICH DOCUMENTS ARE SCORED (see SETTINGS)
    1. all documents in your spreadsheet
    2. minus duplicates (exact copies would be counted twice)
    3. minus documents with no readable text (from extraction_log.csv)
    4. only the 50-document sample from make_sample.py (setting USE_SAMPLE)
    Every method is scored on exactly the SAME documents, so the
    comparison is fair.

WHAT IT PRODUCES
    - a table on screen
    - evaluation_summary.csv  -> the numbers for your Chapter 6 tables
    - evaluation_errors.csv   -> which documents each method got wrong
                                 (only IDs and types, no document text),
                                 for the error analysis in Chapter 6

HOW TO RUN
    python evaluate.py
"""

import csv
from pathlib import Path

import openpyxl


# =========================================================================
# SETTINGS
# =========================================================================

SCRIPT_FOLDER = Path(__file__).parent

LABELS_FILE = Path(r"C:\LSV\Project\LSV_Data_Labeling.xlsx")
EXTRACTION_LOG = SCRIPT_FOLDER / "extraction_log.csv"

# The result file of each method. Files that don't exist yet are skipped,
# so you can run this now with only rules, and again later with all four.
METHOD_FILES = {
    "Rules": SCRIPT_FOLDER / "results_rules.csv",
    "NER": SCRIPT_FOLDER / "results_ner.csv",
    "LLM v2": SCRIPT_FOLDER / "results_llm_v2.csv",
    "Hybrid v2": SCRIPT_FOLDER / "results_hybrid_v2.csv",
    # Prompt version 1 is switched off. To score it again, remove the "#"
    # at the start of the next two lines:
    # "LLM": SCRIPT_FOLDER / "results_llm.csv",
    # "Hybrid": SCRIPT_FOLDER / "results_hybrid.csv",
}

# True = leave out "Exact copy of ..." files, so a document that exists
# twice is not counted twice.
SKIP_DUPLICATES = True

# True  = score only the documents listed in evaluation_sample.csv
#         (made by make_sample.py) - the fair 4-way comparison
# False = score all eligible documents (possible for Rules and NER only,
#         because the LLM is not run on everything)
USE_SAMPLE = True
SAMPLE_FILE = SCRIPT_FOLDER / "evaluation_sample.csv"

SUMMARY_FILE = SCRIPT_FOLDER / "evaluation_summary.csv"
ERRORS_FILE = SCRIPT_FOLDER / "evaluation_errors.csv"


# =========================================================================
# PART 1 - TIDY UP LABEL WORDS
# The same thing is sometimes written differently ("bussiness Id",
# "Business ID"). Python sees those as different, so we map every
# spelling to one standard name before comparing.
# =========================================================================

STANDARD_NAMES = {
    # names (all spellings -> "Name")
    "first name last name": "Name",
    "first name": "Name",
    "last name": "Name",
    "name": "Name",
    # emails (rules.py also reports shared mailboxes separately)
    "email": "Email",
    "organisation email": "Email",
    # the rest
    "phone number": "Phone number",
    "business id": "Business ID",
    "bussiness id": "Business ID",
    "bank detail": "Bank detail",
    "date of birth": "Date of birth",
    "personal identity code": "Personal identity code",
    "signature": "Signature",
    "photograph of people": "Photograph",
    "salary information": "Salary information",
}

# The order the types are shown in the results table.
TYPES_TO_SCORE = [
    "Name", "Email", "Phone number", "Business ID", "Bank detail",
    "Personal identity code", "Date of birth", "Signature", "Photograph",
    "Salary information",
]


def tidy_yes_no(value):
    """'Yes', ' yes ', 'YES' -> 'yes'.   Empty -> ''."""
    if value is None:
        return ""
    return str(value).strip().lower()


def tidy_types(value):
    """'First name Last name, bussiness Id' -> {'Name', 'Business ID'}
    A 'set' is a list where each item appears only once and order
    doesn't matter - perfect for 'which types are in this document'."""
    types = set()
    if value is None:
        return types
    for part in str(value).split(","):
        part = part.strip().lower()
        if part == "":
            continue
        if part in STANDARD_NAMES:
            types.add(STANDARD_NAMES[part])
        else:
            types.add(part)                # unknown word: keep it as it is
    return types


# =========================================================================
# PART 2 - READ YOUR LABELS
# =========================================================================

def read_sheet_as_rows(workbook, sheet_name):
    """Read one sheet into a list of dictionaries, one per row:
    [{"Doc_Id": "LSV-0001", "Personal_Data": "yes", ...}, ...]"""
    sheet = workbook[sheet_name]
    rows = list(sheet.iter_rows(values_only=True))
    header = []
    for name in rows[0]:
        header.append(str(name).strip() if name is not None else "")
    result = []
    for row in rows[1:]:
        entry = {}
        for i in range(len(header)):
            entry[header[i]] = row[i] if i < len(row) else None
        result.append(entry)
    return result


def read_labels():
    workbook = openpyxl.load_workbook(LABELS_FILE, read_only=True, data_only=True)

    # The annotation sheet may be called "Research_Annotations" or
    # "Research_Annotations1" - take the first sheet starting with that name.
    annotation_sheet = None
    for name in workbook.sheetnames:
        if name.startswith("Research_Annotations"):
            annotation_sheet = name
            break
    if annotation_sheet is None:
        raise SystemExit("No sheet starting with 'Research_Annotations' was found.")

    # Which documents are exact copies? (from the "Labels" sheet)
    duplicates = set()
    for row in read_sheet_as_rows(workbook, "Labels"):
        check = str(row.get("Duplicate Check") or "")
        if check.startswith("Exact copy"):
            duplicates.add(str(row["Ref ID"]).strip())

    labels = {}
    for row in read_sheet_as_rows(workbook, annotation_sheet):
        if row.get("Doc_Id") is None:
            continue
        doc_id = str(row["Doc_Id"]).strip()
        labels[doc_id] = {
            "personal": tidy_yes_no(row.get("Personal_Data")),
            "types": tidy_types(row.get("Indicator_type")),
            "duplicate": doc_id in duplicates,
        }
    return labels


def read_extracted_ids():
    """The IDs of documents whose text was extracted (Status = OK)."""
    ok = set()
    with open(EXTRACTION_LOG, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Status"] == "OK":
                ok.add(row["Doc_Id"])
    return ok


def read_method_results(path):
    """{"LSV-0001": {"personal": "yes", "types": {...}}, ...}"""
    results = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            results[row["Doc_Id"]] = {
                "personal": tidy_yes_no(row["Personal_Data"]),
                "types": tidy_types(row["Indicator_type"]),
            }
    return results


# =========================================================================
# PART 3 - CHOOSE WHICH DOCUMENTS TO SCORE
# =========================================================================

def choose_documents(labels, extracted):
    """Apply the filters one by one and print how many are left after each,
    so you can report this 'document flow' in Chapter 5."""

    chosen = sorted(labels.keys())
    print("Documents in your spreadsheet:     ", len(chosen))

    if SKIP_DUPLICATES:
        kept = []
        for doc_id in chosen:
            if not labels[doc_id]["duplicate"]:
                kept.append(doc_id)
        chosen = kept
        print("  after removing exact duplicates: ", len(chosen))

    kept = []
    for doc_id in chosen:
        if doc_id in extracted:
            kept.append(doc_id)
    chosen = kept
    print("  after keeping readable text only:", len(chosen))

    # A row with no yes/no label cannot be scored.
    kept = []
    for doc_id in chosen:
        if labels[doc_id]["personal"] in ["yes", "no"]:
            kept.append(doc_id)
    chosen = kept
    print("  after removing rows with no label:", len(chosen))

    if USE_SAMPLE:
        if not SAMPLE_FILE.exists():
            raise SystemExit("No sample file yet - run  python make_sample.py  first, "
                             "or set USE_SAMPLE = False.")
        sample = set()
        with open(SAMPLE_FILE, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sample.add(row["Doc_Id"])
        kept = []
        for doc_id in chosen:
            if doc_id in sample:
                kept.append(doc_id)
        chosen = kept
        print("  after keeping the sample only:   ", len(chosen))
    return chosen


# =========================================================================
# PART 4 - COUNT AND SCORE
# =========================================================================

def safe_divide(top, bottom):
    """Like top / bottom, but gives 0 instead of crashing when bottom is 0."""
    if bottom == 0:
        return 0.0
    return top / bottom


def scores(tp, fp, fn, tn):
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    accuracy = safe_divide(tp + tn, tp + fp + fn + tn)
    return precision, recall, f1, accuracy


def compare(truth, predicted):
    """truth and predicted are True/False. Returns 'TP', 'FP', 'FN' or 'TN'."""
    if truth and predicted:
        return "TP"
    if not truth and predicted:
        return "FP"
    if truth and not predicted:
        return "FN"
    return "TN"


def evaluate_method(method_name, results, labels, documents):
    """Score one method. Returns (summary rows, error rows)."""

    summary = []
    errors = []

    # ---- Task 1: does the document contain personal data? (yes/no) ----
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    missing = 0
    for doc_id in documents:
        truth = labels[doc_id]["personal"] == "yes"
        if doc_id in results:
            predicted = results[doc_id]["personal"] == "yes"
            predicted_types = results[doc_id]["types"]
        else:
            predicted = False          # no answer from the method = "no"
            predicted_types = set()
            missing = missing + 1

        outcome = compare(truth, predicted)
        counts[outcome] = counts[outcome] + 1

        if outcome == "FP" or outcome == "FN":
            errors.append({
                "Method": method_name,
                "Doc_Id": doc_id,
                "Error": "False alarm" if outcome == "FP" else "Missed",
                "Label_types": ", ".join(sorted(labels[doc_id]["types"])),
                "Predicted_types": ", ".join(sorted(predicted_types)),
            })

    if missing > 0:
        print("  NOTE:", missing, "documents had no result from", method_name,
              "- counted as 'no'.")

    p, r, f1, acc = scores(counts["TP"], counts["FP"], counts["FN"], counts["TN"])
    summary.append({
        "Method": method_name, "Task": "Personal data (document yes/no)",
        "Documents": len(documents),
        "TP": counts["TP"], "FP": counts["FP"], "FN": counts["FN"], "TN": counts["TN"],
        "Precision": round(p, 3), "Recall": round(r, 3), "F1": round(f1, 3),
        "Accuracy": round(acc, 3),
    })

    # ---- Task 2: each TYPE separately (Name, Email, ...) ----
    # Here the question is: "does this document contain an EMAIL?" etc.
    for kind in TYPES_TO_SCORE:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for doc_id in documents:
            truth = kind in labels[doc_id]["types"]
            predicted = doc_id in results and kind in results[doc_id]["types"]
            outcome = compare(truth, predicted)
            counts[outcome] = counts[outcome] + 1

        # Skip types that neither you nor the method ever marked.
        if counts["TP"] + counts["FP"] + counts["FN"] == 0:
            continue

        p, r, f1, acc = scores(counts["TP"], counts["FP"], counts["FN"], counts["TN"])
        summary.append({
            "Method": method_name, "Task": "Type: " + kind,
            "Documents": len(documents),
            "TP": counts["TP"], "FP": counts["FP"], "FN": counts["FN"], "TN": counts["TN"],
            "Precision": round(p, 3), "Recall": round(r, 3), "F1": round(f1, 3),
            "Accuracy": round(acc, 3),
        })

    return summary, errors


# =========================================================================
# PART 5 - PRINT AND SAVE
# =========================================================================

def print_table(summary):
    print()
    print(f"{'Method':<10} {'Task':<38} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}"
          f" {'Prec':>6} {'Recall':>6} {'F1':>6}")
    print("-" * 88)
    for row in summary:
        print(f"{row['Method']:<10} {row['Task']:<38} {row['TP']:>4} {row['FP']:>4}"
              f" {row['FN']:>4} {row['TN']:>4} {row['Precision']:>6.3f}"
              f" {row['Recall']:>6.3f} {row['F1']:>6.3f}")


def save_csv(path, rows):
    if len(rows) == 0:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    labels = read_labels()
    extracted = read_extracted_ids()
    documents = choose_documents(labels, extracted)

    yes_count = 0
    for doc_id in documents:
        if labels[doc_id]["personal"] == "yes":
            yes_count = yes_count + 1
    print()
    print("Scoring on", len(documents), "documents:", yes_count,
          "labelled 'yes' and", len(documents) - yes_count, "labelled 'no'.")

    all_summary = []
    all_errors = []
    for method_name in METHOD_FILES:
        path = METHOD_FILES[method_name]
        if not path.exists():
            print("(skipping", method_name, "- no results file yet)")
            continue
        results = read_method_results(path)
        summary, errors = evaluate_method(method_name, results, labels, documents)
        all_summary = all_summary + summary
        all_errors = all_errors + errors

    if len(all_summary) == 0:
        print("No method results found. Run rules.py first.")
        return

    print_table(all_summary)
    save_csv(SUMMARY_FILE, all_summary)
    save_csv(ERRORS_FILE, all_errors)
    print()
    print("Saved:", SUMMARY_FILE)
    print("Saved:", ERRORS_FILE)


if __name__ == "__main__":
    main()

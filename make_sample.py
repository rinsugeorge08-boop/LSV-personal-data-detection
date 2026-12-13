"""
make_sample.py  -  choose a fair random sample of documents for the evaluation
==============================================================================

WHY A SAMPLE?
    The LLM needs 1.5-2.5 minutes per document on this laptop, so running it
    on all ~208 documents would take 6-9 hours. As planned in the research
    proposal, the four methods are therefore compared on a sample of about
    50 documents. (rules.py and ner.py are fast, so their results on ALL
    documents can still be reported as extra evidence.)

HOW THE SAMPLE IS CHOSEN (good viva points)
    1. Start from the same documents evaluate.py scores: no exact
       duplicates, readable text, and a yes/no label.
    2. "Stratified" random sampling: the sample keeps the same share of
       "yes" and "no" documents as the full set. Without this, by bad luck
       the sample could contain almost no "yes" documents.
    3. A fixed random seed (42): running this script again gives exactly
       the same sample, so the experiment can be repeated by anyone.
    4. The sample is chosen ONLY from your labels - never from any method's
       results - so no method is favoured.

HOW TO RUN (only once each!)
    python make_sample.py
    -> writes evaluation_sample.csv  (the TEST sample, 50 documents)

    python make_sample.py dev
    -> writes development_sample.csv (the PRACTICE set, 10 documents)
       Chosen from the documents NOT in the test sample. It is used to
       improve the LLM's instructions, so the test sample stays "unseen" -
       like practising on old exam papers instead of the real exam.
"""

import csv
import random
import sys

# Re-use the functions evaluate.py already has for reading your labels,
# so both scripts choose from exactly the same documents.
import evaluate
from evaluate import read_labels, read_extracted_ids, choose_documents


# =========================================================================
# SETTINGS
# =========================================================================

SAMPLE_SIZE = 50
RANDOM_SEED = 42
SAMPLE_FILE = evaluate.SAMPLE_FILE      # the same file evaluate.py and llm.py read

DEV_SIZE = 10
DEV_SEED = 7                            # a different seed for the practice set
DEV_FILE = evaluate.SCRIPT_FOLDER / "development_sample.csv"


def main(practice_set):
    labels = read_labels()
    extracted = read_extracted_ids()

    # Ask evaluate.py for ALL eligible documents (sample switched off here).
    evaluate.USE_SAMPLE = False
    documents = choose_documents(labels, extracted)

    if practice_set:
        # The practice set must NOT overlap with the test sample.
        if not SAMPLE_FILE.exists():
            raise SystemExit("Make the test sample first:  python make_sample.py")
        test_ids = set()
        with open(SAMPLE_FILE, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                test_ids.add(row["Doc_Id"])
        remaining = []
        for doc_id in documents:
            if doc_id not in test_ids:
                remaining.append(doc_id)
        documents = remaining
        print("  not in the test sample:          ", len(documents))
        size = DEV_SIZE
        seed = DEV_SEED
        output = DEV_FILE
    else:
        size = SAMPLE_SIZE
        seed = RANDOM_SEED
        output = SAMPLE_FILE

    # Split them into the two groups.
    yes_docs = []
    no_docs = []
    for doc_id in documents:
        if labels[doc_id]["personal"] == "yes":
            yes_docs.append(doc_id)
        else:
            no_docs.append(doc_id)

    # How many "yes" documents should the sample have, to keep the same share?
    share_yes = len(yes_docs) / len(documents)
    how_many_yes = round(size * share_yes)
    how_many_no = size - how_many_yes

    # Draw at random - but always the same "random" thanks to the seed.
    random.seed(seed)
    sample = random.sample(yes_docs, how_many_yes) + random.sample(no_docs, how_many_no)
    sample.sort()

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Doc_Id"])
        for doc_id in sample:
            writer.writerow([doc_id])

    print()
    print("Eligible documents:", len(documents),
          "(" + str(len(yes_docs)) + " yes,", str(len(no_docs)) + " no)")
    print("Sample:", len(sample), "documents (" + str(how_many_yes) + " yes,",
          str(how_many_no) + " no), random seed", seed)
    print("Saved to", output)


if __name__ == "__main__":
    # "python make_sample.py dev" -> practice set; otherwise the test sample
    main(practice_set=(len(sys.argv) >= 2 and sys.argv[1] == "dev"))

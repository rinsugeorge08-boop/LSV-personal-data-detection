"""
llm.py  -  METHOD 3 of 4: a local Large Language Model (Gemma) reads each document
==================================================================================

THE IDEA IN ONE SENTENCE
    We give the beginning of each document to Gemma (running on this laptop
    through Ollama) together with clear instructions, and ask it:
    "Does this contain personal data about a private person? Which kinds?"

HOW IS THIS DIFFERENT FROM RULES AND NER?
    rules.py   looks for SHAPES (an email looks like x@y.fi)
    ner.py     recognises NAMES, but cannot judge them
    llm.py     reads the text as a whole and can use CONTEXT:
               "Maija Virtanen, toiminnanjohtaja" in a public annual report
               is different from "Maija Virtanen, palkka 3200 €" in a payroll list.
    The price: it is much slower, and it can be wrong in surprising ways
    (it may "imagine" things that are not there - called hallucination).

WHY "LOCAL"?
    Ollama runs the model on this laptop. Nothing is sent to the internet,
    so the documents stay at LSV, as promised in the ethics section.

HOW WE MAKE IT RELIABLE (good viva points)
    1. temperature = 0 and a fixed seed -> the same document always gets
       the same answer (your pilot showed 5 of 5 identical answers).
    2. "Structured output": Ollama forces the answer into a fixed form
       (JSON), and only allowed words can be used ("yes" / "no", and
       types from a fixed list). So the answer can always be read by code.
    3. The model gets the SAME definition of personal data that you used
       when labelling (see DEFINITION below), so it is judged fairly.
    4. Only the first MAX_CHARACTERS of each document are read, so long
       documents don't overflow the model's memory. This is a limitation
       to mention in the thesis.

PRIVACY
    The model is NOT asked to repeat names or numbers, and nothing from
    the document text is saved - only yes/no, the types, and timing.

BEFORE THE FIRST RUN
    1. Ollama must be running (the llama icon near the clock, or open the
       Ollama app).
    2. Install the "requests" tool once:   python -m pip install requests

HOW TO RUN
    python llm.py test     -> checks Ollama works and tries made-up sentences
    python llm.py dev      -> the PRACTICE set (development_sample.csv), then
                              shows how the answers compare with your labels
    python llm.py run      -> the TEST sample (evaluation_sample.csv)
                              -> results_llm.csv (v1) or results_llm_v2.csv (v2)

    The run takes a long time (maybe 1-4 hours). If it stops (laptop goes
    to sleep, you close it), just run it again: it CONTINUES where it
    stopped, because finished documents are saved one by one.
"""

import csv
import json
import sys
import time
from pathlib import Path

import requests     # sends messages to Ollama


# =========================================================================
# SETTINGS
# =========================================================================

SCRIPT_FOLDER = Path(__file__).parent
INPUT_FOLDER = SCRIPT_FOLDER / "extracted_text"

# Which version of the instructions (prompt) to use:
#   "v1" = first version: the model ticks data types from a list, then says yes/no.
#          Result on the sample: it said "yes" to 47 of 50 documents (over-flagging).
#   "v2" = second version: one simple yes/no question about PRIVATE persons,
#          with four made-up worked examples. Developed on a separate
#          practice set (development_sample.csv), never on the test sample.
PROMPT_VERSION = "v2"

# Each version writes its own file, so v1 results are never overwritten.
if PROMPT_VERSION == "v1":
    OUTPUT_FILE = SCRIPT_FOLDER / "results_llm.csv"
else:
    OUTPUT_FILE = SCRIPT_FOLDER / ("results_llm_" + PROMPT_VERSION + ".csv")

# Run only on the evaluation sample (made by make_sample.py)?
# True = about 50 documents (~1.5 hours), False = all documents (~6-9 hours)
USE_SAMPLE = True
SAMPLE_FILE = SCRIPT_FOLDER / "evaluation_sample.csv"

# The practice set for improving the prompt (made by: python make_sample.py dev)
DEV_SAMPLE_FILE = SCRIPT_FOLDER / "development_sample.csv"
DEV_OUTPUT_FILE = SCRIPT_FOLDER / ("results_llm_" + PROMPT_VERSION + "_dev.csv")

OLLAMA_URL = "http://localhost:11434/api/generate"   # Ollama's address on this laptop
# Chosen after testing on made-up examples: gemma3:1b answered "no" to clear
# "yes" cases and once got stuck; gemma3:4b got 3 of 4 right (about 45 s each).
MODEL = "gemma3:4b"

MAX_CHARACTERS = 4000        # how much of each document the model reads
CONTEXT_SIZE = 4096          # the model's "working memory", in tokens
TEMPERATURE = 0              # 0 = no randomness -> repeatable answers
SEED = 42                    # fixed starting point for the random generator
TIMEOUT_SECONDS = 600        # give up on one document after 10 minutes
MAX_ANSWER_TOKENS = 150      # the answer form needs ~60; this stops a model that
                             # gets stuck repeating itself (seen with gemma3:1b)

# The kinds of personal data the model may choose from.
# (Fixed list = the model cannot invent new categories.)
ALLOWED_TYPES = [
    "Name", "Email", "Phone number", "Personal identity code",
    "Date of birth", "Bank detail", "Salary information",
    "Health information", "Other",
]

# THE DEFINITION - this must say the same as your Label Guide.
# If you change your labelling rules, change this text too.
DEFINITION = """
Personal data means information about an identifiable PRIVATE person, for example:
- names of private persons (e.g. participants, applicants, employees in internal documents)
- a private person's email address, phone number or home address
- personal identity codes (henkilötunnus) and dates of birth
- a private person's bank account, salary or other financial details
- health information or other sensitive information about a person

The following do NOT count as personal data:
- contact details of an organisation (info@..., office phone, organisation bank account, business ID)
- names of public figures, or names of staff and authors appearing in public material
  such as brochures, published reports, newsletters and reference lists
"""


# =========================================================================
# PART 1 - THE INSTRUCTIONS (the "prompt")
# =========================================================================

def build_prompt(document_text):
    return f"""You are helping a small non-profit organisation check its archive for personal data (GDPR).

{DEFINITION}
Read the document below. It may be in Finnish or English.
Answer in this order:
1. types: first list every kind of personal data you can find (an empty list if none)
2. personal_data: then answer "yes" if you listed any type, otherwise "no"

Do not repeat any names, numbers or other personal details in your answer.

DOCUMENT:
\"\"\"
{document_text}
\"\"\"
"""


# The fixed answer form (a "JSON schema"). Ollama makes the model fill
# in exactly this form - nothing more, nothing less.
# "types" comes FIRST on purpose: the model writes its answer word by
# word, so it first lists the evidence and only then decides yes/no -
# like showing your working before giving the result. Small models
# answer more consistently this way.
ANSWER_FORM = {
    "type": "object",
    "properties": {
        "types": {"type": "array", "items": {"type": "string", "enum": ALLOWED_TYPES}},
        "personal_data": {"type": "string", "enum": ["yes", "no"]},
    },
    "required": ["types", "personal_data"],
}


# -------------------------------------------------------------------------
# VERSION 2 of the instructions
#
# What went wrong with v1: shown a list of 9 data types, the small model
# "ticked" most of them (bank details and dates of birth in 46 of 50
# documents) and so answered "yes" almost always.
#
# What v2 changes:
#   1. ONE question only (yes/no) - no list of types to tick.
#      (The types come from rules.py and ner.py anyway.)
#   2. The question is about PRIVATE persons, and lists the typical
#      "no" cases from the Label Guide (public material, organisation
#      contacts, blank forms).
#   3. Four short made-up WORKED EXAMPLES ("few-shot prompting"):
#      small models copy the pattern of examples much better than they
#      follow abstract rules.
# -------------------------------------------------------------------------

def build_prompt_v2(document_text):
    return f"""You check documents from a small Finnish non-profit organisation for GDPR.

QUESTION: Does this document contain personal data about a PRIVATE person?

Answer "yes" only if a private individual can be identified AND the document
contains information about them, for example:
- an applicant, participant, volunteer, member or employee named in an internal
  document (application, contract, minutes, CV, list of people, payroll)
- a private person's own email, phone number, home address, identity code or date of birth
- a person's salary, bank account, health or other sensitive details

Answer "no" when:
- the only people named are staff, board members, speakers or authors in PUBLIC
  material (annual reports, brochures, newsletters, articles, presentations)
- the only contact details belong to the organisation (info@..., office phone,
  the organisation's own bank account, business ID)
- a form or instruction only ASKS for personal data but contains no actual values
- no person is mentioned at all (budgets, plans, general texts)

EXAMPLES
Document: "Vuosikertomus 2019. Toiminnanjohtaja Maija Mäkelä kiittää kaikkia tukijoita. Lisätietoja: toimisto@yhdistys.fi"
Answer: no
Document: "Vapaaehtoisen hakemus. Nimi: Juha Laine, puh. 044 555 1234, syntymäaika 3.5.1991."
Answer: yes
Document: "Newsletter: our project coordinator Sarah Brown visited the partner school in Arusha."
Answer: no
Document: "Hallituksen kokous. Päätettiin myöntää jäsen Kaisa Rantaselle tukea sairauskulujen vuoksi."
Answer: yes

Now read the document below. It may be in Finnish or English.
Answer only "yes" or "no". Do not repeat any personal details.

DOCUMENT:
\"\"\"
{document_text}
\"\"\"
"""


ANSWER_FORM_V2 = {
    "type": "object",
    "properties": {
        "personal_data": {"type": "string", "enum": ["yes", "no"]},
    },
    "required": ["personal_data"],
}


# =========================================================================
# PART 2 - ASK OLLAMA
# =========================================================================

def ask_model(document_text):
    """Send one document to Gemma. Returns (answer dictionary, seconds taken).
    Example answer: {"personal_data": "yes", "types": ["Name", "Email"]}"""

    if PROMPT_VERSION == "v1":
        prompt = build_prompt(document_text)
        form = ANSWER_FORM
    else:
        prompt = build_prompt_v2(document_text)
        form = ANSWER_FORM_V2

    message = {
        "model": MODEL,
        "prompt": prompt,
        "format": form,            # force the fixed answer form
        "stream": False,           # wait for the whole answer at once
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_ctx": CONTEXT_SIZE,
            "num_predict": MAX_ANSWER_TOKENS,   # maximum length of the answer
        },
    }

    start = time.time()
    reply = requests.post(OLLAMA_URL, json=message, timeout=TIMEOUT_SECONDS)
    reply.raise_for_status()                  # stop if Ollama reported an error
    seconds = time.time() - start

    answer_text = reply.json()["response"]    # the model's answer, as text
    answer = json.loads(answer_text)          # text -> Python dictionary
    return answer, seconds


def clean_answer(answer):
    """Make sure the answer only contains allowed values."""
    personal = str(answer.get("personal_data", "")).strip().lower()
    if personal not in ["yes", "no"]:
        personal = "no"

    types = []
    for kind in answer.get("types", []):
        if kind in ALLOWED_TYPES and kind not in types:
            types.append(kind)

    # If the model says "no" but lists types (or "yes" with none),
    # we trust the yes/no answer and keep the types only with "yes".
    if personal == "no":
        types = []
    return personal, types


# =========================================================================
# PART 3 - PROCESS ONE DOCUMENT
# =========================================================================

def process_document(doc_id, text):
    """Returns one row for the results file."""

    shortened = text[:MAX_CHARACTERS]
    row = {
        "Doc_Id": doc_id,
        "Personal_Data": "no",
        "Indicator_type": "",
        "Evidence_Location": "First " + str(min(len(text), MAX_CHARACTERS)) + " characters",
        "Characters_read": len(shortened),
        "Truncated": "yes" if len(text) > MAX_CHARACTERS else "no",
        "Seconds": 0,
        "Model": MODEL,
        "Prompt_version": PROMPT_VERSION,
        "Status": "",
    }

    # Try twice: very occasionally a small model gives a broken answer.
    for attempt in [1, 2]:
        try:
            answer, seconds = ask_model(shortened)
            personal, types = clean_answer(answer)
            row["Personal_Data"] = personal
            row["Indicator_type"] = ", ".join(types)
            row["Seconds"] = round(seconds, 1)
            row["Status"] = "OK"
            return row
        except requests.exceptions.ConnectionError:
            row["Status"] = "Error: cannot reach Ollama - is it running?"
            return row
        except Exception as problem:
            row["Status"] = "Error: " + str(problem)[:100]
    return row


# =========================================================================
# PART 4 - QUICK TEST ON MADE-UP SENTENCES
# =========================================================================

TEST_CASES = [
    ("Hakemus. Hakija: Matti Virtanen, puh. 040 123 4567, matti.virtanen@example.fi. "
     "Palkkatoive 3200 euroa kuukaudessa.", "yes"),
    ("Kokouksen pöytäkirja. Läsnä: Liisa Korhonen (pj), Pekka Nieminen (siht.). "
     "Hallitus käsitteli jäsenen Anna Mäkisen sairauslomaa.", "yes"),
    ("Annual report 2021. The organisation ran three projects in Tanzania. "
     "Contact: info@example.org, tel. 09 123 4567.", "no"),
    ("Talousarvio 2022: henkilöstökulut 45 000 €, matkakulut 8 000 €, "
     "toimistokulut 3 500 €.", "no"),
]


def run_tests():
    print("Model:", MODEL)
    correct = 0
    for sentence, expected in TEST_CASES:
        row = process_document("TEST", sentence)
        if row["Status"] != "OK":
            print("PROBLEM:", row["Status"])
            return
        ok = row["Personal_Data"] == expected
        if ok:
            correct = correct + 1
        print("OK   " if ok else "WRONG", "| expected:", expected,
              "| model said:", row["Personal_Data"], row["Indicator_type"] or "",
              "|", row["Seconds"], "s |", sentence[:60] + "...")
    print()
    print(correct, "of", len(TEST_CASES), "examples answered as expected.")
    print("(An LLM can make mistakes even on simple examples - that is part of what we measure.)")


# =========================================================================
# PART 5 - RUN ON ALL DOCUMENTS (and continue after an interruption)
# =========================================================================

COLUMNS = ["Doc_Id", "Personal_Data", "Indicator_type", "Evidence_Location",
           "Characters_read", "Truncated", "Seconds", "Model", "Prompt_version", "Status"]


def already_done(output_file):
    """IDs that already have a successful answer in the results file."""
    done = set()
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Status"] == "OK":
                    done.add(row["Doc_Id"])
    return done


def read_id_list(sample_file):
    """Read a list of Doc_Ids (evaluation_sample.csv or development_sample.csv)."""
    ids = set()
    with open(sample_file, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.add(row["Doc_Id"])
    return ids


def run_folder(sample_file, output_file):
    """Run the model on the documents listed in sample_file
    (or on all documents if sample_file is None)."""

    files = sorted(Path(INPUT_FOLDER).glob("*.txt"))
    if len(files) == 0:
        print("No .txt files found in", INPUT_FOLDER)
        return

    if sample_file is not None:
        if not sample_file.exists():
            print("Missing", sample_file.name, "- run  python make_sample.py  first.")
            return
        sample = read_id_list(sample_file)
        in_sample = []
        for file in files:
            if file.stem in sample:
                in_sample.append(file)
        files = in_sample
        print("Using", sample_file.name + ":", len(files), "documents.")

    done = already_done(output_file)
    todo = []
    for file in files:
        if file.stem not in done:
            todo.append(file)
    print("Model:", MODEL, "| prompt", PROMPT_VERSION, "|", len(done),
          "already done,", len(todo), "to do.")

    # Keep the successful rows from earlier runs, then add new ones.
    kept_rows = []
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Status"] == "OK":
                    kept_rows.append(row)

    with open(output_file, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(kept_rows)
        out.flush()

        total_seconds = 0
        for number, file in enumerate(todo, start=1):
            text = file.read_text(encoding="utf-8", errors="replace")
            row = process_document(file.stem, text)
            writer.writerow(row)
            out.flush()                       # save NOW, in case the run stops

            total_seconds = total_seconds + row["Seconds"]
            average = total_seconds / number
            minutes_left = round(average * (len(todo) - number) / 60)
            print(f"[{number}/{len(todo)}] {row['Doc_Id']} | {row['Personal_Data']:<3}"
                  f" | {row['Seconds']:>5} s | about {minutes_left} min left | {row['Status']}")

            if "cannot reach Ollama" in row["Status"]:
                print("Stopping: start Ollama and run this again - it will continue.")
                return

    print()
    print("Done. Results saved to", output_file)


# =========================================================================
# PART 6 - CHECK THE PRACTICE SET AGAINST YOUR LABELS
# Only used with the practice set ("dev"), to see if the prompt works
# before running it on the real test sample.
# =========================================================================

def compare_with_labels(sample_file, output_file):
    import evaluate                    # re-use evaluate.py to read your labels
    labels = evaluate.read_labels()
    ids = read_id_list(sample_file)

    answers = {}
    with open(output_file, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            answers[row["Doc_Id"]] = row["Personal_Data"]

    print()
    print("PRACTICE SET: model answer vs your label")
    correct = 0
    said_yes = 0
    for doc_id in sorted(ids):
        label = labels.get(doc_id, {}).get("personal", "?")
        answer = answers.get(doc_id, "?")
        if answer == label:
            correct = correct + 1
        if answer == "yes":
            said_yes = said_yes + 1
        print("OK   " if answer == label else "WRONG", "|", doc_id,
              "| label:", label, "| model:", answer)
    print()
    print(correct, "of", len(ids), "match your labels. Model said 'yes'", said_yes, "times.")


# =========================================================================
# START HERE
# =========================================================================

if __name__ == "__main__":
    # Optional third word = which model to use, e.g.
    #     python llm.py test gemma3:4b
    # Without it, the MODEL setting above is used.
    if len(sys.argv) >= 3:
        MODEL = sys.argv[2]
        name = "results_llm_" + PROMPT_VERSION + "_" + MODEL.replace(":", "_")
        OUTPUT_FILE = SCRIPT_FOLDER / (name + ".csv")
        DEV_OUTPUT_FILE = SCRIPT_FOLDER / (name + "_dev.csv")

    if len(sys.argv) < 2:
        print("Please add a word: python llm.py test | dev | run   (optionally a model name)")
    elif sys.argv[1] == "test":
        run_tests()
    elif sys.argv[1] == "dev":
        # The PRACTICE set: used to improve the prompt.
        run_folder(DEV_SAMPLE_FILE, DEV_OUTPUT_FILE)
        if DEV_OUTPUT_FILE.exists():
            compare_with_labels(DEV_SAMPLE_FILE, DEV_OUTPUT_FILE)
    elif sys.argv[1] == "run":
        # The TEST sample (or all documents if USE_SAMPLE = False).
        if USE_SAMPLE:
            run_folder(SAMPLE_FILE, OUTPUT_FILE)
        else:
            run_folder(None, OUTPUT_FILE)
    else:
        print("Unknown word:", sys.argv[1], "- use test, dev or run")

"""
ner.py  -  METHOD 2 of 4: Named Entity Recognition (NER) - finding NAMES
========================================================================

THE IDEA IN ONE SENTENCE
    A pre-trained language model reads each sentence and marks the words
    that are names of PEOPLE - something fixed rules (rules.py) cannot do,
    because names have no fixed shape.

HOW IS THIS DIFFERENT FROM RULES?
    rules.py     follows instructions a person wrote ("6 digits, a dash...")
    ner.py       uses a MODEL that LEARNED what names look like from
                 thousands of example sentences where people had marked
                 the names by hand. It looks at the word AND its
                 neighbours: in "Matti Virtanen kertoi..." it learned that
                 two capitalised words before a verb like "kertoi" (told)
                 are very often a person.

THE TOOL
    spaCy - a free, widely used Python library for language processing.
    It runs completely on this laptop (no internet, no cloud), so the
    documents never leave the computer.
    Two small models are used:
        fi_core_news_sm   for Finnish text
        en_core_web_sm    for English text
    The model marks many kinds of "entities" (places, organisations,
    dates...). We only keep the kind called PERSON.

WHAT IT CANNOT DO (good for the viva)
    - It is a statistical model, so it makes mistakes in BOTH directions:
      it can miss a name, and it can mark a non-name ("Kiitos") as a name.
    - It does not know WHOSE name it is or whether it matters: a famous
      author in a reference list counts the same as a private person.
    - It cannot find emails, ID numbers, signatures or photos.
      (Emails and IDs are rules.py's job; context is llm.py's job.)

PRIVACY
    Like rules.py, the results file only stores HOW MANY names were found
    and ON WHICH PAGE - never the names themselves.

BEFORE THE FIRST RUN, install spaCy and the two models (once):
    python -m pip install spacy
    python -m spacy download fi_core_news_sm
    python -m spacy download en_core_web_sm

HOW TO RUN
    python ner.py test     -> tries the models on made-up sentences
    python ner.py run      -> all .txt files -> results_ner.csv
    python ner.py show     -> same, and prints found names partly hidden
                              (M**** V*******) on screen only
"""

import csv
import sys
from pathlib import Path

import spacy


# =========================================================================
# SETTINGS
# =========================================================================

SCRIPT_FOLDER = Path(__file__).parent
INPUT_FOLDER = SCRIPT_FOLDER / "extracted_text"
OUTPUT_FILE = SCRIPT_FOLDER / "results_ner.csv"

FINNISH_MODEL = "fi_core_news_sm"
ENGLISH_MODEL = "en_core_web_sm"

# How many words must a name have to be counted?
#   1 = accept everything the model calls a person ("Maija", "Virtanen")
#   2 = only full names ("Maija Virtanen") - fewer false alarms,
#       but misses documents that mention only a first name.
# The thesis tests NER "as it comes", so the default is 1.
MIN_NAME_WORDS = 1

PAGE_BREAK = "\f"


# =========================================================================
# PART 1 - LOAD THE TWO LANGUAGE MODELS
# =========================================================================

def load_model(name):
    """Load one spaCy model and switch off the parts we don't need
    (grammar analysis etc.), which makes it several times faster.
    We keep only 'tok2vec' (turns words into numbers the model can use)
    and 'ner' (finds the names)."""
    model = spacy.load(name)
    not_needed = []
    for part in model.pipe_names:
        if part not in ["tok2vec", "ner"]:
            not_needed.append(part)
    model.disable_pipes(*not_needed)
    model.max_length = 2_000_000        # allow long documents
    return model


# =========================================================================
# PART 2 - IS THIS PAGE FINNISH OR ENGLISH?
#
# A simple trick: count very common little words of each language.
# The language with more of them wins. Ties go to Finnish, because most
# LSV documents are Finnish.
# =========================================================================

FINNISH_WORDS = {"ja", "on", "ei", "että", "se", "tai", "joka", "kuin",
                 "oli", "myös", "ovat", "sekä", "tämä", "kanssa", "mutta",
                 "jos", "niin", "vuonna", "hallitus", "kokous"}
ENGLISH_WORDS = {"the", "and", "of", "to", "is", "in", "for", "that",
                 "with", "are", "was", "this", "on", "by", "from", "be",
                 "it", "as", "we", "our"}


def guess_language(text):
    finnish = 0
    english = 0
    for word in text.lower().split():
        word = word.strip(".,:;!?()\"'")       # remove punctuation around words
        if word in FINNISH_WORDS:
            finnish = finnish + 1
        if word in ENGLISH_WORDS:
            english = english + 1
    if english > finnish:
        return "en"
    return "fi"


# =========================================================================
# PART 3 - FIND NAMES IN ONE DOCUMENT
# =========================================================================

def find_names(text, models):
    """Returns a list of findings, e.g.
    [{"name": "Matti Virtanen", "page": 1, "language": "fi"}, ...]
    The document is processed one page at a time, so we know the page
    number, and each page can be in a different language."""

    findings = []
    pages = text.split(PAGE_BREAK)

    for page_number in range(len(pages)):
        page_text = pages[page_number]
        if page_text.strip() == "":
            continue                             # empty page - skip

        language = guess_language(page_text)
        model = models[language]
        result = model(page_text)                # the model reads the page

        # result.ents = all "entities" the model marked on this page
        for entity in result.ents:
            if entity.label_ != "PERSON":        # keep people only
                continue
            name = " ".join(entity.text.split())  # tidy spaces / line breaks
            if not looks_like_a_name(name):
                continue
            findings.append({"name": name, "page": page_number + 1,
                             "language": language})
    return findings


def looks_like_a_name(name):
    """A few very simple sanity checks on what the model returned.
    These remove obvious junk (single letters, numbers), not real names."""
    if len(name) < 3:                            # "A", "Mr"
        return False
    if not any(char.isalpha() for char in name):  # "1234"
        return False
    if any(char.isdigit() for char in name):     # "Room 12"
        return False
    if len(name.split()) < MIN_NAME_WORDS:
        return False
    return True


# =========================================================================
# PART 4 - SUMMARISE ONE DOCUMENT (counts and pages only)
# The columns match rules.py, so evaluate.py can read both the same way.
# =========================================================================

def summarise(doc_id, text, models):
    findings = find_names(text, models)

    # How many DIFFERENT names? ("Matti Virtanen" 5 times counts as 1)
    different_names = []
    for f in findings:
        if f["name"] not in different_names:
            different_names.append(f["name"])

    pages = []
    for f in findings:
        if f["page"] not in pages:
            pages.append(f["page"])
    pages.sort()

    if len(findings) == 0:
        location = "No indicators found"
    elif PAGE_BREAK in text:
        location = ", ".join("Page " + str(p) for p in pages)
    else:
        location = "Whole text"

    # Which language did most pages have? (for reporting)
    languages = []
    for page_text in text.split(PAGE_BREAK):
        if page_text.strip() != "":
            languages.append(guess_language(page_text))
    main_language = "fi"
    if languages.count("en") > languages.count("fi"):
        main_language = "en"

    row = {
        "Doc_Id": doc_id,
        "Personal_Data": "yes" if len(findings) > 0 else "no",
        "Indicator_type": "Name" if len(findings) > 0 else "",
        "Evidence_Location": location,
        "Characters_read": len(text),
        "count_Name_mentions": len(findings),
        "count_Different_names": len(different_names),
        "Language_guess": main_language,
    }
    return row, findings


def hide(name):
    """'Matti Virtanen' -> 'M**** V******'  (screen only)"""
    hidden_words = []
    for word in name.split():
        hidden_words.append(word[0] + "*" * (len(word) - 1))
    return " ".join(hidden_words)


# =========================================================================
# PART 5 - EXAMPLES ON MADE-UP SENTENCES
#
# NER is a statistical model, not a set of rules, so unlike rules.py it
# is NOT expected to get every example right. These examples show how it
# behaves - including its typical mistakes, which you can discuss in the
# thesis.
# =========================================================================

TEST_CASES = [
    # (sentence, should it find a name?)
    ("Kokoukseen osallistuivat Matti Virtanen ja Liisa Korhonen.", True),
    ("Puheenjohtajana toimi Anna Mäkinen.", True),
    ("Hakemuksen allekirjoitti toiminnanjohtaja Pekka Nieminen.", True),
    ("The report was written by John Smith and Mary Jones.", True),
    ("Please contact Sarah Williams for more information.", True),
    ("Kokous pidettiin Helsingissä toimiston tiloissa.", False),
    ("Hallitus hyväksyi talousarvion vuodelle 2021.", False),
    ("The project was funded by the Ministry for Foreign Affairs.", False),
    ("The meeting was held in Dar es Salaam in March.", False),
]


def run_tests(models):
    correct = 0
    for sentence, should_find in TEST_CASES:
        findings = find_names(sentence, models)
        found = len(findings) > 0
        names = []
        for f in findings:
            names.append(f["name"])

        if found == should_find:
            correct = correct + 1
            result = "OK   "
        else:
            result = "WRONG"
        print(result, "| expected name:", "yes" if should_find else "no ",
              "| found:", names or "nothing", "|", sentence)

    print()
    print(correct, "of", len(TEST_CASES), "examples handled correctly.")
    print("(NER is a learned model - a few mistakes here are normal.)")


# =========================================================================
# PART 6 - RUN ON ALL DOCUMENTS
# =========================================================================

def run_folder(models, show_names):
    files = sorted(Path(INPUT_FOLDER).glob("*.txt"))
    if len(files) == 0:
        print("No .txt files found in", INPUT_FOLDER)
        return

    rows = []
    for number, file in enumerate(files, start=1):
        text = file.read_text(encoding="utf-8", errors="replace")
        row, findings = summarise(file.stem, text, models)
        rows.append(row)
        print(f"[{number}/{len(files)}]", row["Doc_Id"], "| names:",
              row["count_Different_names"], "| language:", row["Language_guess"])

        if show_names:                       # screen only, never saved
            shown = []
            for f in findings:
                if f["name"] not in shown:
                    shown.append(f["name"])
                    print("      page", f["page"], "|", hide(f["name"]))

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    flagged = 0
    for row in rows:
        if row["Personal_Data"] == "yes":
            flagged = flagged + 1
    print()
    print("Done:", len(rows), "documents,", flagged, "with at least one name.")
    print("Results saved to", OUTPUT_FILE)


# =========================================================================
# START HERE
# =========================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ["test", "run", "show"]:
        print("Please add a word: python ner.py test | run | show")
    else:
        print("Loading language models (takes a few seconds)...")
        models = {"fi": load_model(FINNISH_MODEL), "en": load_model(ENGLISH_MODEL)}
        if sys.argv[1] == "test":
            run_tests(models)
        elif sys.argv[1] == "run":
            run_folder(models, show_names=False)
        else:
            run_folder(models, show_names=True)

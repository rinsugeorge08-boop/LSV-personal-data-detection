"""
rules.py  -  METHOD 1 of 4: the rule-based personal-data detector
=================================================================

THE IDEA IN ONE SENTENCE
    Some personal data always has the same SHAPE, so we can find it by
    looking for that shape - no artificial intelligence needed.

    Examples of shapes:
        an email address        something@something.fi
        a Finnish ID number     131052-308T
        a bank account (IBAN)   FI21 1234 5600 0007 85

WHAT IT CANNOT DO
    It does not understand meaning. It cannot find people's NAMES,
    signatures or photos, because those have no fixed shape.
    That is the job of ner.py (Method 2) and llm.py (Method 3).

PRIVACY
    The results file only says WHAT KIND of data was found, HOW MANY times
    and ON WHICH PAGE. The actual email address or ID number is never saved.
    (This is GDPR "data minimisation" - see thesis section 5.8.)

HOW TO RUN (type these in the terminal, in this folder)
    python rules.py test     -> checks the detectors on made-up examples
    python rules.py run      -> reads every .txt file in INPUT_FOLDER and
                                writes one result row per document
    python rules.py show     -> same as "run", but also prints the matches
                                on screen, partly hidden (j***@lsv.fi),
                                so you can check mistakes. Never saved.
"""

# "import" loads ready-made toolboxes that come with Python.
import csv                 # for writing the results spreadsheet (.csv)
import re                  # "regular expressions" = shape descriptions
import sys                 # lets us read the word typed after "python rules.py"
from datetime import date  # for checking that a date is real
from pathlib import Path   # for finding files in a folder


# =========================================================================
# SETTINGS - the only part you normally need to change
# =========================================================================

# The folder this script is saved in (C:\LSV\Pipeline). The other files
# are found from here, so it works wherever the terminal happens to be.
SCRIPT_FOLDER = Path(__file__).parent

INPUT_FOLDER = SCRIPT_FOLDER / "extracted_text"     # one .txt file per document
OUTPUT_FILE = SCRIPT_FOLDER / "results_rules.csv"   # where the results are written

# Which kinds of finding mean "this document contains PERSONAL data"?
#   True  = it is about a person            -> counts as personal data
#   False = it belongs to an organisation   -> reported, but NOT personal
#
# Why are bank details and business IDs False?
#   In LSV's documents they are almost always the ORGANISATION's own
#   bank account or business ID, not a private person's.
#   This is a decision you can defend in the viva - and change if needed.
COUNTS_AS_PERSONAL = {
    "Email": True,
    "Phone number": True,
    "Personal identity code": True,
    "Date of birth": True,
    "Bank detail": False,
    "Business ID": False,
    "Organisation email": False,
}

# Shared mailboxes (info@..., toimisto@...) belong to an organisation,
# not to one person, so they are counted separately.
SHARED_MAILBOX_NAMES = [
    "info", "toimisto", "office", "contact", "admin", "noreply", "no-reply",
    "kirjaamo", "registry", "asiakaspalvelu", "support", "palaute",
    "feedback", "hallinto", "posti", "webmaster", "sales", "myynti",
    "rekry", "jobs",
]


# =========================================================================
# PART 1 - THE SHAPES (regular expressions)
#
# A regular expression is a small "shape description" for text.
# The most common symbols:
#     \d       any digit 0-9
#     \d{6}    exactly six digits
#     [A-Z]    any capital letter
#     +        "one or more of the thing before me"
#     ?        "the thing before me is optional"
#     \s       a space
#     \b       a word edge (start or end of a word)
#     |        "or"
# =========================================================================

# Email: letters/dots before the @, then a domain such as lsv.fi.
# Some people write (at) or [at] instead of @ to fool spam robots.
EMAIL_SHAPE = re.compile(
    r"\b[A-Za-z0-9._%+-]+"          # the part before @   (maija.meikalainen)
    r"\s?(?:@|\(at\)|\[at\])\s?"    # @  or  (at)  or  [at]
    r"[A-Za-z0-9-]+"                # domain name         (example)
    r"(?:\.[A-Za-z0-9-]+)*"         # optional sub-parts  (.mail)
    r"\.[A-Za-z]{2,}\b",            # ending              (.fi / .com)
    re.IGNORECASE,                  # treat capital and small letters the same
)

# Phone numbers come in two common forms:
#   international:  +358 40 123 4567
#   Finnish local:  040 123 4567   or   09-1234 567
# The (?<![\w+]) at the start means "not glued to a letter or digit before me",
# and (?![\w]) at the end means "not glued to a letter or digit after me".
# This stops us finding a "phone number" in the middle of a longer number.
PHONE_SHAPE = re.compile(
    r"(?<![\w+])(?:"
    r"\+\d{1,3}[\s-]?\(?0?\d{1,4}\)?(?:[\s-]?\d{2,4}){2,4}"   # international
    r"|"
    r"0\d{1,2}[\s-]?\d{3,4}[\s-]?\d{2,4}(?:[\s-]?\d{1,3})?"   # Finnish local
    r")(?![\w])"
)

# Finnish personal identity code (henkilötunnus), e.g. 131052-308T
#   131052  = birth date 13.10.52
#   -       = century sign (- means 1900s, A means 2000s, + means 1800s;
#             since 2023 also Y X W V U and B C D E F are allowed)
#   308     = personal number
#   T       = check character (calculated from the other numbers)
PERSONAL_ID_SHAPE = re.compile(r"\b\d{6}[-+A-FYXWVU]\d{3}[0-9A-Y]\b")

# Finnish business ID (Y-tunnus), e.g. 0737546-2  (7 digits, dash, 1 digit)
BUSINESS_ID_SHAPE = re.compile(r"\b\d{7}-\d\b")

# Bank account number (IBAN), e.g. FI21 1234 5600 0007 85
#   2 letters (country) + 2 digits (check) + groups of 4 letters/digits
IBAN_SHAPE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?\b")

# Date of birth: only when a date comes right after words like
# "syntymäaika" or "date of birth". A date alone (12.03.2021) is
# usually a meeting date, so we do NOT treat every date as personal.
DATE_OF_BIRTH_SHAPE = re.compile(
    r"(?:syntym[äa]aika|syntynyt|s\.\s?aika|date of birth|d\.?o\.?b\.?|born)"
    r"[\s:,-]{0,5}"                              # some space or : between
    r"\d{1,2}[./-]\s?\d{1,2}[./-]\s?(?:19|20)\d{2}",   # 13.10.1952
    re.IGNORECASE,
)


# =========================================================================
# PART 2 - CHECK DIGITS
#
# Finnish ID numbers, business IDs and IBANs have a built-in "check":
# their last character is CALCULATED from the other characters.
# A random number (a budget figure, a typo) almost never passes the check.
# This is how the rules avoid many false alarms.
# =========================================================================

def is_real_personal_id(code):
    """Check a Finnish ID like '131052-308T'. Returns True or False."""

    # Cut the code into its parts by position (counting starts at 0).
    day = int(code[0:2])           # "13" -> 13
    month = int(code[2:4])         # "10" -> 10
    year = int(code[4:6])          # "52" -> 52
    century_sign = code[6]         # "-"
    personal_number = code[7:10]   # "308"
    check_char = code[10]          # "T"

    # Step 1: turn the century sign into a century.
    if century_sign == "+":
        century = 1800
    elif century_sign in "-YXWVU":
        century = 1900
    else:                          # A B C D E F
        century = 2000

    # Step 2: is it a real calendar date? (31.02. is not)
    try:
        date(century + year, month, day)
    except ValueError:
        return False

    # Step 3: the official rule - take the 9 digits as one number,
    # divide by 31, and the remainder picks the check character.
    nine_digits = int(code[0:6] + personal_number)   # 131052308
    remainder = nine_digits % 31                     # % = "remainder after dividing"
    allowed_chars = "0123456789ABCDEFHJKLMNPRSTUVWXY"
    return allowed_chars[remainder] == check_char


def is_real_business_id(business_id):
    """Check a Finnish business ID like '0737546-2'. Returns True or False."""

    first_seven = business_id[0:7]     # "0737546"
    check_digit = int(business_id[8])  # 2   (position 7 is the dash)

    # The official rule: multiply each digit by a fixed weight and add up.
    weights = [7, 9, 10, 5, 8, 4, 2]
    total = 0
    for i in range(7):
        total = total + int(first_seven[i]) * weights[i]

    remainder = total % 11
    if remainder == 0:
        expected = 0
    elif remainder == 1:
        return False                   # remainder 1 is never used
    else:
        expected = 11 - remainder

    return expected == check_digit


def is_real_iban(iban):
    """Check a bank account number like 'FI21 1234 5600 0007 85'."""

    # Remove ALL kinds of spaces - normal spaces, line breaks, tabs and
    # invisible "non-breaking" spaces that PDFs sometimes contain.
    iban = re.sub(r"\s", "", iban).upper()

    # After that, only the letters A-Z and digits 0-9 are allowed.
    # Anything else means it cannot be a real bank number.
    for char in iban:
        if char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            return False

    # Length check: IBANs are 15-34 characters, Finnish ones exactly 18.
    if len(iban) < 15 or len(iban) > 34:
        return False
    if iban.startswith("FI") and len(iban) != 18:
        return False

    # The official rule (ISO 13616):
    # 1. move the first 4 characters to the end
    rearranged = iban[4:] + iban[:4]
    # 2. replace each letter with a number (A=10, B=11, ... Z=35)
    as_number = ""
    for char in rearranged:
        if char.isdigit():
            as_number = as_number + char
        else:
            as_number = as_number + str(ord(char) - ord("A") + 10)
    # 3. a real IBAN always gives remainder 1 when divided by 97
    return int(as_number) % 97 == 1


# =========================================================================
# PART 3 - THE DETECTORS
#
# Each detector reads the text and returns a list of "findings".
# A finding is a small dictionary, for example:
#     {"type": "Email", "position": 120, "value": "maija@example.fi"}
#   type     = what kind of data
#   position = how many characters from the start of the text
#   value    = the matched text (only used on screen, NEVER saved)
# =========================================================================

def find_emails(text):
    findings = []
    for match in EMAIL_SHAPE.finditer(text):       # finditer = "find every match"
        email = match.group()                      # the matched text

        # Take the part before @ / (at) / [at]  ->  "info", "maija.m" ...
        before_at = re.split(r"@|\(at\)|\[at\]", email, flags=re.IGNORECASE)[0]
        before_at = before_at.strip().lower()

        if before_at in SHARED_MAILBOX_NAMES:
            kind = "Organisation email"
        else:
            kind = "Email"
        findings.append({"type": kind, "position": match.start(), "value": email})
    return findings


def find_phone_numbers(text):
    findings = []
    for match in PHONE_SHAPE.finditer(text):
        # Count only the digits: real phone numbers have 7-15 of them.
        digits_only = re.sub(r"\D", "", match.group())   # \D = "not a digit"
        if 7 <= len(digits_only) <= 15:
            findings.append({"type": "Phone number", "position": match.start(),
                             "value": match.group()})
    return findings


def find_personal_ids(text):
    findings = []
    for match in PERSONAL_ID_SHAPE.finditer(text):
        if is_real_personal_id(match.group()):            # passes the check?
            findings.append({"type": "Personal identity code",
                             "position": match.start(), "value": match.group()})
    return findings


def find_business_ids(text):
    findings = []
    for match in BUSINESS_ID_SHAPE.finditer(text):
        if is_real_business_id(match.group()):
            findings.append({"type": "Business ID", "position": match.start(),
                             "value": match.group()})
    return findings


def find_ibans(text):
    findings = []
    for match in IBAN_SHAPE.finditer(text):
        # The shape can accidentally swallow the next capitalised word
        # (e.g. "FI21 1234 5600 0007 85 SALA"). So we try shorter and
        # shorter versions until the check digits work, or give up.
        candidate = match.group()
        while len(re.sub(r"\s", "", candidate)) >= 15:
            if is_real_iban(candidate):
                findings.append({"type": "Bank detail", "position": match.start(),
                                 "value": candidate})
                break                                  # found it - stop trying
            candidate = candidate[:-1].rstrip()        # drop the last character
    return findings


def find_dates_of_birth(text):
    findings = []
    for match in DATE_OF_BIRTH_SHAPE.finditer(text):
        findings.append({"type": "Date of birth", "position": match.start(),
                         "value": match.group()})
    return findings


def remove_phone_overlaps(findings):
    """A Finnish ID or bank number can also look like a phone number.
    If a 'phone number' sits in the same spot as one of those, it is
    a false alarm, so we drop it and keep the more specific finding."""

    specific_positions = []
    for f in findings:
        if f["type"] in ["Personal identity code", "Bank detail", "Business ID"]:
            specific_positions.append(f["position"])

    cleaned = []
    for f in findings:
        is_overlap = False
        if f["type"] == "Phone number":
            for pos in specific_positions:
                if abs(f["position"] - pos) < 6:      # within 6 characters
                    is_overlap = True
        if not is_overlap:
            cleaned.append(f)
    return cleaned


def detect(text):
    """Run ALL detectors on one document's text. Returns one list of findings."""
    findings = []
    findings = findings + find_emails(text)
    findings = findings + find_phone_numbers(text)
    findings = findings + find_personal_ids(text)
    findings = findings + find_dates_of_birth(text)
    findings = findings + find_ibans(text)
    findings = findings + find_business_ids(text)
    findings = remove_phone_overlaps(findings)
    return findings


# =========================================================================
# PART 4 - SUMMARISE ONE DOCUMENT (counts and pages only, no real values)
# =========================================================================

def page_number(text, position):
    """Most PDF text extractors put a 'form feed' character (\\f) between
    pages. So: page number = number of \\f before this position + 1."""
    return text.count("\f", 0, position) + 1


def summarise(doc_id, text):
    """Turn the findings for one document into one row for the results file.
    The column names match the labelling workbook, so evaluate.py can
    compare them directly with your labels."""

    findings = detect(text)

    # Which kinds of data were found? Each kind is listed once, always in
    # the same fixed order (the order of COUNTS_AS_PERSONAL), so the same
    # document always gives exactly the same result.
    types_found = []
    for kind in COUNTS_AS_PERSONAL:
        for f in findings:
            if f["type"] == kind and kind not in types_found:
                types_found.append(kind)

    # Is at least one of them PERSONAL data?
    has_personal_data = False
    for kind in types_found:
        if COUNTS_AS_PERSONAL[kind]:
            has_personal_data = True

    # Where was it found?
    if len(findings) == 0:
        location = "No indicators found"
    elif "\f" in text:
        pages = []
        for f in findings:
            p = page_number(text, f["position"])
            if p not in pages:
                pages.append(p)
        pages.sort()
        location = ", ".join("Page " + str(p) for p in pages)
    else:
        location = "Whole text"          # the text file has no page breaks

    row = {
        "Doc_Id": doc_id,
        "Personal_Data": "yes" if has_personal_data else "no",
        "Indicator_type": ", ".join(types_found),
        "Evidence_Location": location,
        "Characters_read": len(text),
    }

    # One count column per kind, e.g. "count_Email": 2
    for kind in COUNTS_AS_PERSONAL:
        count = 0
        for f in findings:
            if f["type"] == kind:
                count = count + 1
        row["count_" + kind] = count

    return row, findings


def hide(value):
    """Partly hide a value for the screen:
    maija@lsv.fi -> m****@lsv.fi      131052-308T -> 13********T"""
    if "@" in value:
        name, domain = value.split("@", 1)
        return name[0] + "*" * (len(name) - 1) + "@" + domain
    return value[:2] + "*" * (len(value) - 3) + value[-1]


# =========================================================================
# PART 5 - SELF-TEST on made-up examples (no real data)
#
# Each test is: (a sentence, what SHOULD be found).
# "None" means NOTHING should be found - these test for false alarms.
# =========================================================================

TEST_CASES = [
    # --- things that SHOULD be found ---
    ("Contact maija.meikalainen@example.fi for details", "Email"),
    ("Sähköposti: matti.virtanen(at)example.fi", "Email"),
    ("Write to info@example.fi", "Organisation email"),
    ("Puh. 040 123 4567", "Phone number"),
    ("Tel +358 50 987 6543", "Phone number"),
    ("Phone 09-1234 567", "Phone number"),
    ("Henkilötunnus 131052-308T", "Personal identity code"),
    ("HETU 010594Y9032", "Personal identity code"),         # new 2023 format
    ("Syntymäaika: 13.10.1952", "Date of birth"),
    ("Tilinumero FI21 1234 5600 0007 85", "Bank detail"),
    ("Tilinumero FI21 1234\n5600 0007 85", "Bank detail"),   # split over 2 lines
    ("Y-tunnus 0737546-2", "Business ID"),
    # --- things that must NOT be found (false-alarm tests) ---
    ("Budget total 1 250 000 EUR in 2021", None),
    ("Fake ID 131052-308X (wrong check character)", None),
    ("Fake business ID 1234567-2", None),
    ("Fake IBAN FI21 1234 5600 0007 86", None),
    ("Meeting on 12.03.2021 at 14:00", None),
    ("Table AB12 4680\n0046 1901 4618 1151 847 EUR", None),  # must not crash
]


def run_tests():
    passed = 0
    for sentence, expected in TEST_CASES:
        findings = detect(sentence)
        found = []
        for f in findings:
            if f["type"] not in found:
                found.append(f["type"])

        if expected is None:
            ok = len(found) == 0                       # nothing should be found
        else:
            ok = found == [expected]                   # exactly the right thing

        if ok:
            passed = passed + 1
            result = "PASS"
        else:
            result = "FAIL"
        print(result, "| expected:", expected, "| found:", found or "nothing",
              "|", sentence.replace("\n", " / "))

    print()
    print(passed, "of", len(TEST_CASES), "tests passed")


# =========================================================================
# PART 6 - RUN ON A WHOLE FOLDER OF DOCUMENTS
# =========================================================================

def run_folder(show_matches):
    files = sorted(Path(INPUT_FOLDER).glob("*.txt"))   # e.g. LSV-0001.txt ...
    if len(files) == 0:
        print("No .txt files found in the folder:", INPUT_FOLDER)
        return

    rows = []
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace")
        doc_id = file.stem                               # "LSV-0001"
        row, findings = summarise(doc_id, text)
        rows.append(row)
        print(doc_id, "| personal data:", row["Personal_Data"], "|",
              row["Indicator_type"] or "-")

        if show_matches:                                 # screen only, never saved
            for f in findings:
                print("      ", f["type"], "| page", page_number(text, f["position"]),
                      "|", hide(f["value"]))

    # Write all rows to the results spreadsheet.
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    flagged = 0
    for row in rows:
        if row["Personal_Data"] == "yes":
            flagged = flagged + 1
    print()
    print("Done:", len(rows), "documents,", flagged, "flagged as having personal data.")
    print("Results saved to", OUTPUT_FILE)


# =========================================================================
# START HERE - this part runs when you type "python rules.py ..."
# sys.argv is the list of words typed: ["rules.py", "test"]
# =========================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please add a word: python rules.py test | run | show")
    elif sys.argv[1] == "test":
        run_tests()
    elif sys.argv[1] == "run":
        run_folder(show_matches=False)
    elif sys.argv[1] == "show":
        run_folder(show_matches=True)
    else:
        print("Unknown word:", sys.argv[1], "- use test, run or show")

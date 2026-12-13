"""
extract_text.py  -  STEP 1: turn every document into plain text
================================================================

THE IDEA IN ONE SENTENCE
    The detectors (rules.py, ner.py, llm.py) can only read plain text,
    so this script opens each PDF, Word, PowerPoint and Excel file and
    saves its text as a simple .txt file, named by its LSV number.

        C:\\LSV\\Extracted\\...\\Example.pdf   ->   extracted_text\\LSV-0003.txt

HOW IT KNOWS WHICH FILE IS WHICH
    It reads your labelling spreadsheet (sheet "Labels"). Each row there
    has a Ref ID (LSV-0003), a Folder and a File Name. So the text files
    use exactly the same IDs as your labels - this is what lets
    evaluate.py compare the methods with your labels later.

PAGES
    Between pages (PDF) or slides (PowerPoint) or sheets (Excel) the
    script puts a "page break" character (\\f). rules.py uses it to
    report "found on Page 3". Word files have no fixed pages, so their
    text is one block.

WHAT IT CANNOT READ (and why)
    - Scanned PDFs and images: they are pictures of text, not text.
      Reading them needs OCR, which is outside the thesis scope.
    - Old formats (.doc .ppt .xls .odt) and .zip archives.
      TIP: open an old file in Word/PowerPoint/Excel and use
      "Save As" -> .docx / .pptx / .xlsx, then run this script again.
    Every file gets a line in extraction_log.csv saying whether it worked,
    so you can report "text extracted from X of 267 documents" in Chapter 6.

SAFETY
    - It only READS the original files. It never changes, moves or deletes them.
    - The .txt files contain real document text, so they stay on this laptop.
      Never upload the extracted_text folder anywhere.

BEFORE THE FIRST RUN, install the reading tools once (in the terminal):
    python -m pip install pypdf python-docx python-pptx openpyxl striprtf

HOW TO RUN
    python extract_text.py
"""

import csv
from pathlib import Path

# Each of these is a ready-made tool for reading one kind of file.
import openpyxl              # reads Excel files (.xlsx) - also your spreadsheet
from docx import Document    # reads Word files (.docx)        (python-docx)
from pptx import Presentation  # reads PowerPoint files (.pptx) (python-pptx)
from pypdf import PdfReader  # reads PDF files

try:
    from striprtf.striprtf import rtf_to_text   # reads .rtf files
except ImportError:
    rtf_to_text = None       # if it isn't installed, we just skip .rtf files


# =========================================================================
# SETTINGS - check these before you run
# =========================================================================

# The folder this script is saved in (C:\LSV\Pipeline). All the other
# files are found from here, so it works even if the terminal is
# somewhere else (for example when you press VS Code's Run button).
SCRIPT_FOLDER = Path(__file__).parent

SOURCE_FOLDER = r"C:\LSV\Extracted"                        # the original files
LABELS_FILE = Path(r"C:\LSV\Project\LSV_Data_Labeling.xlsx")  # your spreadsheet
LABELS_SHEET = "Labels"                    # the sheet with Ref ID / Folder / File Name
OUTPUT_FOLDER = SCRIPT_FOLDER / "extracted_text"           # where the .txt files go
LOG_FILE = SCRIPT_FOLDER / "extraction_log.csv"            # did each file work?

# If a "readable" file gives fewer characters than this, it is probably
# a scanned picture of text, not real text.
MINIMUM_CHARACTERS = 50

PAGE_BREAK = "\f"    # the special "new page" character


# =========================================================================
# PART 1 - READ THE LIST OF DOCUMENTS FROM YOUR SPREADSHEET
# =========================================================================

def read_document_list():
    """Returns a list like:
    [{"id": "LSV-0001", "folder": "01. Example folder", "name": "Example.pdf"}, ...]"""

    workbook = openpyxl.load_workbook(LABELS_FILE, read_only=True, data_only=True)
    sheet = workbook[LABELS_SHEET]

    rows = list(sheet.iter_rows(values_only=True))   # every row as a list of values
    header = list(rows[0])                           # first row = column names

    # Find which column number each heading is in.
    id_column = header.index("Ref ID")
    folder_column = header.index("Folder")
    name_column = header.index("File Name")

    documents = []
    for row in rows[1:]:                             # skip the header row
        if row[id_column] is None:                   # skip empty rows
            continue
        documents.append({
            "id": str(row[id_column]).strip(),
            "folder": str(row[folder_column] or "").strip(),
            "name": str(row[name_column]).strip(),
        })
    return documents


# =========================================================================
# PART 2 - FIND THE FILE ON THE C DRIVE
# =========================================================================

def find_file(folder_text, file_name):
    """The spreadsheet writes folders like '02. Pöytäkirjat / 2017'.
    On Windows that means the folder  02. Pöytäkirjat\\2017.
    Returns the full path, or None if the file cannot be found."""

    # Step 1: build the path from the spreadsheet's folder text.
    path = Path(SOURCE_FOLDER)
    for part in folder_text.split("/"):      # "02. Pöytäkirjat / 2017" -> 2 parts
        part = part.strip()                  # remove the spaces around "/"
        if part != "" and part != "—":
            path = path / part               # "/" here joins folder names
    path = path / file_name
    if path.exists():
        return path

    # Step 2 (backup): search the whole source folder for that file name.
    # Only accept it if there is exactly ONE file with that name,
    # otherwise we cannot be sure which one is meant.
    matches = list(Path(SOURCE_FOLDER).rglob(file_name))
    if len(matches) == 1:
        return matches[0]
    return None


# =========================================================================
# PART 3 - ONE READER PER FILE TYPE
# Each reader returns (text, number of pages).
# =========================================================================

def read_pdf(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")   # "or ''" = use empty text if none
    return PAGE_BREAK.join(pages), len(pages)


def read_word(path):
    document = Document(path)
    lines = []
    for paragraph in document.paragraphs:         # normal text
        lines.append(paragraph.text)
    for table in document.tables:                 # text inside tables
        for row in table.rows:                    # (contact details are often here)
            cells = []
            for cell in row.cells:
                cells.append(cell.text)
            lines.append(" | ".join(cells))
    return "\n".join(lines), 1                    # Word has no fixed pages


def read_powerpoint(path):
    presentation = Presentation(path)
    slides = []
    for slide in presentation.slides:
        texts = []
        for shape in slide.shapes:                # text boxes, titles, tables ...
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
        slides.append("\n".join(texts))
    return PAGE_BREAK.join(slides), len(slides)


def read_excel(path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = []
    for sheet in workbook.worksheets:
        lines = []
        for row in sheet.iter_rows(values_only=True):
            values = []
            for value in row:
                if value is not None:
                    values.append(str(value))
            if values:
                lines.append(" | ".join(values))
        sheets.append("\n".join(lines))
    return PAGE_BREAK.join(sheets), len(sheets)


def read_rtf(path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    return rtf_to_text(raw), 1


# Which reader to use for which file ending.
READERS = {
    ".pdf": read_pdf,
    ".docx": read_word,
    ".pptx": read_powerpoint,
    ".xlsx": read_excel,
    ".rtf": read_rtf,
}

# File endings we know we cannot read, with the reason (for the log).
NOT_SUPPORTED = {
    ".doc": "Old Word format - Save As .docx and re-run",
    ".ppt": "Old PowerPoint format - Save As .pptx and re-run",
    ".xls": "Old Excel format - Save As .xlsx and re-run",
    ".odt": "OpenDocument format - Save As .docx and re-run",
    ".zip": "Zip archive - unzip it first",
    ".png": "Image - needs OCR (out of scope)",
    ".jpg": "Image - needs OCR (out of scope)",
    ".jpeg": "Image - needs OCR (out of scope)",
}


# =========================================================================
# PART 4 - PROCESS ONE DOCUMENT
# =========================================================================

def process_document(doc):
    """Extract one document. Returns one line for the log file."""

    log = {"Doc_Id": doc["id"], "File_Type": "", "Status": "",
           "Pages": 0, "Characters": 0, "Note": ""}

    path = find_file(doc["folder"], doc["name"])
    if path is None:
        log["Status"] = "File not found"
        log["Note"] = "Check the folder and file name in the spreadsheet"
        return log

    ending = path.suffix.lower()          # ".pdf", ".docx" ...
    log["File_Type"] = ending

    if ending in NOT_SUPPORTED:
        log["Status"] = "Not supported"
        log["Note"] = NOT_SUPPORTED[ending]
        return log
    if ending == ".rtf" and rtf_to_text is None:
        log["Status"] = "Not supported"
        log["Note"] = "Install striprtf: python -m pip install striprtf"
        return log
    if ending not in READERS:
        log["Status"] = "Not supported"
        log["Note"] = "Unknown file type"
        return log

    # "try / except" = try to read it; if anything goes wrong, record the
    # problem and carry on with the next file instead of crashing.
    try:
        reader = READERS[ending]
        text, pages = reader(path)
    except Exception as problem:
        log["Status"] = "Error"
        log["Note"] = str(problem)[:150]
        return log

    log["Pages"] = pages
    log["Characters"] = len(text.strip())

    if len(text.strip()) < MINIMUM_CHARACTERS:
        log["Status"] = "No text"
        log["Note"] = "Probably a scanned image - needs OCR (out of scope)"
        return log

    # Save the text as LSV-0001.txt
    output_path = Path(OUTPUT_FOLDER) / (doc["id"] + ".txt")
    output_path.write_text(text, encoding="utf-8")
    log["Status"] = "OK"
    return log


# =========================================================================
# PART 5 - PROCESS ALL DOCUMENTS AND WRITE THE LOG
# =========================================================================

def main():
    if not LABELS_FILE.exists():
        print("Cannot find the spreadsheet:", LABELS_FILE)
        print("Check the LABELS_FILE setting near the top of this script.")
        return

    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)      # create the folder if needed

    documents = read_document_list()
    print("Found", len(documents), "documents in the spreadsheet.")
    print()

    logs = []
    for doc in documents:
        log = process_document(doc)
        logs.append(log)
        print(doc["id"], "|", log["Status"], "|", log["Note"])

    # Write the log file.
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(logs[0].keys()))
        writer.writeheader()
        writer.writerows(logs)

    # Count how many got each status (OK, No text, Not supported ...).
    counts = {}
    for log in logs:
        status = log["Status"]
        counts[status] = counts.get(status, 0) + 1

    print()
    print("SUMMARY")
    for status in counts:
        print("  ", status, ":", counts[status])
    ok = counts.get("OK", 0)
    percent = round(100 * ok / len(logs), 1)
    print()
    print("Text extracted from", ok, "of", len(logs), "documents (" + str(percent) + "%).")
    print("Text files are in:", OUTPUT_FOLDER)
    print("Details are in:", LOG_FILE)


if __name__ == "__main__":
    main()

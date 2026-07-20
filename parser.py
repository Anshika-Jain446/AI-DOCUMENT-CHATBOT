import os
import tempfile
import zipfile

import fitz
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

from PIL import Image
from docx import Document


class DocumentParser:

    # ------------------------
    # Main Function
    # ------------------------

    def parse(self, uploaded_file):

        filename = uploaded_file.name.lower()

        if filename.endswith(".zip"):
            return self.read_zip(uploaded_file)

        elif filename.endswith(".pdf"):
            return self.read_pdf(uploaded_file)

        elif filename.endswith(".docx"):
            return self.read_docx(uploaded_file)

        elif filename.endswith(".txt"):
            return self.read_txt(uploaded_file)

        elif filename.endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
        ):
            return self.read_image(uploaded_file)

        else:
            raise Exception("Unsupported file type")

    # ------------------------
    # PDF
    # ------------------------

    def read_pdf(self, uploaded_file):

        text = ""

        pdf_bytes = uploaded_file.read()

        doc = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        for page_no, page in enumerate(doc):

            page_text = page.get_text().strip()

            if page_text:

                print(f"PDF Page {page_no+1}: Text Extracted")

                text += page_text + "\n"

            else:

                print(f"PDF Page {page_no+1}: Running OCR")

                pix = page.get_pixmap(dpi=300)

                image = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )

                ocr_text = pytesseract.image_to_string(
                    image,
                    lang="eng"
                )

                print("OCR Characters:", len(ocr_text))

                text += ocr_text + "\n"

        doc.close()

        print("Total PDF Characters:", len(text))

        return text

    # ------------------------
    # DOCX
    # ------------------------

    def read_docx(self, uploaded_file):

        doc = Document(uploaded_file)

        text = ""

        for para in doc.paragraphs:

            text += para.text + "\n"

        print("DOCX Characters:", len(text))

        return text

    # ------------------------
    # TXT
    # ------------------------

    def read_txt(self, uploaded_file):

        text = uploaded_file.read().decode(
            "utf-8",
            errors="ignore"
        )

        print("TXT Characters:", len(text))

        return text

    # ------------------------
    # IMAGE
    # ------------------------

    def read_image(self, uploaded_file):

        print("\n========== IMAGE OCR START ==========")

        image = Image.open(uploaded_file)

        image = image.convert("RGB")

        text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

        print("OCR OUTPUT:")
        print("--------------------------------")
        print(text)
        print("--------------------------------")
        print("Characters:", len(text))
        print("========== IMAGE OCR END ==========\n")

        return text

    # ------------------------
    # ZIP
    # ------------------------

    def read_zip(self, uploaded_file):

        text = ""

        with tempfile.TemporaryDirectory() as temp_dir:

            zip_path = os.path.join(
                temp_dir,
                "files.zip"
            )

            with open(zip_path, "wb") as f:

                f.write(uploaded_file.read())

            with zipfile.ZipFile(
                zip_path,
                "r"
            ) as zip_ref:

                zip_ref.extractall(temp_dir)

            for root, _, files in os.walk(temp_dir):

                for file in files:

                    path = os.path.join(root, file)

                    print("Processing:", file)

                    # PDF
                    if file.lower().endswith(".pdf"):

                        doc = fitz.open(path)

                        for page in doc:

                            page_text = page.get_text().strip()

                            if page_text:

                                text += page_text + "\n"

                            else:

                                pix = page.get_pixmap(dpi=300)

                                image = Image.frombytes(
                                    "RGB",
                                    [pix.width, pix.height],
                                    pix.samples
                                )

                                text += pytesseract.image_to_string(
                                    image,
                                    lang="eng"
                                ) + "\n"

                        doc.close()

                    # DOCX
                    elif file.lower().endswith(".docx"):

                        doc = Document(path)

                        for para in doc.paragraphs:

                            text += para.text + "\n"

                    # TXT
                    elif file.lower().endswith(".txt"):

                        with open(
                            path,
                            "r",
                            encoding="utf-8",
                            errors="ignore"
                        ) as f:

                            text += f.read() + "\n"

                    # IMAGE
                    elif file.lower().endswith(
                        (
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".bmp",
                            ".tiff"
                        )
                    ):

                        image = Image.open(path)

                        image = image.convert("RGB")

                        text += pytesseract.image_to_string(
                            image,
                            lang="eng"
                        ) + "\n"

        print("ZIP Characters:", len(text))

        return text